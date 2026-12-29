"""
src/training/evaluate_seg.py   (LULC2 v2)
=========================================
1. evaluate_checkpoint(...)   - cache-based evaluation (same signature as v1; LULC3 imports it)
2. evaluate_full_patch_set(...) - NEW: EVERY test patch (all tiles x all dates, 15,006 patches in our
                                data, v1 used a 1,500-patch subset), read straight from Drive ONCE and
                                scored by several checkpoints in the same pass (e.g. v1 and v2).
                                Each checkpoint gets the preprocessing it was trained with.
                                Saves per-patch confusion matrices (resumable chunks) so that
                                block-bootstrap CIs, per-date and per-tile tables come for free,
                                and collects a random pixel sample for the Random-Forest baseline.
3. summarize_full_eval(...)   - metrics + 95% block-bootstrap CIs, per date / per tile breakdown
4. evaluate_full_scene(...)   - pixel agreement of a predicted GeoTIFF with the reference mask
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.common.preprocessing import harmonize_9ch, valid_mask_9ch, prep_from_checkpoint, IGNORE_INDEX
from src.datasets.lulc_dataset import CachedLULCDataset, CLASS_NAMES, NUM_CLASSES
from src.models.seg_unet import load_seg_model
from src.training.seg_metrics import (ConfusionMatrix, metrics_from_confusion, batch_confusion,
                                      block_ids, block_bootstrap, paired_block_bootstrap)


def per_class_table(metrics):
    return pd.DataFrame([{"class": n, **m} for n, m in metrics["per_class"].items()])


@torch.no_grad()
def _forward_probs(model, x, use_amp, tta=False):
    with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=use_amp):
        probs = model(x).float().softmax(1)
        if tta:
            probs += model(x.flip(-1)).float().softmax(1).flip(-1)
            probs += model(x.flip(-2)).float().softmax(1).flip(-2)
            probs /= 3.0
    return probs


@torch.no_grad()
def evaluate_checkpoint(checkpoint, cache_dir, split="val", batch_size=32, num_workers=2,
                        reports_dir=None, tta=False, device=None, amp=True, tag=None):
    """Cache-based evaluation. v2 caches are harmonised -> only valid for v2 checkpoints."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ckpt = load_seg_model(checkpoint, device=device)
    prep = prep_from_checkpoint(ckpt)
    ds = CachedLULCDataset(cache_dir, split, np.asarray(ckpt["norm_mean"], np.float32),
                           np.asarray(ckpt["norm_std"], np.float32), transform=None,
                           channels=prep["channels"], zero_invalid=prep["zero_invalid"])
    if float(ds.cache_meta.get("boa_offset", 0.0)) != float(prep["boa_offset"]):
        print(f"WARNING: cache boa_offset={ds.cache_meta.get('boa_offset', 0.0)} but checkpoint expects "
              f"{prep['boa_offset']} - use evaluate_full_patch_set() for this checkpoint instead.")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=(device.type == "cuda"))
    cm = ConfusionMatrix(NUM_CLASSES, IGNORE_INDEX, device=device)
    t0 = time.time()
    for i, (x, y) in enumerate(loader, 1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        cm.update(_forward_probs(model, x, amp and device.type == "cuda", tta).argmax(1), y)
        if i % 20 == 0 or i == len(loader):
            print(f"  [{split}] batch {i}/{len(loader)}  ({time.time() - t0:.0f}s)", flush=True)
    cmn = cm.numpy()
    metrics = metrics_from_confusion(cmn, CLASS_NAMES)
    metrics.update({"split": split, "n_patches": len(ds), "checkpoint": str(checkpoint),
                    "checkpoint_epoch": int(ckpt.get("epoch", -1)) + 1, "tta": bool(tta)})
    if reports_dir is not None:
        rd = Path(reports_dir)
        rd.mkdir(parents=True, exist_ok=True)
        sfx = f"{split}" if tag is None else f"{tag}_{split}"
        per_class_table(metrics).to_csv(rd / f"seg_metrics_{sfx}.csv", index=False)
        pd.DataFrame(cmn, index=[f"true_{c}" for c in CLASS_NAMES],
                     columns=[f"pred_{c}" for c in CLASS_NAMES]).to_csv(rd / f"seg_confusion_{sfx}.csv")
        (rd / f"seg_metrics_{sfx}.json").write_text(json.dumps(metrics, indent=2))
    return metrics, cmn


# ----------------------------------------------------------------------------------------
# Full patch-set evaluation (all test patches, several models, one read)
# ----------------------------------------------------------------------------------------
class _Scorer:
    def __init__(self, name, ckpt_path, device, tta=False):
        self.name = name
        self.model, ck = load_seg_model(ckpt_path, device=device)
        self.prep = prep_from_checkpoint(ck)
        self.mean = torch.tensor(ck["norm_mean"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
        self.std = torch.tensor(ck["norm_std"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
        self.channels = list(self.prep["channels"])
        self.device, self.tta = device, tta
        self.epoch = int(ck.get("epoch", -1)) + 1

    @torch.no_grad()
    def predict(self, raw_batch, batch_size=16):
        """raw_batch (B,9,H,W) float32 Member-1 values -> (B,H,W) uint8 predictions."""
        x_np = harmonize_9ch(raw_batch, self.prep["boa_offset"])
        valid = torch.from_numpy(valid_mask_9ch(x_np)).to(self.device)
        out = []
        for i in range(0, len(x_np), batch_size):
            x = torch.from_numpy(x_np[i:i + batch_size]).to(self.device)
            x = (x - self.mean) / self.std
            if self.prep.get("zero_invalid", False):
                x = x * valid[i:i + batch_size].unsqueeze(1)
            x = x[:, self.channels]
            p = _forward_probs(self.model, x, self.device.type == "cuda", self.tta)
            out.append(p.argmax(1).to(torch.uint8).cpu().numpy())
        return np.concatenate(out)


def evaluate_full_patch_set(checkpoints, df, patches_root, mask_npy_dir, out_dir, chunk=128,
                            threads=16, batch_size=16, rf_pixels_per_patch=64, tta=False, seed=0,
                            rf_boa_offset=0.1):
    """
    checkpoints : {"v2": path, "v1": path, ...}
    df          : patch metadata rows to evaluate (e.g. split == 'test')
    Labels follow the v2 protocol for EVERY model: pixels without Sentinel-2 data are ignored.
    Writes out_dir/chunk_XXXX.npz ; already finished chunks are skipped (Colab-safe).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.reset_index(drop=True).copy()
    df["path"] = df["path"].astype(str).str.replace(r"^images/", "", regex=True)
    (out_dir / "index.csv").write_text(df[["patch", "date", "tile", "row", "col", "path"]].to_csv(index=False))
    meta = {"checkpoints": {k: str(v) for k, v in checkpoints.items()}, "n": len(df), "chunk": chunk, "tta": tta}
    mfile = out_dir / "meta.json"
    if mfile.exists() and json.loads(mfile.read_text()) != json.loads(json.dumps(meta)):
        raise ValueError(f"{out_dir} holds results of a different evaluation - pick a new out_dir.")
    mfile.write_text(json.dumps(meta, indent=2))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorers = [_Scorer(k, v, device, tta) for k, v in checkpoints.items()]
    masks = {t: np.load(Path(mask_npy_dir) / f"{t}_lulc7.npy", mmap_mode="r") for t in df["tile"].unique()}
    rng = np.random.default_rng(seed)
    n_chunks = (len(df) + chunk - 1) // chunk
    pool = ThreadPoolExecutor(max_workers=threads)
    t0, done_now = time.time(), 0
    try:
        for ci in range(n_chunks):
            f = out_dir / f"chunk_{ci:04d}.npz"
            if f.exists():
                continue
            g = df.iloc[ci * chunk:(ci + 1) * chunk]
            raw = np.stack(list(pool.map(lambda p: np.load(Path(patches_root) / p).astype(np.float32),
                                         g["path"].tolist())))
            raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
            P = raw.shape[-1]
            lab = np.stack([np.array(masks[t][int(r):int(r) + P, int(c):int(c) + P])
                            for t, r, c in zip(g["tile"], g["row"], g["col"])]).astype(np.uint8)
            lab[~valid_mask_9ch(raw)] = IGNORE_INDEX
            save = {"idx": g.index.to_numpy()}
            preds = {}
            for s in scorers:
                preds[s.name] = s.predict(raw, batch_size)
                save[f"cm_{s.name}"] = batch_confusion(preds[s.name], lab, NUM_CLASSES, IGNORE_INDEX)
            # random pixel sample (valid labels only) for the RF baseline
            if rf_pixels_per_patch:
                feats = harmonize_9ch(raw, rf_boa_offset)   # same physical features as the v2 U-Net
                X, y, pidx, pp = [], [], [], {s.name: [] for s in scorers}
                for b in range(len(g)):
                    ok = np.flatnonzero(lab[b].ravel() != IGNORE_INDEX)
                    if ok.size == 0:
                        continue
                    sel = rng.choice(ok, size=min(rf_pixels_per_patch, ok.size), replace=False)
                    X.append(feats[b].reshape(9, -1)[:, sel].T)
                    y.append(lab[b].ravel()[sel])
                    pidx.append(np.full(sel.size, g.index[b]))
                    for s in scorers:
                        pp[s.name].append(preds[s.name][b].ravel()[sel])
                if X:
                    save["rf_X"] = np.concatenate(X).astype(np.float32)
                    save["rf_y"] = np.concatenate(y).astype(np.uint8)
                    save["rf_patch"] = np.concatenate(pidx).astype(np.int64)
                    for s in scorers:
                        save[f"rf_pred_{s.name}"] = np.concatenate(pp[s.name]).astype(np.uint8)
            tmp = out_dir / f"chunk_{ci:04d}.tmp.npz"
            np.savez_compressed(tmp, **save)
            tmp.replace(f)
            done_now += 1
            el = time.time() - t0
            left = sum(not (out_dir / f"chunk_{k:04d}.npz").exists() for k in range(ci + 1, n_chunks))
            print(f"  chunk {ci + 1}/{n_chunks} ({len(g)} patches) | {el / 60:.1f} min | "
                  f"ETA {el / done_now * left / 60:.1f} min", flush=True)
            del raw, lab
    finally:
        pool.shutdown(wait=False)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out_dir


def load_full_eval(out_dir):
    out_dir = Path(out_dir)
    idx_df = pd.read_csv(out_dir / "index.csv")
    files = sorted(out_dir.glob("chunk_[0-9][0-9][0-9][0-9].npz"))
    n_chunks = (len(idx_df) + json.loads((out_dir / "meta.json").read_text())["chunk"] - 1) // \
        json.loads((out_dir / "meta.json").read_text())["chunk"]
    if len(files) != n_chunks:
        raise RuntimeError(f"{len(files)}/{n_chunks} chunks done - re-run evaluate_full_patch_set to finish.")
    cms, rf = {}, {}
    order = []
    for f in files:
        with np.load(f) as z:
            order.append(z["idx"])
            for k in z.files:
                if k.startswith("cm_"):
                    cms.setdefault(k[3:], []).append(z[k])
                elif k.startswith("rf_"):
                    rf.setdefault(k, []).append(z[k])
    order = np.concatenate(order)
    cms = {k: np.concatenate(v)[np.argsort(order)] for k, v in cms.items()}
    rf = {k: np.concatenate(v) for k, v in rf.items()}
    return idx_df, cms, rf


def summarize_full_eval(out_dir, n_boot=1000, block_px=1024, reference=None):
    """Returns dict with overall metrics + CI per model, per-date / per-tile tables, paired deltas."""
    idx_df, cms, _ = load_full_eval(out_dir)
    groups, _ = block_ids(idx_df["tile"], idx_df["row"], idx_df["col"], block_px)
    res = {"n_patches": len(idx_df), "n_blocks": int(groups.max() + 1), "models": {}}
    for name, c in cms.items():
        m = metrics_from_confusion(c.sum(0), CLASS_NAMES)
        m["bootstrap"] = block_bootstrap(c, groups, CLASS_NAMES, n_boot=n_boot)
        per_date = {d: metrics_from_confusion(c[idx_df["date"].to_numpy() == d].sum(0), CLASS_NAMES)
                    for d in sorted(idx_df["date"].unique())}
        per_tile = {t: metrics_from_confusion(c[idx_df["tile"].to_numpy() == t].sum(0), CLASS_NAMES)
                    for t in sorted(idx_df["tile"].unique())}
        m["per_date"], m["per_tile"], m["confusion"] = per_date, per_tile, c.sum(0).tolist()
        res["models"][name] = m
    if reference and reference in cms:
        res["paired_vs_" + reference] = {
            name: paired_block_bootstrap(c, cms[reference], groups, CLASS_NAMES, n_boot=n_boot)
            for name, c in cms.items() if name != reference}
    return res


def evaluate_full_scene(pred_tif, ref_tif, block_rows=1024):
    """Pixel agreement of a predicted LULC GeoTIFF with the reference mask (same grid)."""
    import rasterio
    from rasterio.windows import Window
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    with rasterio.open(pred_tif) as p, rasterio.open(ref_tif) as r:
        if (p.width, p.height) != (r.width, r.height) or p.transform != r.transform:
            raise ValueError("Prediction and reference are not on the same grid.")
        for r0 in range(0, p.height, block_rows):
            w = Window(0, r0, p.width, min(block_rows, p.height - r0))
            a, b = p.read(1, window=w).astype(np.int64), r.read(1, window=w).astype(np.int64)
            k = (a < NUM_CLASSES) & (b < NUM_CLASSES)
            cm += np.bincount(b[k] * NUM_CLASSES + a[k], minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    return metrics_from_confusion(cm, CLASS_NAMES), cm


def format_metrics(metrics, title):
    lines = [title, "-" * len(title),
             f"Patches          : {metrics.get('n_patches', '-')}",
             f"Overall accuracy : {metrics['overall_accuracy']:.4f}",
             f"mIoU             : {metrics['miou']:.4f}",
             f"Mean F1          : {metrics['mean_f1']:.4f}",
             f"Kappa            : {metrics.get('kappa', float('nan')):.4f}", "",
             f"{'Class':12s} {'IoU':>7s} {'UA/Prec':>8s} {'PA/Rec':>7s} {'F1':>7s} {'Pixels':>14s}"]
    for name, m in metrics["per_class"].items():
        lines.append(f"{name:12s} {m['iou']:7.4f} {m['precision']:8.4f} {m['recall']:7.4f} "
                     f"{m['f1']:7.4f} {m['support_pixels']:14,d}")
    return "\n".join(lines)


def write_summary(results, path, extra_header=""):
    parts = ["LULC U-Net (ResNet-50) - segmentation metrics", time.strftime("Generated: %Y-%m-%d %H:%M:%S"),
             extra_header, ""]
    for split, m in results.items():
        parts += [format_metrics(m, f"Split: {split.upper()}"), ""]
    Path(path).write_text("\n".join(parts))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", nargs="+", default=["val"])
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    res = {}
    for split in args.splits:
        m, _ = evaluate_checkpoint(cfg["best_ckpt"], cfg["local_cache_dir"], split,
                                   batch_size=int(cfg["batch_size"]) * 2, num_workers=int(cfg["num_workers"]),
                                   reports_dir=cfg["reports_dir"])
        print(format_metrics(m, f"Split: {split.upper()}"))
        res[split] = m
    write_summary(res, Path(cfg["reports_dir"]) / "seg_metrics_cache.txt", f"Checkpoint: {cfg['best_ckpt']}")


if __name__ == "__main__":
    main()
