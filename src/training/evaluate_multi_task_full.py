"""
src/training/evaluate_multi_task_full.py   (Member 3 - v3)
==========================================================
Audit C5 / C6 / C7: evaluate the multi-task model on EVERY test patch (all test tiles x all dates,
same 15,006 patches as LULC2 D2), together with Member 2's v2 segmentation-only model, in ONE read.

Per patch it stores (resumable chunks, Colab-safe):
  cm_mt, cm_v2        confusion matrices of the two segmentation outputs
  reg                 regression-head built-up fraction
  segfrac_mt/_v2      built-up share read off each model's own class map (valid pixels)
  wc                  WorldCover-2021 built-up fraction (= the training target)
  ghsl                INDEPENDENT reference: GHS-BUILT-S 2018 10 m built-up surface fraction (NaN if not prepared)
  nvalid              number of valid pixels

summarize_mt_eval() then gives, with 95% spatial-block bootstrap CIs (1024 px blocks, as LULC2):
  * segmentation: multi-task vs v2 (paired)  -> does the extra task change mIoU?
  * built-up fraction vs WorldCover target: regression head vs reading the class maps vs constant
  * built-up fraction vs GHSL (independent): the same estimators AND WorldCover itself
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.common.preprocessing import harmonize_9ch, valid_mask_9ch, prep_from_checkpoint, IGNORE_INDEX
from src.training.seg_metrics import (batch_confusion, block_ids, block_bootstrap, paired_block_bootstrap,
                                      metrics_from_confusion)

CLASS_NAMES = ["Water", "Trees", "Shrubland", "Grassland", "Cropland", "Built-up", "Bare/Sparse"]
NUM_CLASSES, BUILTUP = 7, 5


class MTScorer:
    def __init__(self, ckpt_path, device):
        from src.models.multi_task_unet import load_multitask_model
        self.model, ck = load_multitask_model(ckpt_path, device=device)
        if "preprocessing" not in ck:
            raise ValueError(f"{ckpt_path} has no preprocessing info - it was trained by the old LULC3; retrain (A7).")
        self.prep = prep_from_checkpoint(ck)
        self.mean = torch.tensor(ck["norm_mean"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
        self.std = torch.tensor(ck["norm_std"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
        self.device = device
        self.epoch = int(ck.get("epoch", -1)) + 1

    @torch.no_grad()
    def predict(self, raw_batch, batch_size=16):
        x_np = harmonize_9ch(raw_batch, self.prep["boa_offset"])
        valid = torch.from_numpy(valid_mask_9ch(x_np)).to(self.device)
        cls, frac = [], []
        for i in range(0, len(x_np), batch_size):
            x = torch.from_numpy(x_np[i:i + batch_size]).to(self.device)
            x = (x - self.mean) / self.std * valid[i:i + batch_size].unsqueeze(1)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                seg, reg = self.model(x)
            cls.append(seg.float().argmax(1).to(torch.uint8).cpu().numpy())
            frac.append(torch.sigmoid(reg.float()).cpu().numpy())
        return np.concatenate(cls), np.concatenate(frac)


def _share(pred, lab, cls=BUILTUP):
    valid = lab != IGNORE_INDEX
    n = valid.reshape(len(lab), -1).sum(1)
    k = ((pred == cls) & valid).reshape(len(lab), -1).sum(1)
    return np.where(n > 0, k / np.maximum(n, 1), np.nan), n


def evaluate_mt_full(mt_ckpt, v2_ckpt, df, patches_root, mask_npy_dir, out_dir, ghsl_dir=None,
                     chunk=128, threads=16, batch_size=16):
    from src.training.evaluate_seg import _Scorer
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.reset_index(drop=True).copy()
    df["path"] = df["path"].astype(str).str.replace(r"^images/", "", regex=True)
    (out_dir / "index.csv").write_text(df[["patch", "date", "tile", "row", "col", "path"]].to_csv(index=False))
    ghsl = {}
    if ghsl_dir:
        for t in df["tile"].unique():
            f = Path(ghsl_dir) / f"{t}_ghsl2018_builtpct.npy"
            if f.exists():
                ghsl[t] = np.load(f, mmap_mode="r")
    meta = {"mt": str(mt_ckpt), "v2": str(v2_ckpt), "n": len(df), "chunk": chunk,
            "ghsl_tiles": sorted(ghsl)}
    mfile = out_dir / "meta.json"
    if mfile.exists() and json.loads(mfile.read_text()) != json.loads(json.dumps(meta)):
        raise ValueError(f"{out_dir} holds a different evaluation (other checkpoint or GHSL tiles) - use a new folder.")
    mfile.write_text(json.dumps(meta, indent=2))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mt, v2 = MTScorer(mt_ckpt, device), _Scorer("v2", v2_ckpt, device)
    masks = {t: np.load(Path(mask_npy_dir) / f"{t}_lulc7.npy", mmap_mode="r") for t in df["tile"].unique()}
    n_chunks = (len(df) + chunk - 1) // chunk
    pool = ThreadPoolExecutor(max_workers=threads)
    t0, done = time.time(), 0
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
            cls_mt, reg = mt.predict(raw, batch_size)
            cls_v2 = v2.predict(raw, batch_size)
            wc, nvalid = _share(lab, lab)
            sf_mt, _ = _share(cls_mt, lab)
            sf_v2, _ = _share(cls_v2, lab)
            gh = np.full(len(g), np.nan)
            for b, (t, r, c) in enumerate(zip(g["tile"], g["row"], g["col"])):
                if t in ghsl:
                    gp = np.asarray(ghsl[t][int(r):int(r) + P, int(c):int(c) + P])
                    ok = (lab[b] != IGNORE_INDEX) & (gp <= 100)
                    if ok.sum() >= 0.5 * P * P:
                        gh[b] = gp[ok].mean() / 100.0
            save = {"idx": g.index.to_numpy(),
                    "cm_mt": batch_confusion(cls_mt, lab, NUM_CLASSES, IGNORE_INDEX),
                    "cm_v2": batch_confusion(cls_v2, lab, NUM_CLASSES, IGNORE_INDEX),
                    "reg": reg.astype(np.float32), "segfrac_mt": sf_mt, "segfrac_v2": sf_v2,
                    "wc": wc, "ghsl": gh, "nvalid": nvalid}
            tmp = out_dir / f"chunk_{ci:04d}.tmp.npz"
            np.savez_compressed(tmp, **save)
            tmp.replace(f)
            done += 1
            el = time.time() - t0
            left = sum(not (out_dir / f"chunk_{k:04d}.npz").exists() for k in range(ci + 1, n_chunks))
            print(f"  chunk {ci + 1}/{n_chunks} | {el / 60:.1f} min | ETA {el / done * left / 60:.1f} min", flush=True)
    finally:
        pool.shutdown(wait=False)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out_dir


def load_mt_eval(out_dir):
    out_dir = Path(out_dir)
    idx = pd.read_csv(out_dir / "index.csv")
    meta = json.loads((out_dir / "meta.json").read_text())
    n_chunks = (len(idx) + meta["chunk"] - 1) // meta["chunk"]
    files = sorted(out_dir.glob("chunk_[0-9][0-9][0-9][0-9].npz"))
    if len(files) != n_chunks:
        raise RuntimeError(f"{len(files)}/{n_chunks} chunks done - run the evaluation cell again to finish.")
    parts = {}
    for f in files:
        with np.load(f) as z:
            for k in z.files:
                parts.setdefault(k, []).append(z[k])
    order = np.argsort(np.concatenate(parts.pop("idx")))
    return idx, {k: np.concatenate(v)[order] for k, v in parts.items()}


# ------------------------------------------------------------------------------------------------
# patch-level fraction errors with block bootstrap
# ------------------------------------------------------------------------------------------------
def _block_sums(est, ref, groups, G):
    e = est - ref
    cols = np.stack([np.ones_like(e), np.abs(e), e, e * e, ref, ref * ref], 1)
    out = np.zeros((G, cols.shape[1]))
    np.add.at(out, groups, cols)
    return out


def _stats(s):
    n, sa, se, s2, sr, sr2 = s
    ss_tot = sr2 - sr * sr / n
    return np.array([sa / n * 100, se / n * 100, np.sqrt(s2 / n) * 100, 1 - s2 / ss_tot if ss_tot > 0 else np.nan])


FRAC_NAMES = ["mae_pp", "bias_pp", "rmse_pp", "r2"]


def fraction_bootstrap(estimators, ref, groups, n_boot=1000, seed=0, pairs=()):
    """estimators {name: array}; ref array; all fractions 0..1. NaNs in ref or estimator are dropped
    (the same patches for every estimator). Returns per-estimator stats with CIs and paired MAE deltas."""
    ok = np.isfinite(ref)
    for v in estimators.values():
        ok &= np.isfinite(v)
    g_inv = np.unique(groups[ok], return_inverse=True)[1]
    G = int(g_inv.max()) + 1 if ok.any() else 0
    if G == 0:
        return {"n_patches": 0}
    sums = {k: _block_sums(np.asarray(v, float)[ok], np.asarray(ref, float)[ok], g_inv, G) for k, v in estimators.items()}
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(n_boot)]).astype(float)
    res = {"n_patches": int(ok.sum()), "n_blocks": G, "mean_ref_pct": float(np.asarray(ref)[ok].mean() * 100),
           "estimators": {}, "paired_mae": {}}
    boot = {}
    for k, s in sums.items():
        point = _stats(s.sum(0))
        boot[k] = np.stack([_stats(w @ s) for w in W])
        lo, hi = np.nanpercentile(boot[k], 2.5, 0), np.nanpercentile(boot[k], 97.5, 0)
        res["estimators"][k] = {n: {"value": float(p), "ci_low": float(l), "ci_high": float(h)}
                                for n, p, l, h in zip(FRAC_NAMES, point, lo, hi)}
    for a, b in pairs:
        if a in boot and b in boot:
            d = boot[a][:, 0] - boot[b][:, 0]
            pt = res["estimators"][a]["mae_pp"]["value"] - res["estimators"][b]["mae_pp"]["value"]
            p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            res["paired_mae"][f"{a} - {b}"] = {"delta": float(pt), "ci_low": float(np.percentile(d, 2.5)),
                                               "ci_high": float(np.percentile(d, 97.5)), "p_value": float(p)}
    return res


def summarize_mt_eval(out_dir, n_boot=1000, block_px=1024, min_valid_frac=0.5, train_mean_target=None,
                      patch_px=256):
    idx, d = load_mt_eval(out_dir)
    groups, _ = block_ids(idx["tile"], idx["row"], idx["col"], block_px)
    res = {"n_patches": len(idx), "n_blocks": int(groups.max() + 1)}
    # segmentation, paired against v2 on the same blocks
    res["seg"] = {k: metrics_from_confusion(d[f"cm_{k}"].sum(0), CLASS_NAMES) for k in ("mt", "v2")}
    for k in ("mt", "v2"):
        res["seg"][k]["bootstrap"] = block_bootstrap(d[f"cm_{k}"], groups, CLASS_NAMES, n_boot=n_boot)
    res["seg_paired_mt_minus_v2"] = paired_block_bootstrap(d["cm_mt"], d["cm_v2"], groups, CLASS_NAMES, n_boot=n_boot)
    # built-up fraction
    keep = d["nvalid"] >= min_valid_frac * patch_px * patch_px
    gk = groups[keep]
    est = {"regression_head": d["reg"][keep], "classmap_multitask": d["segfrac_mt"][keep],
           "classmap_v2": d["segfrac_v2"][keep]}
    if train_mean_target is not None:
        est["constant_train_mean"] = np.full(keep.sum(), float(train_mean_target))
    pairs = [("regression_head", "classmap_v2"), ("regression_head", "classmap_multitask")]
    res["frac_vs_worldcover"] = fraction_bootstrap(est, d["wc"][keep], gk, n_boot, pairs=pairs)
    gh = d["ghsl"][keep]
    if np.isfinite(gh).sum() > 0:
        est_g = dict(est, worldcover_2021=d["wc"][keep])
        res["frac_vs_ghsl"] = fraction_bootstrap(est_g, gh, gk, n_boot,
                                                 pairs=pairs + [("regression_head", "worldcover_2021")])
    res["min_valid_frac"] = min_valid_frac
    return res
