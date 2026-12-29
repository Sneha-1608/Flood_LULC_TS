"""
src/inference/predict_multi_task.py   (Member 3 - v3)
===================================================
Full-tile inference with the multi-task model:

    raw Sentinel-2 tile folder (B02..B12 + scene.json)  or  9-channel GeoTIFF
                       ->  StackReader (LULC2): true reflectance, BOA offset handled ONCE (audit M10)
                       ->  harmonise + normalise with no-data pixels zeroed (exactly as in training)
                       ->  sliding 256x256 windows (overlap 64, Hann-weighted blending)
                       ->  LULC class map              (uint8, 0..6, 255 = no data)
                       ->  built-up-fraction raster    (uint8, predicted built-up %, 0..100, 255 = no data)
                           (kept under the old "runoff proxy" file/column names for compatibility)

Replace-not-duplicate: outputs are overwritten in place. If the checkpoint is NEWER than the existing
outputs they are regenerated automatically (stale bands from an older checkpoint are discarded); if
they are up to date nothing is recomputed. The band work folder is deleted once the GeoTIFFs are
complete, so no intermediate files stay on Drive.

Resumable: the tile is processed in horizontal bands (default 1024 rows). Every finished band is
saved to <work_dir>/band_XXXX_{lulc,proxy}.npy on Drive. After a disconnect simply call the function
again - finished bands are skipped. The GeoTIFFs are assembled once every band exists.

The runoff proxy is a smooth, patch-scale map: each window contributes its predicted impervious
fraction to all of its pixels (weighted blending in overlaps).

Example
-------
  python src/inference/predict_multi_task.py \
      --image data/preprocessed/2025-01-23/43QEA/features_9ch.tif \
      --checkpoint models/multi_task_unet_best.pth \
      --out-lulc predictions/lulc_mt_2025-01-23_43QEA.tif \
      --out-proxy predictions/runoff_proxy_2025-01-23_43QEA.tif
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import rasterio
import torch
from rasterio.windows import Window

NODATA = 255
CLASS_NAMES = ["Water", "Trees", "Shrubland", "Grassland", "Cropland", "Built-up", "Bare/Sparse"]
CLASS_COLORS = ["#419BDF", "#397D49", "#DFC35A", "#88B053", "#E49635", "#C4281B", "#A59B8F"]


def _hex_to_rgba(h):
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)


def _blend_window(size, floor=0.05):
    w1 = np.hanning(size + 2)[1:-1]
    w1 = np.maximum(w1 / w1.max(), floor)
    return np.outer(w1, w1).astype(np.float32)


def _positions(n, size, stride):
    pos = list(range(0, max(n - size, 0) + 1, stride))
    if pos[-1] + size < n:
        pos.append(n - size)
    return pos


def _atomic_save(path, arr):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


@torch.no_grad()
def _infer_region(model, data, mean, std, device, patch, overlap, batch_size, amp):
    """data (9,H,W) float32 HARMONISED true reflectance -> (lulc uint8 (H,W), proxy uint8 (H,W))."""
    from src.common.preprocessing import valid_mask_9ch
    _, H, W = data.shape
    pad_h, pad_w = max(0, patch - H), max(0, patch - W)
    if pad_h or pad_w:
        data = np.pad(data, ((0, 0), (0, pad_h), (0, pad_w)))
    Hp, Wp = data.shape[1:]
    stride = patch - overlap
    coords = [(r, c) for r in _positions(Hp, patch, stride) for c in _positions(Wp, patch, stride)]

    # skip windows that are (almost) entirely no-data (tile borders)
    valid_b02 = valid_mask_9ch(data)
    coords = [(r, c) for r, c in coords if valid_b02[r:r + patch, c:c + patch].mean() > 0.01]

    n_cls = len(CLASS_NAMES)
    prob = np.zeros((n_cls, Hp, Wp), np.float32)
    reg = np.zeros((Hp, Wp), np.float32)
    wsum = np.zeros((Hp, Wp), np.float32)
    w2d = _blend_window(patch)
    mean_ = mean.reshape(1, -1, 1, 1)
    std_ = std.reshape(1, -1, 1, 1)
    use_amp = amp and device.type == "cuda"

    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        batch = np.stack([data[:, r:r + patch, c:c + patch] for r, c in chunk])
        vb = valid_mask_9ch(batch)[:, None]                       # no-data -> 0 (= channel mean), as in training
        x = torch.from_numpy((((batch - mean_) / std_) * vb).astype(np.float32)).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            seg, rg = model(x)
        p = seg.float().softmax(1).cpu().numpy()
        f = torch.sigmoid(rg.float()).cpu().numpy()
        for k, (r, c) in enumerate(chunk):
            prob[:, r:r + patch, c:c + patch] += p[k] * w2d
            reg[r:r + patch, c:c + patch] += f[k] * w2d
            wsum[r:r + patch, c:c + patch] += w2d

    covered = wsum > 0
    lulc = np.full((Hp, Wp), NODATA, np.uint8)
    lulc[covered] = prob.argmax(0)[covered].astype(np.uint8)
    lulc[~valid_b02] = NODATA

    proxy = np.full((Hp, Wp), NODATA, np.uint8)
    proxy[covered] = np.rint(np.clip(reg[covered] / wsum[covered], 0, 1) * 100).astype(np.uint8)
    proxy[~valid_b02] = NODATA
    return lulc[:H, :W], proxy[:H, :W]


def predict_multitask_tile(image_path, checkpoint_path, out_lulc, out_proxy, work_dir=None,
                           patch=256, overlap=64, batch_size=16, block_rows=1024, margin=128,
                           device=None, amp=True, max_minutes=None, cleanup=True):
    """Returns True when both GeoTIFFs are complete, False if paused because of max_minutes."""
    from src.models.multi_task_unet import load_multitask_model
    from src.inference.predict_lulc import StackReader
    from src.common.preprocessing import harmonize_9ch, prep_from_checkpoint

    t_start = time.time()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_lulc, out_proxy = Path(out_lulc), Path(out_proxy)
    out_lulc.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(work_dir or (out_lulc.parent / f"_work_{out_lulc.stem}"))
    work_dir.mkdir(parents=True, exist_ok=True)

    import shutil
    ck_stat = Path(checkpoint_path).stat()
    ck_sig = f"{ck_stat.st_size}_{int(ck_stat.st_mtime)}"
    sig_file = work_dir / "_ckpt_sig.txt"

    outputs_exist = out_lulc.exists() and out_proxy.exists()
    if outputs_exist and min(out_lulc.stat().st_mtime, out_proxy.stat().st_mtime) >= ck_stat.st_mtime:
        shutil.rmtree(work_dir, ignore_errors=True)               # leftover bands of a finished run
        print("Outputs are up to date with the checkpoint - nothing to do:", out_lulc.name, out_proxy.name)
        return True
    if outputs_exist:
        print("Checkpoint is newer than the existing outputs -> regenerating (old files will be replaced).")
        for f in (out_lulc, out_proxy, out_lulc.with_suffix(".json")):
            if f.exists():
                f.unlink()
    has_bands = any(work_dir.glob("band_*.npy*"))
    if has_bands and (not sig_file.exists() or sig_file.read_text().strip() != ck_sig):
        print("Work folder has bands from an unknown/older checkpoint -> discarding them.")
        for f in work_dir.glob("band_*.npy*"):
            f.unlink()
    work_dir.mkdir(parents=True, exist_ok=True)
    sig_file.write_text(ck_sig)

    model, ck = load_multitask_model(checkpoint_path, device=device)
    mean = np.asarray(ck["norm_mean"], np.float32)
    std = np.asarray(ck["norm_std"], np.float32)
    prep = prep_from_checkpoint(ck)
    if "preprocessing" not in ck:
        raise ValueError("This checkpoint has no 'preprocessing' entry (trained by the old LULC3). Retrain with v3.")

    with StackReader(image_path) as src:
        H, W = src.height, src.width
        crs, transform = src.crs, src.transform
        res = (abs(transform.a), abs(transform.e))
        offset = 0.0 if src.offset_applied else float(prep["boa_offset"])
        print(f"input: {src.mode} | BOA offset {'already removed by the reader' if src.offset_applied else f'removed here ({offset})'}")
        starts = list(range(0, H, block_rows))
        print(f"Tile {W}x{H} px | {len(starts)} bands of {block_rows} rows | device {device}")

        for bi, r0 in enumerate(starts):
            f_l, f_p = work_dir / f"band_{bi:04d}_lulc.npy", work_dir / f"band_{bi:04d}_proxy.npy"
            if f_l.exists() and f_p.exists():
                continue
            r1 = min(H, r0 + block_rows)
            ra, rb = max(0, r0 - margin), min(H, r1 + margin)
            t0 = time.time()
            data = harmonize_9ch(src.read_rows(ra, rb), offset)
            lulc, proxy = _infer_region(model, data, mean, std, device, patch, overlap, batch_size, amp)
            _atomic_save(f_l, lulc[r0 - ra:r1 - ra])
            _atomic_save(f_p, proxy[r0 - ra:r1 - ra])
            del data, lulc, proxy
            print(f"  band {bi + 1}/{len(starts)} (rows {r0}-{r1}) done in {time.time() - t0:.0f}s", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if max_minutes is not None and (time.time() - t_start) > max_minutes * 60 and bi + 1 < len(starts):
                print(f"Time budget reached - {bi + 1}/{len(starts)} bands saved. Run again to continue.")
                return False

    # ---- assemble GeoTIFFs --------------------------------------------------------------
    base = dict(driver="GTiff", height=H, width=W, count=1, dtype="uint8", crs=crs,
                transform=transform, nodata=NODATA, compress="deflate", tiled=True,
                blockxsize=512, blockysize=512)
    counts = np.zeros(len(CLASS_NAMES), np.int64)
    tmp_l, tmp_p = out_lulc.with_name(out_lulc.name + ".tmp"), out_proxy.with_name(out_proxy.name + ".tmp")
    with rasterio.open(tmp_l, "w", **base) as dl, rasterio.open(tmp_p, "w", **base) as dp:
        for bi, r0 in enumerate(starts):
            lulc = np.load(work_dir / f"band_{bi:04d}_lulc.npy")
            proxy = np.load(work_dir / f"band_{bi:04d}_proxy.npy")
            win = Window(0, r0, W, lulc.shape[0])
            dl.write(lulc, 1, window=win)
            dp.write(proxy, 1, window=win)
            counts += np.bincount(lulc[lulc != NODATA].ravel(), minlength=len(CLASS_NAMES))[:len(CLASS_NAMES)]
        dl.write_colormap(1, {i: _hex_to_rgba(c) for i, c in enumerate(CLASS_COLORS)})
        dl.update_tags(classes=json.dumps(CLASS_NAMES), source="multi_task_unet")
        dp.update_tags(description="predicted WorldCover-style built-up fraction (%) from the multi-task regression "
                                   "head (patch scale); 255 = no data")
    os.replace(tmp_l, out_lulc)
    os.replace(tmp_p, out_proxy)

    area_km2 = float(abs(res[0] * res[1])) / 1e6
    total = int(counts.sum())
    stats = {"valid_pixels": total, "pixel_area_km2": area_km2,
             "classes": {n: {"pixels": int(c), "area_km2": float(c * area_km2),
                             "percent": float(100.0 * c / max(total, 1))}
                         for n, c in zip(CLASS_NAMES, counts)}}
    out_lulc.with_suffix(".json").write_text(json.dumps(stats, indent=2))

    if cleanup:
        shutil.rmtree(work_dir, ignore_errors=True)
    print("Saved:", out_lulc, "\n       ", out_proxy)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="raw tile folder (preferred) or 9-channel GeoTIFF")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-lulc", required=True)
    ap.add_argument("--out-proxy", required=True)
    ap.add_argument("--patch-size", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block-rows", type=int, default=1024)
    ap.add_argument("--max-minutes", type=float, default=None)
    a = ap.parse_args()
    predict_multitask_tile(a.image, a.checkpoint, a.out_lulc, a.out_proxy, patch=a.patch_size,
                           overlap=a.overlap, batch_size=a.batch_size, block_rows=a.block_rows,
                           max_minutes=a.max_minutes)


if __name__ == "__main__":
    main()
