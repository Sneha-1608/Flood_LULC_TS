"""
src/uncertainty/prob_maps.py   (Member 4 - M4)
==============================================
Calibrated class-probability maps of whole Sentinel-2 tiles for the map sampler.

  v2 checkpoint (LULC2) + temperature T (calibration.py)
  -> softmax(logits / T) per date (sliding window, Hann blending: LULC2's ModelRunner)
  -> mean over the available dates (multi-date fusion, as in LULC2 E2)
  -> area-average to the uncertainty grid (default 30 m = 3 x 3 Sentinel-2 pixels)
  -> uint8 GeoTIFF, 7 bands, probability x 250 (255 = no data)          probs_<tile>.tif
  + per-date arg-max maps at 30 m (for the date-ensemble comparison)     argmax_<date>_<tile>.tif
Resumable per 1024-row block.
"""
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window

NODATA = 255
SCALE = 250.0


def _scaled_runner(ckpt, T, device=None, patch_size=256, overlap=64, batch_size=16):
    import torch
    from src.inference.predict_lulc import ModelRunner
    runner = ModelRunner(ckpt, device, patch_size, overlap, batch_size, amp=True, tta=False)

    class _T(torch.nn.Module):
        def __init__(self, m, t):
            super().__init__()
            self.m, self.t = m, float(t)

        def forward(self, x):
            return self.m(x) / self.t

    runner.model = _T(runner.model, T).eval()
    return runner


def _pool(a, f):
    """mean over f x f blocks along the last two axes (shape must be divisible by f)."""
    *lead, h, w = a.shape
    return a.reshape(*lead, h // f, f, w // f, f).mean(axis=(-3, -1))


def prob_map_tile(tile, inputs_by_date, ckpt, T, out_dir, factor=3, block_rows=1026, device=None,
                  batch_size=16, overlap=64):
    """inputs_by_date {date: raw tile folder}. Writes out_dir/probs_<tile>.tif and argmax_<date>_<tile>.tif."""
    import torch
    from src.inference.predict_lulc import StackReader
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"probs_{tile}.tif"
    if out.exists():
        return out
    block_rows = (block_rows // factor) * factor
    dates = sorted(inputs_by_date)
    readers = {d: StackReader(inputs_by_date[d]) for d in dates}
    H, W = readers[dates[0]].height, readers[dates[0]].width
    crs, tr = readers[dates[0]].crs, readers[dates[0]].transform
    Hc, Wc = H // factor, W // factor
    runner = _scaled_runner(ckpt, T, device, batch_size=batch_size, overlap=overlap)
    C, P = runner.num_classes, runner.P
    part = out_dir / "_partial" / tile
    meta = {"dates": dates, "ckpt": str(ckpt), "T": round(float(T), 6), "factor": factor, "block_rows": block_rows}
    if (part / "meta.json").exists() and json.loads((part / "meta.json").read_text()) != meta:
        shutil.rmtree(part)
    part.mkdir(parents=True, exist_ok=True)
    (part / "meta.json").write_text(json.dumps(meta))
    t0 = time.time()
    blocks = [(r0, min(Hc * factor, r0 + block_rows)) for r0 in range(0, Hc * factor, block_rows)]
    for bi, (r0, r1) in enumerate(blocks):
        f = part / f"b{bi:03d}.npz"
        if f.exists():
            continue
        er0, er1 = max(0, r0 - P), min(H, r1 + P)
        a, n = r0 - er0, r1 - r0
        psum = np.zeros((C, n, Wc * factor), np.float32)
        nobs = np.zeros((n, Wc * factor), np.float32)
        amax = []
        for d in dates:
            pr, valid = runner.probs(readers[d].read_rows(er0, er1), readers[d].offset_applied)
            pr = pr[:, a:a + n, :Wc * factor].cpu().numpy()
            v = valid[a:a + n, :Wc * factor].astype(np.float32)
            psum += pr * v
            nobs += v
            pd_ = _pool(pr * v, factor)
            vd = _pool(v, factor)
            am = np.where(vd > 0.5, pd_.argmax(0), NODATA).astype(np.uint8)
            amax.append(am)
            del pr
        cov = _pool((nobs > 0).astype(np.float32), factor)                               # share of fine pixels observed
        pm = _pool(psum, factor) / np.maximum(_pool(nobs, factor), 1e-6)
        q = np.clip(np.rint(pm * SCALE), 0, 250).astype(np.uint8)
        q[:, cov < 0.5] = NODATA
        tmp = part / f"b{bi:03d}.tmp.npz"
        np.savez_compressed(tmp, q=q, amax=np.stack(amax))
        os.replace(tmp, f)
        if runner.device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [{tile}] block {bi + 1}/{len(blocks)} x {len(dates)} dates ({(time.time() - t0) / 60:.1f} min)",
              flush=True)
    for r in readers.values():
        r.close()
    trc = tr * Affine.scale(factor)
    prof = dict(driver="GTiff", height=Hc, width=Wc, crs=crs, transform=trc, dtype="uint8", nodata=NODATA,
                compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    tmp = out_dir / f"probs_{tile}.tmp.tif"
    amp_ = {d: out_dir / f"argmax_{d}_{tile}.tmp.tif" for d in dates}
    with rasterio.open(tmp, "w", count=C, **prof) as dst:
        dsts = {d: rasterio.open(p, "w", count=1, **prof) for d, p in amp_.items()}
        try:
            for bi, (r0, r1) in enumerate(blocks):
                with np.load(part / f"b{bi:03d}.npz") as z:
                    win = Window(0, r0 // factor, Wc, (r1 - r0) // factor)
                    dst.write(z["q"], window=win)
                    for k, d in enumerate(dates):
                        dsts[d].write(z["amax"][k][None], window=win)
        finally:
            for x in dsts.values():
                x.close()
        dst.update_tags(scale=str(SCALE), dates=",".join(dates), temperature=str(T), checkpoint=str(ckpt),
                        description="calibrated class probabilities x 250, mean over dates, 3x3 area mean")
    for d, p in amp_.items():
        os.replace(p, out_dir / f"argmax_{d}_{tile}.tif")
    os.replace(tmp, out)
    shutil.rmtree(part, ignore_errors=True)
    print(f"[{tile}] probability map {Hc}x{Wc} @ {abs(trc.a):.0f} m in {(time.time() - t0) / 60:.1f} min")
    return out
