"""
src/inference/predict_lulc.py   (LULC2 v2)
==========================================
Sliding-window inference over full Sentinel-2 tiles.

Input: a 9-channel GeoTIFF (Member 1 features_9ch.tif) OR a raw tile folder with
B02/B03/B04/B08/B11/B12.tif (indices computed on the fly). In BOTH cases the checkpoint's own
preprocessing is applied (BOA offset removal, channel subset, no-data handling), so a v1 model
and a v2 model can be run on the same input without mismatch.

Functions
  predict_lulc(...)             one scene -> class GeoTIFF (+ optional probability GeoTIFF)
  predict_tile_multidate(...)   NEW: all dates of one tile in one pass ->
                                  * class map per date
                                  * multi-temporal fusion map (mean of per-date softmax over the
                                    dates where the pixel is observed)  - uses only test IMAGES,
                                    never test labels, so it is a legitimate inference strategy
                                  * confusion matrix per date and for the fusion vs reference
                                  * temporal consistency (share of pixels with the same class on all dates)
                                Resumable per row block (Colab-safe).
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from src.common.preprocessing import harmonize_9ch, valid_mask_9ch, prep_from_checkpoint, EPS

CLASS_NAMES = ["Water", "Trees", "Shrubland", "Grassland", "Cropland", "Built-up", "Bare/Sparse"]
CLASS_COLORS = ["#419BDF", "#397D49", "#DFC35A", "#88B053", "#E49635", "#C4281B", "#A59B8F"]
NODATA = 255
RAW_BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]


def _local_tmp_dir():
    base = Path("/content") if Path("/content").exists() else Path("/tmp")
    d = base / "tmp_lulc_predict"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _copy_to_final(tmp_path, final_path):
    final_path = Path(final_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    part = final_path.with_name(final_path.name + ".partial")
    shutil.copyfile(tmp_path, part)
    os.replace(part, final_path)
    Path(tmp_path).unlink(missing_ok=True)


def is_valid_raster(path, count=None, shape=None):
    try:
        with rasterio.open(path) as src:
            if count is not None and src.count != count:
                return False
            if shape is not None and (src.height, src.width) != tuple(shape):
                return False
            src.read(1, window=Window(0, 0, min(64, src.width), min(64, src.height)))
        return True
    except Exception:
        return False


def _hex_to_rgba(h):
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)


class StackReader:
    """
    (9, rows, W) float32 strips.
      raw tile folder : TRUE reflectance, (DN - boa_offset_dn)/10000 with the offset from scene.json
                        (or the ESA date rule if scene.json is missing)  -> offset_applied = True
      9-channel stack : Member-1 units (DN/10000, offset NOT removed)     -> offset_applied = False
    """

    def __init__(self, path):
        self.path = Path(path)
        self._handles = []
        if self.path.is_dir():
            self.mode = "raw"
            self.ref = rasterio.open(self.path / "B02.tif")
            self._handles.append(self.ref)
            self.src = {}
            for b in RAW_BANDS[1:]:
                h = rasterio.open(self.path / f"{b}.tif")
                self._handles.append(h)
                if (h.width, h.height) != (self.ref.width, self.ref.height) or h.transform != self.ref.transform:
                    v = WarpedVRT(h, crs=self.ref.crs, transform=self.ref.transform, width=self.ref.width,
                                  height=self.ref.height, resampling=Resampling.bilinear)
                    self._handles.append(v)
                    self.src[b] = v
                else:
                    self.src[b] = h
            base = self.ref
            self.offset_dn = self._offset_dn()
            self.offset_applied = True
        else:
            self.mode = "stack"
            self.ds = rasterio.open(self.path)
            self._handles.append(self.ds)
            if self.ds.count != 9:
                raise ValueError(f"{path} has {self.ds.count} bands, expected 9")
            base = self.ds
            self.offset_dn = 0.0
            self.offset_applied = self.ds.tags().get("offset_removed") == "true"
        self.height, self.width = base.height, base.width
        self.crs, self.transform = base.crs, base.transform

    def _offset_dn(self):
        sj = self.path / "scene.json"
        if sj.exists():
            return float(json.loads(sj.read_text()).get("boa_offset_dn", 0))
        from src.common.region import offset_dn_for
        guess = offset_dn_for(None, self.path.parent.name)
        print(f"  [StackReader] no scene.json in {self.path} - assuming BOA offset {guess} DN from the date")
        return float(guess)

    def read_rows(self, r0, r1):
        win = Window(0, r0, self.width, r1 - r0)
        if self.mode == "stack":
            return np.nan_to_num(self.ds.read(window=win).astype(np.float32))
        dn = [self.ref.read(1, window=win).astype(np.float32)] + \
             [self.src[k].read(1, window=win).astype(np.float32) for k in RAW_BANDS[1:]]
        valid = dn[0] > 0
        b = [np.where(valid, np.maximum((d - self.offset_dn) / 10000.0, 1e-4), 0).astype(np.float32) for d in dn]
        z = np.zeros_like(b[0])
        return np.stack(b + [z, z, z]).astype(np.float32)     # indices recomputed by harmonize_9ch

    def close(self):
        for h in reversed(self._handles):
            try:
                h.close()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def build_9ch_stack(raw_tile_dir, output_path, strip_rows=1024, overwrite=False, boa_offset=0.0):
    """9-channel GeoTIFF in TRUE reflectance (raw reader removes the offset; tagged 'offset_removed')."""
    output_path = Path(output_path)
    with rasterio.open(Path(raw_tile_dir) / "B02.tif") as ref:
        shape, profile = (ref.height, ref.width), ref.profile.copy()
    if output_path.exists() and not overwrite and is_valid_raster(output_path, 9, shape):
        print(f"9-channel stack already exists - skip: {output_path}")
        return output_path
    profile.update(driver="GTiff", count=9, dtype="float32", nodata=None, compress="deflate", predictor=3,
                   tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
    profile.pop("photometric", None)
    tmp = _local_tmp_dir() / (output_path.stem + "_build.tif")
    with StackReader(raw_tile_dir) as rd, rasterio.open(tmp, "w", **profile) as dst:
        for r0 in range(0, rd.height, strip_rows):
            r1 = min(rd.height, r0 + strip_rows)
            dst.write(harmonize_9ch(rd.read_rows(r0, r1), boa_offset), window=Window(0, r0, rd.width, r1 - r0))
        for i, n in enumerate(["B02", "B03", "B04", "B08", "B11", "B12", "NDVI", "NDWI", "NDBI"], 1):
            dst.set_band_description(i, n)
        dst.update_tags(offset_removed="true")
    _copy_to_final(tmp, output_path)
    return output_path


def make_weight_map(patch_size, min_weight=0.05):
    ramp = np.minimum(np.arange(patch_size) + 0.5, patch_size - np.arange(patch_size) - 0.5)
    w1 = np.clip(ramp / ramp.max(), min_weight, 1.0)
    return np.outer(w1, w1).astype(np.float32)


def _starts(length, patch, stride):
    if length <= patch:
        return [0]
    s = list(range(0, length - patch + 1, stride))
    if s[-1] != length - patch:
        s.append(length - patch)
    return s


class ModelRunner:
    """Holds a checkpoint + its preprocessing; turns a raw region into class probabilities."""

    def __init__(self, checkpoint_path, device=None, patch_size=256, overlap=64, batch_size=16,
                 amp=True, tta=False):
        import torch
        from src.models.seg_unet import load_seg_model
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, ck = load_seg_model(checkpoint_path, device=self.device)
        self.prep = prep_from_checkpoint(ck)
        self.channels = list(self.prep["channels"])
        self.num_classes = int(ck["model_config"]["num_classes"])
        self.mean = torch.tensor(ck["norm_mean"], dtype=torch.float32, device=self.device).view(-1, 1, 1)
        self.std = torch.tensor(ck["norm_std"], dtype=torch.float32, device=self.device).view(-1, 1, 1)
        self.P, self.stride = patch_size, patch_size - overlap
        if not (0 <= overlap < patch_size):
            raise ValueError("overlap must be in [0, patch_size)")
        self.batch_size, self.amp, self.tta = batch_size, amp, tta
        self.wmap = torch.from_numpy(make_weight_map(patch_size)).to(self.device)
        self.ckpt_path = str(checkpoint_path)

    def probs(self, region_raw, offset_applied=False):
        """region (9,h,w) -> (probs (C,h,w) torch, valid (h,w) numpy bool).
        offset_applied=True: input is already true reflectance (raw reader) -> do not subtract again."""
        torch, F = self.torch, self.torch.nn.functional
        region = harmonize_9ch(region_raw, 0.0 if offset_applied else self.prep["boa_offset"])
        valid = valid_mask_9ch(region)
        _, h, w = region.shape
        x = torch.from_numpy(region).to(self.device)
        x = (x - self.mean) / self.std
        x = x * torch.from_numpy(valid).to(self.device).unsqueeze(0)     # no-data -> 0 (= channel mean)
        x = x[self.channels]
        ph, pw = max(0, self.P - h), max(0, self.P - w)
        if ph or pw:
            x = F.pad(x.unsqueeze(0), (0, pw, 0, ph)).squeeze(0)
        H2, W2 = x.shape[1], x.shape[2]
        acc = torch.zeros((self.num_classes, H2, W2), dtype=torch.float32, device=self.device)
        wsum = torch.zeros((H2, W2), dtype=torch.float32, device=self.device)
        coords = [(yy, xx) for yy in _starts(H2, self.P, self.stride) for xx in _starts(W2, self.P, self.stride)]
        vt = torch.from_numpy(valid).to(self.device)
        coords = [(yy, xx) for yy, xx in coords if bool(vt[yy:yy + self.P, xx:xx + self.P].any())]
        use_amp = self.amp and self.device.type == "cuda"
        P, bs = self.P, self.batch_size
        with torch.no_grad():
            i = 0
            while i < len(coords):
                cb = coords[i:i + bs]
                try:
                    batch = torch.stack([x[:, yy:yy + P, xx:xx + P] for yy, xx in cb])
                    with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                        pr = self.model(batch).float().softmax(1)
                        if self.tta:
                            pr += self.model(batch.flip(-1)).float().softmax(1).flip(-1)
                            pr += self.model(batch.flip(-2)).float().softmax(1).flip(-2)
                            pr /= 3.0
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if bs == 1:
                        raise
                    bs = max(1, bs // 2)
                    print(f"  [OOM] batch size -> {bs}")
                    continue
                pr = pr * self.wmap
                for j, (yy, xx) in enumerate(cb):
                    acc[:, yy:yy + P, xx:xx + P] += pr[j]
                    wsum[yy:yy + P, xx:xx + P] += self.wmap
                i += len(cb)
        probs = acc / wsum.clamp_min(1e-8)
        return probs[:, :h, :w], valid


def _write_class_tif(path, arrays_by_block, blocks, H, W, crs, transform, tags):
    base = dict(driver="GTiff", height=H, width=W, crs=crs, transform=transform, tiled=True,
                blockxsize=512, blockysize=512, compress="lzw")
    tmp = _local_tmp_dir() / (Path(path).stem + "_tmp.tif")
    counts = np.zeros(256, dtype=np.int64)
    with rasterio.open(tmp, "w", count=1, dtype="uint8", nodata=NODATA, **base) as dst:
        for (r0, r1), arr in zip(blocks, arrays_by_block()):
            dst.write(arr, 1, window=Window(0, r0, W, r1 - r0))
            counts += np.bincount(arr.ravel(), minlength=256)
        cmap = {i: _hex_to_rgba(c) for i, c in enumerate(CLASS_COLORS)}
        cmap[NODATA] = (0, 0, 0, 0)
        dst.write_colormap(1, cmap)
        dst.set_band_description(1, "LULC class (0-6), 255 = no data")
        dst.update_tags(**{f"class_{i}": n for i, n in enumerate(CLASS_NAMES)}, **{k: str(v) for k, v in tags.items()})
    _copy_to_final(tmp, path)
    return counts


def _area_stats(counts, transform):
    px_km2 = abs(transform.a * transform.e) / 1e6
    valid = int(counts[:len(CLASS_NAMES)].sum())
    return {"pixel_area_km2": px_km2, "valid_pixels": valid, "nodata_pixels": int(counts[NODATA]),
            "classes": {n: {"pixels": int(counts[i]), "area_km2": float(counts[i] * px_km2),
                            "percent": float(100 * counts[i] / max(valid, 1))} for i, n in enumerate(CLASS_NAMES)}}


def predict_lulc(image_path, checkpoint_path, output_path, prob_output_path=None, patch_size=256, overlap=64,
                 batch_size=16, block_rows=1024, tta=False, device=None, overwrite=False, amp=True):
    """Single scene -> class GeoTIFF (+ optional 7-band uint8 probability GeoTIFF)."""
    import torch
    output_path = Path(output_path)
    reader = StackReader(image_path)
    H, W = reader.height, reader.width
    if output_path.exists() and not overwrite and is_valid_raster(output_path, 1, (H, W)) and \
            (prob_output_path is None or is_valid_raster(prob_output_path, 7, (H, W))):
        reader.close()
        print(f"Prediction already exists - skip: {output_path}")
        return output_path
    runner = ModelRunner(checkpoint_path, device, patch_size, overlap, batch_size, amp, tta)
    pdir = output_path.parent / "_partial" / output_path.stem
    meta = {"image": str(image_path), "ckpt": str(checkpoint_path), "mtime": os.path.getmtime(checkpoint_path),
            "overlap": overlap, "block_rows": block_rows, "tta": tta, "probs": prob_output_path is not None}
    if (pdir / "meta.json").exists() and json.loads((pdir / "meta.json").read_text()) != json.loads(json.dumps(meta)):
        shutil.rmtree(pdir)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "meta.json").write_text(json.dumps(meta))
    blocks = [(r0, min(H, r0 + block_rows)) for r0 in range(0, H, block_rows)]
    t0 = time.time()
    for bi, (r0, r1) in enumerate(blocks):
        bfile = pdir / f"block_{bi:03d}.npz"
        if bfile.exists():
            continue
        er0, er1 = max(0, r0 - patch_size), min(H, r1 + patch_size)
        probs, valid = runner.probs(reader.read_rows(er0, er1), reader.offset_applied)
        a = r0 - er0
        probs, valid = probs[:, a:a + (r1 - r0)], valid[a:a + (r1 - r0)]
        cls = probs.argmax(0).to(torch.uint8).cpu().numpy()
        cls[~valid] = NODATA
        save = {"cls": cls}
        if prob_output_path is not None:
            pu8 = (probs * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            pu8[:, ~valid] = 0
            save["probs"] = pu8
        np.savez_compressed(pdir / f"block_{bi:03d}.tmp.npz", **save)
        os.replace(pdir / f"block_{bi:03d}.tmp.npz", bfile)
        print(f"  block {bi + 1}/{len(blocks)} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    reader.close()

    def cls_iter():
        for bi in range(len(blocks)):
            with np.load(pdir / f"block_{bi:03d}.npz") as z:
                yield z["cls"]
    counts = _write_class_tif(output_path, cls_iter, blocks, H, W, reader.crs, reader.transform,
                              {"model": checkpoint_path, "source_image": image_path, "overlap": overlap})
    if prob_output_path is not None:
        base = dict(driver="GTiff", height=H, width=W, crs=reader.crs, transform=reader.transform, tiled=True,
                    blockxsize=512, blockysize=512, compress="lzw")
        tmp = _local_tmp_dir() / f"{output_path.stem}_probs.tif"
        with rasterio.open(tmp, "w", count=7, dtype="uint8", nodata=0, **base) as dst:
            for bi, (r0, r1) in enumerate(blocks):
                with np.load(pdir / f"block_{bi:03d}.npz") as z:
                    dst.write(z["probs"], window=Window(0, r0, W, r1 - r0))
            for i, n in enumerate(CLASS_NAMES, 1):
                dst.set_band_description(i, f"P({n}) x255")
        _copy_to_final(tmp, prob_output_path)
    output_path.with_suffix(".json").write_text(json.dumps(
        {"output": str(output_path), **_area_stats(counts, reader.transform)}, indent=2))
    shutil.rmtree(pdir, ignore_errors=True)
    print(f"Saved {output_path} in {(time.time() - t0) / 60:.1f} min")
    return output_path


def predict_tile_multidate(inputs_by_date, checkpoint_path, ref_mask_path, out_dir, tile, tag="v2",
                           patch_size=256, overlap=64, batch_size=16, block_rows=1024, tta=False,
                           device=None, amp=True, write_per_date_tifs=True, eval_mask=None):
    """
    inputs_by_date : {"2025-01-23": <raw tile dir or 9ch tif>, ...}  (one tile, several dates)
    Writes  out_dir/lulc_{tag}_{date}_{tile}.tif, out_dir/lulc_{tag}_fused_{tile}.tif and
            out_dir/multidate_{tag}_{tile}.json (confusion per date + fused, temporal consistency).
    eval_mask : optional (H,W) bool - accuracy is computed only there (block splits: the test blocks).
    """
    import torch
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dates = sorted(inputs_by_date)
    readers = {d: StackReader(inputs_by_date[d]) for d in dates}
    H, W = readers[dates[0]].height, readers[dates[0]].width
    crs, transform = readers[dates[0]].crs, readers[dates[0]].transform
    for d, r in readers.items():
        if (r.height, r.width) != (H, W) or r.transform != transform:
            raise ValueError(f"{d}: grid differs from {dates[0]}")
    runner = ModelRunner(checkpoint_path, device, patch_size, overlap, batch_size, amp, tta)
    C = runner.num_classes
    pdir = out_dir / "_partial" / f"multidate_{tag}_{tile}"
    meta = {"inputs": {d: str(v) for d, v in inputs_by_date.items()}, "ckpt": str(checkpoint_path),
            "mtime": os.path.getmtime(checkpoint_path), "overlap": overlap, "block_rows": block_rows, "tta": tta,
            "eval_mask_px": int(eval_mask.sum()) if eval_mask is not None else None}
    if (pdir / "meta.json").exists() and json.loads((pdir / "meta.json").read_text()) != json.loads(json.dumps(meta)):
        shutil.rmtree(pdir)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "meta.json").write_text(json.dumps(meta))
    ref = rasterio.open(ref_mask_path)
    if (ref.height, ref.width) != (H, W) or ref.transform != transform:
        raise ValueError("Reference mask is not on the image grid.")
    blocks = [(r0, min(H, r0 + block_rows)) for r0 in range(0, H, block_rows)]
    t0 = time.time()
    for bi, (r0, r1) in enumerate(blocks):
        bfile = pdir / f"block_{bi:03d}.npz"
        if bfile.exists():
            continue
        er0, er1 = max(0, r0 - patch_size), min(H, r1 + patch_size)
        a, n = r0 - er0, r1 - r0
        lab = ref.read(1, window=Window(0, r0, W, n)).astype(np.int64)
        if eval_mask is not None:
            lab[~eval_mask[r0:r1]] = 255
        psum = torch.zeros((C, n, W), dtype=torch.float32, device=runner.device)
        nobs = np.zeros((n, W), np.int16)
        cls_d = np.full((len(dates), n, W), NODATA, np.uint8)
        cms = np.zeros((len(dates) + 1, C, C), np.int64)
        for k, d in enumerate(dates):
            probs, valid = runner.probs(readers[d].read_rows(er0, er1), readers[d].offset_applied)
            probs, valid = probs[:, a:a + n], valid[a:a + n]
            vt = torch.from_numpy(valid).to(runner.device)
            psum += probs * vt.unsqueeze(0)
            nobs += valid
            c = probs.argmax(0).to(torch.uint8).cpu().numpy()
            c[~valid] = NODATA
            cls_d[k] = c
            ok = (lab < C) & valid
            cms[k] = np.bincount(lab[ok] * C + c[ok].astype(np.int64), minlength=C * C).reshape(C, C)
            del probs
        fused = psum.argmax(0).to(torch.uint8).cpu().numpy()
        fused[nobs == 0] = NODATA
        ok = (lab < C) & (nobs > 0)
        cms[-1] = np.bincount(lab[ok] * C + fused[ok].astype(np.int64), minlength=C * C).reshape(C, C)
        all_obs = (cls_d != NODATA).all(0)
        same = all_obs & (cls_d == cls_d[0:1]).all(0)
        np.savez_compressed(pdir / f"block_{bi:03d}.tmp.npz", cls=cls_d, fused=fused, cms=cms,
                            consist=np.array([int(same.sum()), int(all_obs.sum())]))
        os.replace(pdir / f"block_{bi:03d}.tmp.npz", bfile)
        del psum
        if runner.device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [{tile}] block {bi + 1}/{len(blocks)} x {len(dates)} dates ({(time.time() - t0) / 60:.1f} min)",
              flush=True)
    ref.close()
    for r in readers.values():
        r.close()

    cms_total = np.zeros((len(dates) + 1, C, C), np.int64)
    consist = np.zeros(2, np.int64)
    for bi in range(len(blocks)):
        with np.load(pdir / f"block_{bi:03d}.npz") as z:
            cms_total += z["cms"]
            consist += z["consist"]

    def it(key, k=None):
        def gen():
            for bi in range(len(blocks)):
                with np.load(pdir / f"block_{bi:03d}.npz") as z:
                    yield z[key] if k is None else z[key][k]
        return gen
    tags = {"model": checkpoint_path, "overlap": overlap}
    if write_per_date_tifs:
        for k, d in enumerate(dates):
            _write_class_tif(out_dir / f"lulc_{tag}_{d}_{tile}.tif", it("cls", k), blocks, H, W, crs, transform,
                             {**tags, "date": d})
    fused_counts = _write_class_tif(out_dir / f"lulc_{tag}_fused_{tile}.tif", it("fused"), blocks, H, W, crs,
                                    transform, {**tags, "fusion": "mean softmax over " + ",".join(dates)})
    res = {"tile": tile, "dates": dates, "checkpoint": str(checkpoint_path),
           "confusion_per_date": {d: cms_total[k].tolist() for k, d in enumerate(dates)},
           "confusion_fused": cms_total[-1].tolist(),
           "temporal_consistency": float(consist[0] / max(consist[1], 1)),
           "fused_area": _area_stats(fused_counts, transform)}
    (out_dir / f"multidate_{tag}_{tile}.json").write_text(json.dumps(res, indent=2))
    shutil.rmtree(pdir, ignore_errors=True)
    print(f"[{tile}] done in {(time.time() - t0) / 60:.1f} min | temporal consistency "
          f"{res['temporal_consistency']:.3f}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--probs-output", default=None)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    predict_lulc(a.image, a.checkpoint, a.output, a.probs_output, overlap=a.overlap, batch_size=a.batch_size,
                 tta=a.tta, overwrite=a.overwrite)


if __name__ == "__main__":
    main()
