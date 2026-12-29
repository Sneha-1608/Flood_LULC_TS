"""
src/dataprep/labels_patches.py   (global toolkit)
================================================
* make_label_mask()  ESA WorldCover (10 m) -> 7-class mask on each Sentinel-2 tile grid
* make_patches()     256 x 256 x 9 patches in TRUE surface reflectance (offset from scene.json removed),
                     indices from corrected bands, only patches inside the AOI and with enough valid data.
Patch convention is written to data/patches/patch_convention.json so LULC2 knows not to subtract
the offset again (Pune v1 patches have no such file -> legacy handling in LULC2).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

IGNORE = 255
EPS = 1e-10


def make_label_mask(ref_b02, out_tif, class_map, version="v200"):
    import planetary_computer
    import pystac_client
    import rasterio
    from rasterio.warp import reproject, Resampling, transform_bounds
    out_tif = Path(out_tif)
    if out_tif.exists():
        return out_tif
    with rasterio.open(ref_b02) as s:
        H, W, crs, tr, b = s.height, s.width, s.crs, s.transform, s.bounds
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                    modifier=planetary_computer.sign_inplace)
    items = [it for it in cat.search(collections=["esa-worldcover"], bbox=transform_bounds(crs, "EPSG:4326", *b)).items()
             if version in it.id]
    if not items:
        raise RuntimeError(f"No ESA WorldCover {version} item for {ref_b02}")
    wc = np.zeros((H, W), np.uint8)
    for it in items:
        tmp = np.zeros((H, W), np.uint8)
        with rasterio.open(it.assets["map"].href) as src:
            reproject(rasterio.band(src, 1), tmp, src_transform=src.transform, src_crs=src.crs, src_nodata=0,
                      dst_transform=tr, dst_crs=crs, dst_nodata=0, resampling=Resampling.nearest)
        wc[(tmp != 0) & (wc == 0)] = tmp[(tmp != 0) & (wc == 0)]
    lab = np.full((H, W), IGNORE, np.uint8)
    for k, v in class_map.items():
        lab[wc == int(k)] = int(v)
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_tif, "w", driver="GTiff", height=H, width=W, count=1, dtype="uint8", crs=crs, transform=tr,
                       nodata=IGNORE, compress="lzw", tiled=True) as dst:
        dst.write(lab, 1)
        dst.update_tags(source=f"ESA WorldCover {version}", class_map=json.dumps({int(k): int(v) for k, v in class_map.items()}))
    return out_tif


def aoi_mask_for_tile(aoi_gdf, ref_b02):
    import rasterio
    from rasterio.features import geometry_mask
    with rasterio.open(ref_b02) as s:
        g = aoi_gdf.to_crs(s.crs).geometry.iloc[0]
        return ~geometry_mask([g.__geo_interface__], out_shape=(s.height, s.width), transform=s.transform)


def make_patches(tile_dir, date, tile, out_root, aoi_mask, size=256, min_valid=0.9, min_aoi=0.1, dtype="float16"):
    """Returns metadata rows; skips patches already on disk (resumable)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import Window
    tile_dir = Path(tile_dir)
    sc = json.loads((tile_dir / "scene.json").read_text())
    off = float(sc.get("boa_offset_dn", 0))
    out_dir = Path(out_root) / date / tile
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with rasterio.open(tile_dir / "B02.tif") as ref:
        H, W, crs, tr = ref.height, ref.width, ref.crs, ref.transform
        srcs = {"B02": ref}
        opened = []
        for b in ["B03", "B04", "B08", "B11", "B12"]:
            s = rasterio.open(tile_dir / f"{b}.tif")
            opened.append(s)
            if (s.width, s.height) != (W, H):
                s = WarpedVRT(s, crs=crs, transform=tr, width=W, height=H, resampling=Resampling.bilinear)
                opened.append(s)
            srcs[b] = s
        try:
            for r in range(0, H - size + 1, size):
                for c in range(0, W - size + 1, size):
                    af = aoi_mask[r:r + size, c:c + size].mean()
                    if af < min_aoi:
                        continue
                    name = f"{date}_{tile}_r{r}_c{c}.npy"
                    p = out_dir / name
                    win = Window(c, r, size, size)
                    if p.exists():
                        b02 = None
                    else:
                        dn = {b: s.read(1, window=win).astype(np.float32) for b, s in srcs.items()}
                        valid = dn["B02"] > 0
                        vf = valid.mean()
                        if vf < min_valid:
                            continue
                        refl = {b: np.where(valid, np.maximum((v - off) / 10000.0, 1e-4), 0).astype(np.float32)
                                for b, v in dn.items()}
                        b03, b04, b08, b11 = refl["B03"], refl["B04"], refl["B08"], refl["B11"]
                        with np.errstate(divide="ignore", invalid="ignore"):
                            idx = [np.where(valid, np.clip(f, -1, 1), 0) for f in
                                   ((b08 - b04) / (b08 + b04 + EPS), (b03 - b08) / (b03 + b08 + EPS),
                                    (b11 - b08) / (b11 + b08 + EPS))]
                        arr = np.stack([refl[b] for b in ["B02", "B03", "B04", "B08", "B11", "B12"]] + idx).astype(dtype)
                        np.save(p, arr)
                        b02 = vf
                    rows.append({"patch": name, "date": date, "tile": tile, "row": r, "col": c, "height": size,
                                 "width": size, "channels": 9, "path": f"{date}/{tile}/{name}",
                                 "valid_fraction": b02, "aoi_fraction": float(af)})
        finally:
            for s in reversed(opened):
                s.close()
    return rows


def write_convention(path, dtype):
    Path(path).write_text(json.dumps({"units": "surface_reflectance", "boa_offset_removed": True, "dtype": dtype,
                                      "channels": ["B02", "B03", "B04", "B08", "B11", "B12", "NDVI", "NDWI", "NDBI"],
                                      "version": "global-v2"}, indent=2))


def read_convention(path):
    """None for legacy (Pune v1) patches, else dict."""
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None
