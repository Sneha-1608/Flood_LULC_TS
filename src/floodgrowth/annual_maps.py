"""
src/floodgrowth/annual_maps.py   (Urban growth & flood risk - latest years)
=========================================================================
Brings the built-up record up to the CURRENT year with OUR OWN model.

Published annual products stop 1-2 years behind (Impact Observatory: 2024 at the time of writing).
For every year after that (2025, 2026, ...) and for one OVERLAP year we:
  1. pick the clearest dry-season Sentinel-2 L2A scenes per MGRS tile (Planetary Computer),
  2. download them to the local SSD only temporarily (or reuse the scenes already on Drive),
  3. map them with the U-Net v2 checkpoint (multi-date probability fusion, offset handled via scene.json),
  4. aggregate to the 30 m analysis grid as built-up fraction,
  5. CROSS-CALIBRATE to the published series on the overlap year: the threshold on the U-Net built-up
     fraction is chosen so that the built-up AREA equals the published product inside the AOI
     (no artificial jump where the two series meet); agreement (F1/IoU) at that threshold is reported,
  6. splice: B_y = B_{y-1} OR (U-Net built_y confirmed by the next year, or above a stricter threshold
     for the final year), so one-off misclassifications do not accumulate as fake construction.
"""
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

DRY_MONTHS = (1, 2, 3, 4, 11, 12)          # outside the Indian summer monsoon: fewer clouds, stable surfaces


def select_year_scenes(aoi_gdf, tiles, year, n_per_tile=2, max_cloud=5.0, months=DRY_MONTHS, until=None):
    """Lowest-cloud scenes per tile for one year (distinct months if possible). Returns (DataFrame, {id: item})."""
    from src.dataprep.scenes import search_items
    items = search_items(aoi_gdf, year, max_cloud, list(months))
    if until:
        items = [it for it in items if it.datetime.date().isoformat() <= until]
    rows = []
    for it in items:
        t = it.properties.get("s2:mgrs_tile")
        if t in tiles:
            rows.append({"id": it.id, "date": it.datetime.date().isoformat(), "month": it.datetime.month, "tile": t,
                         "cloud_cover": it.properties.get("eo:cloud_cover"),
                         "processing_baseline": it.properties.get("s2:processing_baseline")})
    df = pd.DataFrame(rows)
    if df.empty:
        return df, {}
    df = df.sort_values("cloud_cover").drop_duplicates(["tile", "date"])
    pick = []
    for t, g in df.groupby("tile"):
        chosen, months_used = [], set()
        for r in g.itertuples():                        # first pass: distinct months
            if r.month not in months_used:
                chosen.append(r.Index); months_used.add(r.month)
            if len(chosen) == n_per_tile:
                break
        for r in g.itertuples():                        # fill up if needed
            if len(chosen) >= n_per_tile:
                break
            if r.Index not in chosen:
                chosen.append(r.Index)
        pick += chosen
    sel = df.loc[pick].sort_values(["tile", "date"]).reset_index(drop=True)
    by_id = {it.id: it for it in items}
    return sel, by_id


def map_tile_year(tile, year, scene_rows, items_by_id, ckpt, ref_mask, out_dir, tmp_root="/content/_s2_tmp",
                  local_raw_dir=None, batch_size=16, min_dates=1):
    """U-Net fused class map of one tile for one year -> out_dir/lulc_annual{year}_fused_{tile}.tif (resumable).
    * downloads are kept until the map is written, so a retry never downloads the same scene twice
    * a scene that cannot be downloaded is skipped; the map is made from the remaining date(s) (>= min_dates)"""
    from src.dataprep.download import download_item
    from src.inference.predict_lulc import predict_tile_multidate
    out_dir = Path(out_dir)
    out = out_dir / f"lulc_annual{year}_fused_{tile}.tif"
    if out.exists():
        return out
    inputs, tmp_dirs, skipped = {}, [], []
    for r in scene_rows.itertuples():
        local = Path(local_raw_dir) / r.date / tile if local_raw_dir else None
        if local is not None and (local / "B02.tif").exists() and (local / "scene.json").exists():
            inputs[r.date] = local                       # already on Drive (e.g. the 2025 training scenes)
            continue
        d = Path(tmp_root) / f"{year}_{tile}_{r.date}"
        if (d / "scene.json").exists():                  # finished in an earlier attempt
            inputs[r.date] = d; tmp_dirs.append(d); continue
        if r.id not in items_by_id:
            skipped.append(r.date); print(f"    {r.date}: STAC item not available - skipped"); continue
        t0 = time.time()
        try:
            download_item(items_by_id[r.id], d)
        except RuntimeError as e:
            skipped.append(r.date); print(f"    {r.date} {tile}: {e} - date skipped"); continue
        print(f"    downloaded {r.date} {tile} in {time.time() - t0:.0f}s", flush=True)
        inputs[r.date] = d
        tmp_dirs.append(d)
    if len(inputs) < min_dates:
        raise RuntimeError(f"{tile} {year}: no usable scene (skipped {skipped})")
    predict_tile_multidate(inputs, ckpt, ref_mask, out_dir, tile, tag=f"annual{year}", batch_size=batch_size,
                           write_per_date_tifs=False)
    for d in tmp_dirs:                                   # delete downloads only after the map exists
        shutil.rmtree(d, ignore_errors=True)
    if skipped:
        print(f"    note: {tile} {year} mapped from {sorted(inputs)} (skipped {skipped})")
    return out


def calibrate_threshold(unet_frac, ref_binary, mask, grid_t=np.round(np.arange(0.05, 0.96, 0.01), 2)):
    """Area-matching threshold on the U-Net built-up fraction (+ agreement at that threshold and at max F1)."""
    m = mask & np.isfinite(unet_frac)
    u, r = unet_frac[m], ref_binary[m]
    target = r.sum()
    best_area, best_f1 = None, None
    rows = []
    for t in grid_t:
        p = u >= t
        tp = int((p & r).sum()); fp = int((p & ~r).sum()); fn = int((~p & r).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        iou = tp / max(tp + fp + fn, 1)
        rows.append({"t": float(t), "area_ratio": float(p.sum() / max(target, 1)), "f1": f1, "iou": iou})
    tab = pd.DataFrame(rows)
    i_area = int((tab["area_ratio"] - 1).abs().idxmin())
    i_f1 = int(tab["f1"].idxmax())
    return {"t_area_match": float(tab.at[i_area, "t"]), "f1_at_area_match": float(tab.at[i_area, "f1"]),
            "iou_at_area_match": float(tab.at[i_area, "iou"]), "t_max_f1": float(tab.at[i_f1, "t"]),
            "max_f1": float(tab.at[i_f1, "f1"]), "ref_built_px": int(target)}, tab


def splice_series(io_binary, unet_frac, overlap_year, t, mask, strict_margin=0.2):
    """
    io_binary : {year: persistent built (bool)} from the published product, up to overlap_year
    unet_frac : {year: U-Net built fraction} for overlap_year+1 .. last
    Returns {year: persistent built} for all years, and per-year added area (pixels).
    """
    years = sorted(unet_frac)
    out = {y: io_binary[y] for y in sorted(io_binary) if y <= overlap_year}
    prev = out[overlap_year]
    added = {}
    for k, y in enumerate([y for y in years if y > overlap_year]):
        cur = np.nan_to_num(unet_frac[y]) >= t
        nxt_years = [z for z in years if z > y]
        if nxt_years:                                   # confirmed by the following year's map
            cur &= np.nan_to_num(unet_frac[nxt_years[0]]) >= t
        else:                                           # last year: stricter threshold instead
            cur &= np.nan_to_num(unet_frac[y]) >= min(t + strict_margin, 0.95)
        new = cur & ~prev & mask
        out[y] = prev | new
        added[y] = int(new.sum())
        prev = out[y]
    return out, added
