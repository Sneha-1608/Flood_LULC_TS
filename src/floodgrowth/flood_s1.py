"""
src/floodgrowth/flood_s1.py   (LULC5)
====================================
Observed flood extent of a real flood event (any region; Pune case study: July 2024) from Sentinel-1 (open GRD product on Planetary
Computer, 'sentinel-1-grd'), used to VALIDATE the flood-prone terrain and the priority catchments.

Event: on 25 July 2024 > 200 mm rain fell in 24 h and Khadakwasla dam released ~35,000-40,000 cusecs
into the Mutha river (Ekta Nagar / Sinhagad Road, Deccan, Baner, Bavdhan flooded).

Method (change detection, robust to the missing radiometric calibration of GRD DN):
  * post = first acquisition after the event (search window configurable), pre = acquisition of the
    SAME relative orbit before the monsoon (dry reference)
  * scenes are mosaicked per date and multi-looked to 30 m (average) to suppress speckle
  * flooded = (10*log10(post^2/pre^2) < ratio_db) AND (post below Otsu threshold of the post image)
              AND not permanent water (JRC occurrence < 50 %) AND HAND < hand_max AND slope < slope_max
Limitations to state: SAR misses water inside dense built-up areas (double bounce/shadow) and the
satellite may pass after the peak; the map is therefore a CONSERVATIVE lower bound of the flood.
"""
import datetime as dt

import numpy as np

from src.floodgrowth.geo import grid_bbox_wgs84, stac_items, GDAL_ENV


def find_s1_pair(grid, event_date, post_days=12, pre_window=None, pol="vv", pre_days=(60, 20), min_cover=0.5):
    """Post = EARLIEST acquisition date after the event whose scenes cover >= min_cover of the study area
    (else the best-covered date); pre = LATEST date of the same relative orbit in the dry pre_window with
    >= min_cover coverage (else the best-covered). Prevents picking a scene that only touches a corner."""
    from shapely.geometry import box
    bbox = grid_bbox_wgs84(grid)
    aoi = box(*bbox)
    e = dt.date.fromisoformat(event_date)
    if pre_window is None:
        pre_window = (str(e - dt.timedelta(days=pre_days[0])), str(e - dt.timedelta(days=pre_days[1])))
    post = stac_items("sentinel-1-grd", bbox, datetime=f"{e}/{e + dt.timedelta(days=post_days)}",
                      query={"sar:instrument_mode": {"eq": "IW"}})
    post = [it for it in post if pol in it.assets]
    if not post:
        raise RuntimeError("No Sentinel-1 GRD acquisition in the post-event window - widen post_days.")
    by_date = {}
    for it in post:
        by_date.setdefault((it.datetime.date(), it.properties.get("sat:relative_orbit")), []).append(it)
    cov = {k: _coverage(v, aoi) for k, v in by_date.items()}
    good = sorted(k for k, c in cov.items() if c >= min_cover)
    key = good[0] if good else max(cov, key=cov.get)
    first, orbit = key
    post = by_date[key]
    pre = stac_items("sentinel-1-grd", bbox, datetime=f"{pre_window[0]}/{pre_window[1]}",
                     query={"sar:instrument_mode": {"eq": "IW"}, "sat:relative_orbit": {"eq": orbit}})
    pre = [it for it in pre if pol in it.assets]
    if not pre:
        raise RuntimeError(f"No pre-event scene of relative orbit {orbit} in {pre_window}.")
    pre_by = {}
    for it in pre:
        pre_by.setdefault(it.datetime.date(), []).append(it)
    pcov = {d: _coverage(v, aoi) for d, v in pre_by.items()}
    pgood = sorted(d for d, c in pcov.items() if c >= min_cover)
    last = pgood[-1] if pgood else max(pcov, key=pcov.get)
    return {"post": post, "pre": pre_by[last], "post_date": str(first), "pre_date": str(last), "relative_orbit": orbit,
            "orbit_state": post[0].properties.get("sat:orbit_state"), "post_cover": cov[key], "pre_cover": pcov[last]}


def grd_to_grid(items, grid, pol="vv"):
    """Mosaic GRD DN of one date onto the grid (GCP warp, 30 m average) -> float32 power (DN^2), NaN = none."""
    import rasterio
    from rasterio.warp import reproject, Resampling
    out = np.full((grid.height, grid.width), np.nan, np.float32)
    for it in items:
        tmp = np.full(out.shape, np.nan, np.float32)
        with rasterio.Env(**GDAL_ENV), rasterio.open(it.assets[pol].href) as src:
            gcps, gcrs = src.gcps
            reproject(source=rasterio.band(src, 1), destination=tmp, gcps=gcps, src_crs=gcrs, src_nodata=0,
                      dst_transform=grid.affine, dst_crs=grid.crs, dst_nodata=np.nan,
                      resampling=Resampling.average)
        ok = np.isfinite(tmp) & np.isnan(out)
        out[ok] = tmp[ok]
    return np.where(out > 0, out.astype(np.float64) ** 2, np.nan).astype(np.float32)


def otsu(values, bins=256):
    v = values[np.isfinite(values)]
    if v.size < 1000:
        raise RuntimeError(f"Sentinel-1 image has only {v.size} valid pixels over the study area.")
    hist, edges = np.histogram(v, bins=bins)
    w = np.cumsum(hist).astype(np.float64)
    mu = np.cumsum(hist * (edges[:-1] + edges[1:]) / 2)
    wt, mt = w[-1], mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mt * w - mu * wt) ** 2 / (w * (wt - w))
    return float(edges[1:][np.nanargmax(between)])


def flood_map(pre_pow, post_pow, jrc_occ, hand, slope, ratio_db=-3.0, hand_max=None, slope_max=5.0, perm_occ=50):
    """hand_max=None (default): HAND is NOT used to map the flood, so the flood map can validate HAND
    independently (using HAND here would make the hazard validation circular)."""
    post_db = 10 * np.log10(post_pow)
    ratio = post_db - 10 * np.log10(pre_pow)
    thr = otsu(post_db[np.isfinite(post_db)][::7])
    perm = (jrc_occ != 255) & (jrc_occ >= perm_occ)
    flooded = (ratio < ratio_db) & (post_db < thr) & ~perm & (slope < slope_max)
    if hand_max is not None:
        flooded &= hand < hand_max
    flooded &= np.isfinite(ratio)
    from scipy import ndimage
    flooded = ndimage.binary_opening(flooded, iterations=1)          # remove isolated speckle pixels
    return flooded, {"otsu_post_db": thr, "ratio_db": ratio_db, "hand_max": hand_max, "slope_max": slope_max,
                     "observed_frac": float(np.isfinite(ratio).mean())}


def validation_stats(flooded, hazard, observed, region, priority_raster=None, pixel_km2=9e-4):
    """How well does flood-prone terrain (and catchment priority) capture the observed flood?"""
    r = region & observed
    f = flooded & r
    out = {"flooded_km2": float(f.sum() * pixel_km2)}
    for k, name in enumerate(["low", "moderate", "high", "very_high"]):
        z = (hazard == k) & r
        out[f"share_of_flood_in_{name}"] = float((f & z).sum() / max(f.sum(), 1))
        out[f"share_of_area_in_{name}"] = float(z.sum() / max(r.sum(), 1))
    prone_f = out["share_of_flood_in_high"] + out["share_of_flood_in_very_high"]
    prone_a = out["share_of_area_in_high"] + out["share_of_area_in_very_high"]
    out["hit_rate_floodprone"] = prone_f
    out["enrichment_floodprone"] = prone_f / max(prone_a, 1e-9)       # >1 = flood concentrates in predicted zones
    if priority_raster is not None:
        hi = (priority_raster >= 2) & r
        out["share_of_flood_in_high_priority_catchments"] = float((f & hi).sum() / max(f.sum(), 1))
        out["share_of_area_in_high_priority_catchments"] = float(hi.sum() / max(r.sum(), 1))
    return out


def check_reported_sites(csv_path, grid, hazard, flooded=None, buffer_px=3):
    """Reported flood locations (name, lat, lon, source) -> hazard class / S1 detection near each site."""
    import pandas as pd
    from rasterio.warp import transform
    df = pd.read_csv(csv_path).dropna(subset=["lat", "lon"])
    if df.empty:
        return df
    xs, ys = transform("EPSG:4326", grid.crs, df["lon"].tolist(), df["lat"].tolist())
    inv = ~grid.affine
    rows = []
    for (_, r), x, y in zip(df.iterrows(), xs, ys):
        c, rr = inv * (x, y)
        c, rr = int(c), int(rr)
        if not (0 <= rr < grid.height and 0 <= c < grid.width):
            continue
        win = (slice(max(rr - buffer_px, 0), rr + buffer_px + 1), slice(max(c - buffer_px, 0), c + buffer_px + 1))
        rows.append({**r.to_dict(), "hazard_class_max": int(hazard[win].max()),
                     "s1_flood_within_100m": bool(flooded[win].any()) if flooded is not None else None})
    return pd.DataFrame(rows)


def event_flood(grid, event, jrc_occ, hand, slope, cache_dir, post_days=12):
    """
    One documented event -> (flooded bool, observed bool, info). Cached as npz per event date.
    event: {"date": "YYYY-MM-DD", "name": str, "pre_window": [start, end] (dry reference, optional)}
    """
    from pathlib import Path
    import json
    f = Path(cache_dir) / f"s1_event_{event['date']}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        return z["flooded"], z["observed"], json.loads(str(z["info"]))
    pair = find_s1_pair(grid, event["date"], event.get("post_days", post_days), event.get("pre_window"))
    post = grd_to_grid(pair["post"], grid)
    pre = grd_to_grid(pair["pre"], grid)
    flooded, info = flood_map(pre, post, jrc_occ, hand, slope)
    observed = np.isfinite(pre) & np.isfinite(post)
    info.update({k: pair[k] for k in ["post_date", "pre_date", "relative_orbit", "orbit_state", "post_cover", "pre_cover"]})
    info.update({"event_date": event["date"], "event_name": event.get("name", ""), "n_post_scenes": len(pair["post"])})
    np.savez_compressed(f, flooded=flooded, observed=observed, info=json.dumps(info, default=str))
    return flooded, observed, info


def recurrence(flood_maps):
    """Number of events in which each pixel was detected as flooded."""
    return np.sum([m.astype(np.uint8) for m in flood_maps], axis=0).astype(np.uint8)


def _coverage(items, aoi_wgs84):
    from shapely.geometry import shape
    from shapely.ops import unary_union
    u = unary_union([shape(it.geometry) for it in items])
    return float(u.intersection(aoi_wgs84).area / max(aoi_wgs84.area, 1e-12))


