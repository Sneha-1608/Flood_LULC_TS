import concurrent.futures as cf
"""
src/floodgrowth/data.py   (LULC5)
=================================
Every external layer, resampled onto the 30 m analysis grid. All sources are open:

  built_history()     Impact Observatory / Esri 10 m annual LULC 2017-latest (public AWS bucket, one file per
                      UTM zone-band and year; class 7 = Built area) -> built fraction per 30 m pixel
  dem()               Copernicus DEM GLO-30 ('cop-dem-glo-30')
  jrc_occurrence()    JRC Global Surface Water occurrence 1984-2020 ('jrc-gsw', %)
  unet_class_map()    OUR U-Net v2 LULC (2025) tiles -> 30 m majority class
  annual_max_rain()   IMD 0.25 deg gridded rainfall (India) or ERA5 via Open-Meteo (anywhere) -> annual 1-day maxima
  catchments()        HydroBASINS level-12, continental file chosen per region (fallback: grid cells)
  major_roads()       OpenStreetMap motorway/trunk/primary/secondary (optional driver)
"""
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np

from src.floodgrowth.geo import (Grid, warp_into, block_reduce_mean, stac_items, grid_bbox_wgs84)

IO_BUILT, IO_WATER, IO_CLOUD = 7, 1, 10


IO_AWS = "https://io-10m-annual-lulc.s3.us-west-2.amazonaws.com/{zb}_{y}.tif"   # Impact Observatory, CC-BY 4.0
_BANDS = "CDEFGHJKLMNPQRSTUVWX"


def utm_zone_bands(bbox_wgs84, step=0.5):
    """MGRS grid-zone designators (e.g. '43Q') touched by a lon/lat bbox - names of the IO annual files."""
    w, s, e, n = bbox_wgs84
    out = set()
    for lo in np.arange(w, e + step, step):
        for la in np.arange(s, n + step, step):
            lo_, la_ = min(lo, e), min(la, n)
            zone = int((lo_ + 180) // 6) + 1
            band = _BANDS[min(int((la_ + 80) // 8), len(_BANDS) - 1)]
            out.add(f"{zone:02d}{band}")
    return sorted(out)


def io_year_available(zone_bands, year):
    import requests
    try:
        return all(requests.head(IO_AWS.format(zb=zb, y=year), timeout=30).status_code == 200 for zb in zone_bands)
    except Exception:
        return False


def io_latest_year(bbox_wgs84, first=2017, last=2026):
    """Latest year for which the IO annual map exists for all zone-bands of the AOI (2024 at the time of writing)."""
    zbs = utm_zone_bands(bbox_wgs84)
    yrs = [y for y in range(first, last + 1) if io_year_available(zbs, y)]
    return (max(yrs) if yrs else 2023), yrs, zbs


def built_history(grid, years=range(2017, 2025), out_dir=None, factor=3, threshold=0.5, source="aws"):
    """
    Returns {year: built fraction (float32, 0..1, NaN = no valid obs)} on the 30 m grid and a
    'persistent' cumulative binary series (once built stays built, clouds carry the last state).
    source="aws": Impact Observatory 10 m annual LULC from its public AWS bucket for EVERY year
                  (one consistent product, 2017-2024 and newer years as they are published);
    source="pc" : Planetary Computer io-lulc-annual-v02 (2017-2023 only).
    factor=3 reads the 10 m product exactly (3x3 sub-pixels per 30 m cell).
    """
    fine = grid.scaled(factor)
    bbox = grid_bbox_wgs84(grid)
    zbs = utm_zone_bands(bbox)
    frac, binary = {}, {}
    prev = None
    for y in years:
        f = Path(out_dir) / f"io{source}_built_frac_{y}.npy" if out_dir else None
        if f is not None and f.exists():
            frac[y] = np.load(f)
        else:
            t0 = time.time()
            if source == "aws":
                hrefs = ["/vsicurl/" + IO_AWS.format(zb=zb, y=y) for zb in zbs]
            else:
                hrefs = [it.assets["data"].href for it in stac_items("io-lulc-annual-v02", bbox, datetime=f"{y}-01-01/{y}-12-31")]
            if not hrefs:
                raise RuntimeError(f"No IO annual LULC for {y}")
            cls = np.zeros((fine.height, fine.width), np.uint8)
            for h in hrefs:
                warp_into(h, cls, fine, "nearest", src_nodata=0, dst_nodata=0)
            if not (cls > 0).any():
                raise RuntimeError(f"IO annual LULC {y}: nothing read from {hrefs}")
            valid = (cls > 0) & (cls != IO_CLOUD)
            b = block_reduce_mean((cls == IO_BUILT).astype(np.float32), factor)
            v = block_reduce_mean(valid.astype(np.float32), factor)
            fr = np.where(v > 0, b / np.maximum(v, 1e-6), np.nan).astype(np.float32)
            frac[y] = fr
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                np.save(f, fr)
            del cls
            print(f"  IO LULC {y} ({source}, {','.join(zbs)}): {time.time() - t0:.0f}s", flush=True)
        cur = frac[y] >= threshold
        cur = np.where(np.isnan(frac[y]), prev if prev is not None else False, cur)
        binary[y] = cur if prev is None else (cur | prev)
        prev = binary[y]
    return frac, binary


IO_TO_7 = {1: 0, 2: 1, 4: 0, 5: 4, 7: 5, 8: 6, 9: 6, 11: 3}     # IO 9-class -> our 7 classes (rangeland -> grassland)


def io_class_map(grid, year, source="aws"):
    """IO annual LULC as OUR 7 classes on the 30 m grid (mode resampling); 255 = cloud/no data."""
    bbox = grid_bbox_wgs84(grid)
    cls = np.zeros((grid.height, grid.width), np.uint8)
    hrefs = ["/vsicurl/" + IO_AWS.format(zb=zb, y=year) for zb in utm_zone_bands(bbox)] if source == "aws" else \
        [it.assets["data"].href for it in stac_items("io-lulc-annual-v02", bbox, datetime=f"{year}-01-01/{year}-12-31")]
    for h in hrefs:
        warp_into(h, cls, grid, "mode", src_nodata=0, dst_nodata=0)
    out = np.full(cls.shape, 255, np.uint8)
    for k, v in IO_TO_7.items():
        out[cls == k] = v
    return out


def io_water_mask(grid, year=2023, factor=1):
    bbox = grid_bbox_wgs84(grid)
    cls = np.zeros((grid.height, grid.width), np.uint8)
    for it in stac_items("io-lulc-annual-v02", bbox, datetime=f"{year}-01-01/{year}-12-31"):
        warp_into(it.assets["data"].href, cls, grid, "mode", src_nodata=0, dst_nodata=0)
    return cls == IO_WATER


def dem(grid):
    arr = np.full((grid.height, grid.width), -9999.0, np.float32)
    for it in stac_items("cop-dem-glo-30", grid_bbox_wgs84(grid, 0.05)):
        warp_into(it.assets["data"].href, arr, grid, "bilinear", dst_nodata=-9999.0)
    if (arr == -9999.0).any():
        from scipy import ndimage
        bad = arr == -9999.0
        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        arr = arr[tuple(idx)]
    return arr


def jrc_occurrence(grid):
    arr = np.full((grid.height, grid.width), 255, np.uint8)
    for it in stac_items("jrc-gsw", grid_bbox_wgs84(grid)):
        warp_into(it.assets["occurrence"].href, arr, grid, "average", dst_nodata=255)
    return arr                     # 0-100 % of observations with water, 255 = no data


def unet_class_map(tif_paths, grid, factor=3, num_classes=7, nodata=255):
    """Mosaic of OUR U-Net class GeoTIFFs (10 m) -> 30 m majority class (uint8, 255 = no data)."""
    fine = grid.scaled(factor)
    cls = np.full((fine.height, fine.width), nodata, np.uint8)
    for p in tif_paths:
        warp_into(str(p), cls, fine, "nearest", src_nodata=nodata, dst_nodata=nodata)
    H, W = grid.height, grid.width
    best = np.zeros((H, W), np.uint8)
    best_n = np.zeros((H, W), np.uint8)
    for k in range(num_classes):
        n = (cls[:H * factor, :W * factor] == k).reshape(H, factor, W, factor).sum(axis=(1, 3)).astype(np.uint8)
        upd = n > best_n
        best[upd], best_n[upd] = k, n[upd]
    best[best_n == 0] = nodata
    builtfrac = (cls[:H * factor, :W * factor] == 5).reshape(H, factor, W, factor).mean(axis=(1, 3)).astype(np.float32)
    return best, builtfrac


# ----------------------------------------------------------------------------------------
# Rainfall
# ----------------------------------------------------------------------------------------
def imd_annual_max(bbox_wgs84, start_year=1981, end_year=2023, file_dir="/content/imd_rain"):
    """
    IMD 0.25 deg daily gridded rainfall (Pai et al. 2014) via imdlib -> DataFrame
    (lat, lon, year, max_1day_mm). Requires internet access to imdpune.gov.in.
    """
    import imdlib as imd
    import pandas as pd
    Path(file_dir).mkdir(parents=True, exist_ok=True)
    imd.get_data("rain", start_year, end_year, fn_format="yearwise", file_dir=file_dir)
    ds = imd.open_data("rain", start_year, end_year, "yearwise", file_dir).get_xarray()
    w, s, e, n = bbox_wgs84
    sub = ds.sel(lat=slice(s - 0.25, n + 0.25), lon=slice(w - 0.25, e + 0.25))["rain"]
    sub = sub.where(sub >= 0)
    amax = sub.groupby("time.year").max("time").to_dataframe().reset_index().dropna()
    return amax.rename(columns={"rain": "max_1day_mm"})


def openmeteo_annual_max(bbox_wgs84, start_year=1981, end_year=2023, max_points=25, spacing=0.25, cache_dir=None):
    """
    GLOBAL fallback: ERA5 daily precipitation through the Open-Meteo historical archive API
    (https://archive-api.open-meteo.com, free for non-commercial research). Points on a 0.25 deg grid
    over the AOI (coarsened to <= max_points). NOTE: reanalysis smooths extremes - design storms from
    ERA5 are conservative; prefer national gridded data (e.g. IMD) or station records when available.
    """
    import pandas as pd
    import requests
    w, s, e, n = bbox_wgs84
    k = 1
    while len(np.arange(s, n + 1e-9, spacing * k)) * len(np.arange(w, e + 1e-9, spacing * k)) > max_points:
        k += 1
    lats, lons = np.arange(s, n + 1e-9, spacing * k), np.arange(w, e + 1e-9, spacing * k)
    rows = []
    for la in lats:
        for lo in lons:
            f = Path(cache_dir) / f"openmeteo_{la:.3f}_{lo:.3f}.json" if cache_dir else None
            if f is not None and f.exists():
                js = json.loads(f.read_text())
            else:
                r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=120, params={
                    "latitude": round(float(la), 4), "longitude": round(float(lo), 4),
                    "start_date": f"{start_year}-01-01", "end_date": f"{end_year}-12-31",
                    "daily": "precipitation_sum", "timezone": "UTC"})
                r.raise_for_status()
                js = r.json()
                if f is not None:
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps(js))
                time.sleep(1.0)
            d = pd.DataFrame({"time": pd.to_datetime(js["daily"]["time"]), "p": js["daily"]["precipitation_sum"]})
            for y, v in d.groupby(d["time"].dt.year)["p"].max().items():
                rows.append({"lat": float(la), "lon": float(lo), "year": int(y), "max_1day_mm": float(v)})
    return pd.DataFrame(rows)


def annual_max_rain(source, bbox_wgs84, years, cache_dir):
    """source: 'imd' (India, 0.25 deg gauge-based), 'open-meteo' (global ERA5) or 'auto'."""
    w, s, e, n = bbox_wgs84
    if source == "auto":
        source = "imd" if (68 <= (w + e) / 2 <= 98 and 6 <= (s + n) / 2 <= 38) else "open-meteo"
    if source == "imd":
        return imd_annual_max(bbox_wgs84, *years, file_dir=str(Path(cache_dir) / "imd_rain")), "IMD 0.25 deg gridded rainfall"
    return openmeteo_annual_max(bbox_wgs84, *years, cache_dir=Path(cache_dir) / "openmeteo"), "ERA5 via Open-Meteo"


# ----------------------------------------------------------------------------------------
# Catchments + roads
# ----------------------------------------------------------------------------------------
HYDROBASINS_URL = "https://data.hydrosheds.org/file/HydroBASINS/standard/hybas_{reg}_lev{lev:02d}_v1c.zip"


def catchments(boundary_geom_utm, crs, cache_dir, level=12, fallback_cell_m=5000, region_code="as"):
    """HydroBASINS polygons intersecting the district (clipped). Fallback: square cells."""
    import geopandas as gpd
    from shapely.geometry import box
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"catchments_hybas_{region_code}_l{level}.gpkg"
    if out.exists():
        return gpd.read_file(out)
    try:
        import requests
        zpath = cache_dir / f"hybas_{region_code}_lev{level:02d}_v1c.zip"
        if not zpath.exists():
            r = requests.get(HYDROBASINS_URL.format(reg=region_code, lev=level), timeout=900)
            r.raise_for_status()
            zpath.write_bytes(r.content)
        shp = f"zip://{zpath}!hybas_{region_code}_lev{level:02d}_v1c.shp"
        bnd = gpd.GeoSeries([boundary_geom_utm], crs=crs).to_crs(4326)
        g = gpd.read_file(shp, bbox=tuple(bnd.total_bounds)).to_crs(crs)
        g = g[g.intersects(boundary_geom_utm)].copy()
        g["geometry"] = g.geometry.intersection(boundary_geom_utm)
        g = g[g.geometry.area > 1e6].reset_index(drop=True)
        g["catch_id"] = g["HYBAS_ID"].astype(str)
        g["source"] = f"HydroBASINS level {level}"
    except Exception as e:
        print(f"HydroBASINS unavailable ({e}); using {fallback_cell_m / 1000:.0f} km grid cells instead.")
        l, b, r, t = boundary_geom_utm.bounds
        cells = [box(x, y, x + fallback_cell_m, y + fallback_cell_m)
                 for x in np.arange(l, r, fallback_cell_m) for y in np.arange(b, t, fallback_cell_m)]
        g = gpd.GeoDataFrame(geometry=cells, crs=crs)
        g["geometry"] = g.geometry.intersection(boundary_geom_utm)
        g = g[g.geometry.area > 1e6].reset_index(drop=True)
        g["catch_id"] = [f"cell_{i:04d}" for i in range(len(g))]
        g["source"] = f"{fallback_cell_m} m grid"
    g["area_km2"] = g.geometry.area / 1e6
    g.to_file(out, driver="GPKG")
    return g


def rasterize_ids(gdf, grid, id_col="catch_id"):
    from rasterio.features import rasterize
    codes = {cid: i for i, cid in enumerate(gdf[id_col])}
    arr = rasterize(((geom, codes[c]) for geom, c in zip(gdf.geometry, gdf[id_col])),
                    out_shape=(grid.height, grid.width), transform=grid.affine, fill=-1, dtype="int32")
    return arr, codes


def major_roads(boundary_geom_utm, crs, grid, cache_dir, timeout_min=10):
    """Binary raster of major OSM roads, or None if OpenStreetMap does not answer within timeout_min."""
    import concurrent.futures as cf
    import geopandas as gpd
    from rasterio.features import rasterize
    f = Path(cache_dir) / "osm_major_roads.gpkg"

    def fetch():
        import osmnx as ox
        ox.settings.requests_timeout = 180
        ox.settings.max_query_area_size = 2_500_000_000
        hull = gpd.GeoSeries([boundary_geom_utm], crs=crs).convex_hull.buffer(2000).simplify(500)
        poly = hull.to_crs(4326).iloc[0]
        r = ox.features_from_polygon(poly, tags={"highway": ["motorway", "trunk", "primary", "secondary"]})
        r = r[r.geometry.type.isin(["LineString", "MultiLineString"])][["geometry"]].to_crs(crs)
        r.to_file(f, driver="GPKG")
        return r

    try:
        if f.exists():
            roads = gpd.read_file(f)
        else:
            print(f"Downloading OSM major roads (max {timeout_min} min)...", flush=True)
            ex = cf.ThreadPoolExecutor(1)
            fut = ex.submit(fetch)
            try:
                roads = fut.result(timeout=timeout_min * 60)
            except cf.TimeoutError:
                ex.shutdown(wait=False, cancel_futures=True)
                print("OSM roads skipped: no answer within", timeout_min, "min (model runs without roads).")
                return None
            ex.shutdown(wait=False)
        print(f"OSM roads: {len(roads):,} segments")
        return rasterize(((g, 1) for g in roads.geometry), out_shape=(grid.height, grid.width),
                         transform=grid.affine, fill=0, dtype="uint8", all_touched=True).astype(bool)
    except Exception as e:
        print("OSM roads skipped:", str(e)[:300])
        return None
