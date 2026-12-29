"""
src/common/region.py   (global toolkit)
=======================================
ONE config file per study region: configs/regions/<slug>.yaml. Everything else (tiles, dates, CRS,
labels, split, flood event, rainfall source) is derived from it, so the same notebooks run for any
place on Earth that Sentinel-2 and ESA WorldCover cover.

Minimal config (all other keys have defaults, see DEFAULTS):

    region: chennai
    display_name: Chennai metropolitan area, India
    aoi: {type: place, value: "Chennai District, Tamil Nadu, India"}     # or type: bbox / geojson
    flood:
      events: [{date: "2023-12-04", name: "Cyclone Michaung floods"}]

`layout: legacy` keeps Pune's original folder layout (data/ directly under the project root);
any other region lives under  <project>/regions/<slug>/ .
"""
import copy
import json
from pathlib import Path

import yaml

DEFAULTS = {
    "region": None, "display_name": None, "layout": "standard",
    "aoi": {"type": "bbox", "value": None, "buffer_m": 0},
    "imagery": {"collection": "sentinel-2-l2a", "year": 2025, "n_dates": 6, "months": None, "max_cloud": 5.0,
                "min_tile_aoi_frac": 0.03, "bands": ["B02", "B03", "B04", "B08", "B11", "B12"],
                "patch_dtype": "float16"},
    "labels": {"source": "esa-worldcover", "version": "v200",
               # WorldCover code -> our 7 classes (0 Water,1 Trees,2 Shrubland,3 Grassland,4 Cropland,5 Built-up,6 Bare/Sparse)
               "class_map": {10: 1, 20: 2, 30: 3, 40: 4, 50: 5, 60: 6, 70: 6, 80: 0, 90: 0, 95: 1, 100: 6}},
    "patches": {"size": 256, "min_valid_frac": 0.90, "min_aoi_frac": 0.10},
    "split": {"mode": "auto", "ratios": {"train": 0.6, "val": 0.15, "test": 0.25}, "block_km": 20.48,
              "buffer_m": 2560.0, "seed": 42, "min_tiles_for_tile_split": 4, "min_class_frac": 0.001},
    "flood": {"events": [], "post_days": 10, "pre_days": [60, 20], "rainfall_source": "auto",
              "fixed_storms_mm": None, "hsg": "C", "hydrobasins_level": 12, "hydrobasins_region": "auto",
              "centre_lonlat": None, "zoom_lonlat": None, "proj_end": 2035, "hand_limit_m": 5.0,
              "river_buffer_m": 100.0, "built_history_years": [2017, "latest"]},
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "class_map" else v
    return out


def region_config_path(project_root, slug):
    return Path(project_root) / "configs" / "regions" / f"{slug}.yaml"


def save_region(project_root, cfg):
    p = region_config_path(project_root, cfg["region"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def load_region(project_root, slug):
    p = region_config_path(project_root, slug)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found - create it in LULC1 cell R0.")
    cfg = _merge(DEFAULTS, yaml.safe_load(p.read_text()))
    cfg["labels"]["class_map"] = {int(k): int(v) for k, v in cfg["labels"]["class_map"].items()}
    return cfg


def region_root(project_root, cfg):
    root = Path(project_root)
    return root if cfg.get("layout") == "legacy" else root / "regions" / cfg["region"]


def region_paths(project_root, cfg):
    R = region_root(project_root, cfg)
    return {"root": R, "raw_s2": R / "data/raw/sentinel2", "masks": R / "data/masks", "patches": R / "data/patches",
            "splits": R / "data/splits", "boundaries": R / "data/boundaries", "models": R / "models",
            "reports": R / "reports", "predictions": R / "predictions", "flood_growth": R / "flood_growth",
            "aoi": R / "data/boundaries/aoi.geojson", "manifest": R / "region_manifest.json",
            "metadata": R / "data/patches/patch_metadata.csv",
            "split_csv": R / "data/splits/patch_metadata_with_split.csv",
            "convention": R / "data/patches/patch_convention.json",
            "scenes_csv": R / "data/splits/selected_sentinel2_scenes.csv"}


# ----------------------------------------------------------------------------------------
def resolve_aoi(cfg, project_root):
    """AOI as a GeoDataFrame in EPSG:4326 (single dissolved polygon)."""
    import geopandas as gpd
    from shapely.geometry import box
    a = cfg["aoi"]
    t, v = a["type"], a["value"]
    if t == "geojson":
        p = Path(v)
        if not p.is_absolute():
            p = region_root(project_root, cfg) / v if (region_root(project_root, cfg) / v).exists() else Path(project_root) / v
        g = gpd.read_file(p).to_crs(4326)
    elif t == "bbox":
        g = gpd.GeoDataFrame(geometry=[box(*map(float, v))], crs=4326)
    elif t == "place":
        import osmnx as ox
        g = ox.geocode_to_gdf(v).to_crs(4326)
    else:
        raise ValueError(f"aoi.type must be geojson, bbox or place, not {t}")
    geom = g.geometry.union_all() if hasattr(g.geometry, "union_all") else g.geometry.unary_union
    if a.get("buffer_m"):
        utm = utm_epsg(geom.centroid.x, geom.centroid.y)
        geom = gpd.GeoSeries([geom], crs=4326).to_crs(utm).buffer(a["buffer_m"]).to_crs(4326).iloc[0]
    return gpd.GeoDataFrame({"region": [cfg["region"]]}, geometry=[geom], crs=4326)


def utm_epsg(lon, lat):
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def hydrobasins_region(lon, lat):
    """HydroBASINS continental file code for a point (heuristic boxes; fallback handled by caller)."""
    if -75 <= lon <= -10 and lat >= 59:
        return "gr"
    if lon <= -50 and lat >= 60:
        return "ar"
    if lon <= -30:
        return "sa" if (lat < 12 and lon > -82) or lat < 0 else "na"
    if lon >= 55 and lat >= 55:
        return "si"
    if lon >= 110 and lat <= -10 or (lon >= 140 and lat < 0):
        return "au"
    if -25 <= lon <= 35 and lat >= 35:
        return "eu"
    if 35 < lon <= 62 and 12 <= lat <= 45:
        return "eu"                                  # Middle East is in the Europe file
    if -20 <= lon <= 55 and -36 <= lat < 38:
        return "af"
    if lon < 70 and lat >= 35:
        return "eu"
    return "as"


def offset_dn_for(processing_baseline=None, date=None):
    """L2A BOA_ADD_OFFSET: -1000 DN for processing baseline >= 04.00 (ESA, from 25 Jan 2022)."""
    if processing_baseline:
        try:
            return 1000 if float(str(processing_baseline)) >= 4.0 else 0
        except ValueError:
            pass
    if date:
        return 1000 if str(date)[:10] >= "2022-01-25" else 0
    return 1000


def write_manifest(project_root, cfg, **info):
    p = region_paths(project_root, cfg)["manifest"]
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update({"region": cfg["region"], "display_name": cfg.get("display_name"), **info})
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(old, indent=2, default=str))
    return old


def read_manifest(project_root, cfg):
    p = region_paths(project_root, cfg)["manifest"]
    return json.loads(p.read_text()) if p.exists() else {}
