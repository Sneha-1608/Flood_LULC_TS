"""
src/geospatial/subbasin_aggregation.py   (Member 3 - Day 6)
===========================================================
LULC map(s)  ->  sub-basin parameter tables for HEC-HMS.   (CPU only, no GPU needed)

For every sub-basin polygon the LULC GeoTIFF (or a mosaic of several tiles) is clipped with
rasterio.mask and we compute: % of each LULC class, impervious %, runoff coefficient, mean CN and
mean Manning's n (class fractions x lookup table).

Outputs
-------
subbasin_tables/subbasin_params_current.csv
subbasin_tables/subbasin_params_urban_scenario.csv

Plan columns  : subbasin_id, area_km2, built_up_pct, vegetation_pct, water_pct, other_pct,
                impervious_pct, mean_runoff_coef, mean_CN, mean_Manning
Extra columns : subbasin_name, mean_CN_pervious (CN of pervious classes only - what HEC-HMS expects
                when impervious % is entered separately), hsg_assumed (soil group used for the CN),
                mean_runoff_proxy_pct, full_area_km2, coverage_pct, valid_pixels, pct_<class> x 7.

Definitions (kept consistent between the current and the scenario table)
  mean_runoff_coef      = class-fraction-weighted runoff coefficient from the lookup table (0-1).
  mean_runoff_proxy_pct = mean of the model's regression raster = predicted WorldCover-style BUILT-UP
                          FRACTION in % (name kept for compatibility; it is NOT an independent
                          imperviousness measurement - see audit C4).
                          In the scenario it is shifted by the change in impervious %, so it stays on
                          its own scale (it is never mixed with the lookup coefficient).
  area_km2              = classified area of the sub-basin inside the raster(s).
  full_area_km2         = full polygon area (equal-area projection); coverage_pct = area_km2 / full_area_km2.
                          Percentages describe only the covered part. Use full catchment areas in HEC-HMS.

Example
-------
  python src/geospatial/subbasin_aggregation.py \
      --lulc predictions/mosaic_lulc_mt_2025-01-23.vrt \
      --runoff predictions/mosaic_proxy_mt_2025-01-23.vrt \
      --subbasins data/boundaries/subbasins.gpkg \
      --params configs/lulc_to_hydro_params.yaml --hsg C \
      --out-dir subbasin_tables --delta-pp 15
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

NUM_CLASSES = 7
NODATA = 255
HSGS = ("A", "B", "C", "D")


# --------------------------------------------------------------------------------------
# lookup table
# --------------------------------------------------------------------------------------
def load_params(yaml_path, hsg=None):
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)
    cls = cfg["classes"]
    hsg = str(hsg or cfg.get("default_hsg", "B")).upper()
    if hsg not in HSGS:
        raise ValueError(f"hsg must be one of {HSGS}, got {hsg!r}")

    def cn_for(h):
        out = []
        for i in range(NUM_CLASSES):
            v = cls[i]["CN"]
            out.append(float(v[h]) if isinstance(v, dict) else float(v))
        return np.array(out)

    arr = lambda k: np.array([float(cls[i][k]) for i in range(NUM_CLASSES)])
    cn_by = {h: cn_for(h) for h in HSGS}
    P = {
        "names": [cls[i]["name"] for i in range(NUM_CLASSES)],
        "hsg": hsg, "CN": cn_by[hsg], "CN_by_hsg": cn_by,
        "manning_n": arr("manning_n"),
        "runoff_coef": arr("runoff_coef"),
        "impervious_fraction": arr("impervious_fraction"),
        "pervious": np.array([bool(cls[i]["pervious"]) for i in range(NUM_CLASSES)]),
        "groups": {g: list(v) for g, v in cfg["groups"].items()},
        "scenario": cfg.get("scenario", {}),
    }
    used = sorted(i for v in P["groups"].values() for i in v)
    assert used == list(range(NUM_CLASSES)), "every class must belong to exactly one group"
    return P


def pct_columns(P):
    return [f"pct_{n.replace('/', '_').replace(' ', '_')}" for n in P["names"]]


def parameters_from_fractions(f, P):
    """f: class fractions (7,) summing to ~1 -> dict of table values."""
    f = np.asarray(f, dtype=np.float64)
    perv = P["pervious"]
    fp = f[perv].sum()
    cn_perv = float((f[perv] * P["CN"][perv]).sum() / fp) if fp > 0 else float("nan")
    out = {f"{g}_pct": float(f[idx].sum() * 100.0) for g, idx in P["groups"].items()}
    out.update({
        "impervious_pct": float((f * P["impervious_fraction"]).sum() * 100.0),
        "mean_runoff_coef": float((f * P["runoff_coef"]).sum()),
        "mean_CN": float((f * P["CN"]).sum()),
        "mean_CN_pervious": cn_perv,
        "mean_Manning": float((f * P["manning_n"]).sum()),
    })
    return out


def cn_sensitivity(df, params_yaml):
    """Mean CN of every sub-basin for hydrologic soil groups A, B, C and D (same land cover)."""
    P = load_params(params_yaml)
    f = df[pct_columns(P)].to_numpy(dtype=np.float64) / 100.0
    out = pd.DataFrame({"subbasin_id": df["subbasin_id"].values})
    for h in HSGS:
        out[f"CN_{h}"] = f @ P["CN_by_hsg"][h]
    return out


# --------------------------------------------------------------------------------------
# multi-tile mosaic (virtual raster, nothing is copied)
# --------------------------------------------------------------------------------------
def build_mosaic_vrt(tif_paths, out_vrt, nodata=NODATA):
    """Write a GDAL .vrt that mosaics aligned uint8 rasters (same CRS, same pixel size).
    Where tiles overlap, valid pixels win over nodata. The .vrt is overwritten in place."""
    import rasterio
    from xml.sax.saxutils import escape

    tif_paths = [Path(p).resolve() for p in tif_paths]
    if not tif_paths:
        raise ValueError("no rasters to mosaic")
    infos = []
    for p in tif_paths:
        with rasterio.open(p) as s:
            infos.append((p, s.transform, s.width, s.height, s.crs))
    crs, t0 = infos[0][4], infos[0][1]
    rx, ry = t0.a, -t0.e
    for p, t, w, h, c in infos:
        if c != crs or abs(t.a - rx) > 1e-9 or abs(-t.e - ry) > 1e-9:
            raise ValueError(f"{p.name}: CRS / pixel size differs from the first raster")
        if abs((t.c - t0.c) / rx - round((t.c - t0.c) / rx)) > 1e-3 or abs((t0.f - t.f) / ry - round((t0.f - t.f) / ry)) > 1e-3:
            raise ValueError(f"{p.name}: pixel grid is not aligned with the first raster")

    left = min(t.c for _, t, _, _, _ in infos)
    top = max(t.f for _, t, _, _, _ in infos)
    right = max(t.c + w * t.a for _, t, w, _, _ in infos)
    bottom = min(t.f + h * t.e for _, t, _, h, _ in infos)
    W, H = int(round((right - left) / rx)), int(round((top - bottom) / ry))

    src_xml = []
    for p, t, w, h, _ in infos:
        xo, yo = int(round((t.c - left) / rx)), int(round((top - t.f) / ry))
        src_xml.append(
            f'    <ComplexSource>\n      <SourceFilename relativeToVRT="0">{escape(str(p))}</SourceFilename>\n'
            f'      <SourceBand>1</SourceBand>\n'
            f'      <SourceProperties RasterXSize="{w}" RasterYSize="{h}" DataType="Byte" BlockXSize="512" BlockYSize="512"/>\n'
            f'      <SrcRect xOff="0" yOff="0" xSize="{w}" ySize="{h}"/>\n'
            f'      <DstRect xOff="{xo}" yOff="{yo}" xSize="{w}" ySize="{h}"/>\n'
            f'      <NODATA>{nodata}</NODATA>\n    </ComplexSource>')
    xml = (f'<VRTDataset rasterXSize="{W}" rasterYSize="{H}">\n  <SRS>{escape(crs.to_wkt())}</SRS>\n'
           f'  <GeoTransform>{left!r}, {rx!r}, 0.0, {top!r}, 0.0, {-ry!r}</GeoTransform>\n'
           f'  <VRTRasterBand dataType="Byte" band="1">\n    <NoDataValue>{nodata}</NoDataValue>\n'
           + "\n".join(src_xml) + "\n  </VRTRasterBand>\n</VRTDataset>\n")
    out_vrt = Path(out_vrt)
    tmp = out_vrt.with_name(out_vrt.name + ".tmp")
    tmp.write_text(xml)
    os.replace(tmp, out_vrt)
    return out_vrt


# --------------------------------------------------------------------------------------
# raster clipping
# --------------------------------------------------------------------------------------
def _clip(src, geom, nodata=NODATA):
    """Clip a raster to one polygon (already in the raster CRS). Returns 2-D array or None."""
    from rasterio.mask import mask as rio_mask
    from shapely.geometry import mapping
    try:
        arr, _ = rio_mask(src, [mapping(geom)], crop=True, nodata=nodata, filled=True)
    except ValueError:                      # polygon does not overlap the raster
        return None
    return arr[0]


def load_subbasins(path, target_crs, layer=None, id_field=None):
    import geopandas as gpd
    try:
        gdf = gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)
    except Exception:
        gdf = gpd.read_file(path)
    if gdf.crs is None:
        raise ValueError(f"{path} has no CRS")
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf["full_area_km2"] = gdf.geometry.to_crs("EPSG:6933").area / 1e6      # equal-area projection
    gdf = gdf.to_crs(target_crs).reset_index(drop=True)

    if id_field is None:
        for cand in ("subbasin_id", "sbcode", "sub_basin", "id"):
            if cand in gdf.columns and gdf[cand].astype(str).is_unique:
                id_field = cand
                break
    gdf["subbasin_id"] = gdf[id_field].astype(str) if id_field else [f"SB{i + 1:02d}" for i in range(len(gdf))]
    gdf["subbasin_name"] = gdf["sub_basin"].astype(str) if "sub_basin" in gdf.columns else gdf["subbasin_id"]
    return gdf


# --------------------------------------------------------------------------------------
# current-conditions table
# --------------------------------------------------------------------------------------
def aggregate_subbasins(lulc_path, subbasins_path, params_yaml, runoff_path=None, layer=None,
                        id_field=None, min_valid_pixels=100, hsg=None):
    import rasterio

    P = load_params(params_yaml, hsg)
    pcols = pct_columns(P)
    rows = []
    with rasterio.open(lulc_path) as src:
        if not src.crs or not src.crs.is_projected:
            raise ValueError("LULC raster must be in a projected CRS (e.g. UTM) so areas are in metres.")
        px_km2 = abs(src.res[0] * src.res[1]) / 1e6
        gdf = load_subbasins(subbasins_path, src.crs, layer=layer, id_field=id_field)
        runoff_src = rasterio.open(runoff_path) if runoff_path and Path(runoff_path).exists() else None
        print(f"soil group assumed for CN: {P['hsg']}")
        try:
            for _, sb in gdf.iterrows():
                arr = _clip(src, sb.geometry)
                if arr is None:
                    print(f"  {sb['subbasin_id']}: outside raster - skipped")
                    continue
                valid = arr[arr != NODATA]
                valid = valid[valid < NUM_CLASSES]
                if valid.size < min_valid_pixels:
                    print(f"  {sb['subbasin_id']}: only {valid.size} valid pixels - skipped")
                    continue
                counts = np.bincount(valid, minlength=NUM_CLASSES)[:NUM_CLASSES].astype(np.float64)
                f = counts / counts.sum()
                vals = parameters_from_fractions(f, P)

                proxy = float("nan")
                if runoff_src is not None:
                    pr = _clip(runoff_src, sb.geometry)
                    if pr is not None and (pr != NODATA).any():
                        proxy = float(pr[pr != NODATA].mean())

                area = float(valid.size * px_km2)
                full = float(sb["full_area_km2"])
                row = {"subbasin_id": sb["subbasin_id"], "subbasin_name": sb["subbasin_name"],
                       "area_km2": area,
                       "built_up_pct": vals["built_up_pct"], "vegetation_pct": vals["vegetation_pct"],
                       "water_pct": vals["water_pct"], "other_pct": vals["other_pct"],
                       "impervious_pct": vals["impervious_pct"], "mean_runoff_coef": vals["mean_runoff_coef"],
                       "mean_CN": vals["mean_CN"], "mean_Manning": vals["mean_Manning"],
                       "mean_CN_pervious": vals["mean_CN_pervious"], "hsg_assumed": P["hsg"],
                       "mean_runoff_proxy_pct": proxy,
                       "full_area_km2": full,
                       "coverage_pct": float(min(100.0, area / full * 100.0)) if full > 0 else float("nan"),
                       "valid_pixels": int(valid.size)}
                row.update({c: float(v * 100.0) for c, v in zip(pcols, f)})
                rows.append(row)
                warn = "  <-- PARTIAL coverage" if row["coverage_pct"] < 90 else ""
                print(f"  {row['subbasin_id']:>16s} | {area:8.0f}/{full:8.0f} km2 ({row['coverage_pct']:5.1f}%) | "
                      f"built-up {row['built_up_pct']:5.2f}% | CN {row['mean_CN']:5.1f} | "
                      f"n {row['mean_Manning']:.3f} | C {row['mean_runoff_coef']:.3f}{warn}")
        finally:
            if runoff_src is not None:
                runoff_src.close()
    if not rows:
        raise RuntimeError("No sub-basin overlaps the LULC raster.")
    return pd.DataFrame(rows).round(4)


# --------------------------------------------------------------------------------------
# urbanisation scenario
# --------------------------------------------------------------------------------------
def apply_urbanization(f, delta_pp, convert_from, builtup_class=5):
    """Move delta_pp percentage points of the area into built-up, taken proportionally from
    `convert_from` classes. Returns (new fractions, applied delta in pp)."""
    f = np.asarray(f, dtype=np.float64).copy()
    idx = list(convert_from)
    pool = f[idx].sum()
    d = min(float(delta_pp) / 100.0, pool)
    if pool > 0 and d > 0:
        f[idx] -= f[idx] / pool * d
        f[builtup_class] += d
    return f, d * 100.0


def urban_scenario(df_current, params_yaml, delta_pp=None, selected_ids=None, convert_from=None, hsg=None):
    """delta_pp : float (same increase everywhere) or {subbasin_id: pp}. selected_ids=None -> all.
    Recomputes impervious %, CN, Manning's n and the runoff coefficient from the new class fractions."""
    if hsg is None and "hsg_assumed" in df_current.columns:
        hsg = str(df_current["hsg_assumed"].iloc[0])
    P = load_params(params_yaml, hsg)
    sc = P["scenario"]
    delta_pp = sc.get("delta_builtup_pp", 15) if delta_pp is None else delta_pp
    convert_from = convert_from or sc.get("convert_from", [4, 3, 2, 6])
    pcols = pct_columns(P)
    ids = set(map(str, selected_ids)) if selected_ids is not None else set(df_current["subbasin_id"].astype(str))

    rows = []
    for _, r in df_current.iterrows():
        sid = str(r["subbasin_id"])
        f = r[pcols].to_numpy(dtype=np.float64) / 100.0
        d_req = (delta_pp.get(sid, 0.0) if isinstance(delta_pp, dict) else delta_pp) if sid in ids else 0.0
        f_new, d_app = apply_urbanization(f, d_req, convert_from)
        if d_req and d_app < d_req - 1e-9:
            print(f"  {sid}: only {d_app:.1f} pp of the requested {d_req:.1f} pp could be converted")

        vals = parameters_from_fractions(f_new, P)
        new = r.copy()
        for k in ("built_up_pct", "vegetation_pct", "water_pct", "other_pct", "impervious_pct",
                  "mean_runoff_coef", "mean_CN", "mean_CN_pervious", "mean_Manning"):
            new[k] = vals[k]
        proxy = r.get("mean_runoff_proxy_pct", float("nan"))
        if pd.notna(proxy):          # proxy = impervious %, so it moves by the change in impervious %
            new["mean_runoff_proxy_pct"] = float(np.clip(proxy + (vals["impervious_pct"] - r["impervious_pct"]), 0, 100))
        for c, v in zip(pcols, f_new):
            new[c] = v * 100.0
        new["scenario_delta_builtup_pp"] = d_app
        rows.append(new)
    return pd.DataFrame(rows).round(4)


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lulc", required=True, help="LULC GeoTIFF or mosaic .vrt")
    ap.add_argument("--runoff", default=None, help="optional runoff-proxy GeoTIFF/.vrt (uint8 %%, 255 = nodata)")
    ap.add_argument("--subbasins", required=True)
    ap.add_argument("--params", default="configs/lulc_to_hydro_params.yaml")
    ap.add_argument("--hsg", default=None, choices=list(HSGS), help="hydrologic soil group for the CN (default: from yaml)")
    ap.add_argument("--out-dir", default="subbasin_tables")
    ap.add_argument("--delta-pp", type=float, default=None)
    ap.add_argument("--selected", nargs="*", default=None, help="sub-basin ids to urbanise (default: all)")
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cur = aggregate_subbasins(a.lulc, a.subbasins, a.params, runoff_path=a.runoff, hsg=a.hsg)
    cur.to_csv(out / "subbasin_params_current.csv", index=False)
    scn = urban_scenario(cur, a.params, delta_pp=a.delta_pp, selected_ids=a.selected)
    scn.to_csv(out / "subbasin_params_urban_scenario.csv", index=False)
    print("saved ->", out / "subbasin_params_current.csv", "and", out / "subbasin_params_urban_scenario.csv")


if __name__ == "__main__":
    main()
