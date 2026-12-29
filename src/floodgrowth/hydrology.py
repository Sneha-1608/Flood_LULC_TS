"""
src/floodgrowth/hydrology.py   (LULC5)
======================================
Land cover -> runoff -> flood exposure, per pixel and per catchment.

 * SCS Curve Number (USDA NRCS NEH-630 ch.10):  S = 25400/CN - 254 (mm),  Ia = lambda*S,
   Q = (P - Ia)^2 / (P - Ia + S) for P > Ia, else 0.  lambda = 0.2 (classic) or 0.05 (Hawkins et al. 2002).
 * Design storms: Gumbel (EV-I, method of moments) fit to IMD annual 1-day maxima per 0.25 deg cell,
   P_T = u - alpha*ln(-ln(1 - 1/T)).
 * Flood exposure = built-up area on flood-prone terrain (HAND classes from terrain.py).
 * Catchment priority = rank-average of (increase in 100-yr runoff volume) and (built-up exposed on
   flood-prone land in 2035): high = growing runoff AND people/buildings in the way.
"""
import numpy as np
import pandas as pd

CLASS_NAMES = ["Water", "Trees", "Shrubland", "Grassland", "Cropland", "Built-up", "Bare/Sparse"]
BUILTUP = 5
LOW_IMPACT_BUILT = 7       # extra class for scenarios: new built-up with green infrastructure
# Same table as LULC3 configs/lulc_to_hydro_params.yaml (NRCS TR-55, AMC II)
DEFAULT_CN = {"A": [100, 36, 35, 49, 67, 89, 77], "B": [100, 60, 56, 69, 78, 92, 86],
              "C": [100, 73, 70, 79, 85, 94, 91], "D": [100, 79, 77, 84, 89, 95, 94]}
RETURN_PERIODS = (2, 10, 25, 50, 100)


def with_green_class(cn_table, green_cn):
    """Append CN for class 7 = new built-up with low-impact design (e.g. 1/4-acre residential, 38%
    impervious: TR-55 CN 83 for HSG C instead of 94 for commercial)."""
    return np.append(np.asarray(cn_table, np.float32)[:7], np.float32(green_cn))


def load_cn_table(yaml_path=None, hsg="C"):
    if yaml_path:
        try:
            import yaml
            y = yaml.safe_load(open(yaml_path))
            return np.array([float(y["classes"][k]["CN"][hsg]) for k in range(7)], np.float32)
        except Exception as e:
            print("CN yaml not usable, using built-in TR-55 table:", e)
    return np.array(DEFAULT_CN[hsg], np.float32)


def cn_map(class_map, cn_table, nodata=255):
    out = np.full(class_map.shape, np.nan, np.float32)
    ok = class_map != nodata
    out[ok] = cn_table[class_map[ok]]
    return out


def scs_runoff_mm(P, CN, lam=0.2):
    P = np.asarray(P, np.float64)
    CN = np.clip(np.asarray(CN, np.float64), 1, 100)
    S = 25400.0 / CN - 254.0
    Ia = lam * S
    with np.errstate(invalid="ignore", divide="ignore"):
        Q = np.where(P > Ia, (P - Ia) ** 2 / (P - Ia + S), 0.0)
    return Q


def gumbel_quantiles(annual_max, return_periods=RETURN_PERIODS):
    x = np.asarray(annual_max, np.float64)
    x = x[np.isfinite(x)]
    alpha = np.sqrt(6) * x.std(ddof=1) / np.pi
    u = x.mean() - 0.5772 * alpha
    return {T: float(u - alpha * np.log(-np.log(1 - 1 / T))) for T in return_periods}


def design_storms_by_cell(amax_df, return_periods=RETURN_PERIODS, min_years=20):
    rows = []
    for (lat, lon), g in amax_df.groupby(["lat", "lon"]):
        if g["max_1day_mm"].notna().sum() < min_years:
            continue
        q = gumbel_quantiles(g["max_1day_mm"], return_periods)
        rows.append({"lat": lat, "lon": lon, "n_years": int(len(g)), **{f"P{T}": v for T, v in q.items()}})
    return pd.DataFrame(rows)


def assign_storms_to_catchments(catch_gdf, storms_df):
    """Nearest IMD cell to each catchment centroid (in lat/lon)."""
    c = catch_gdf.to_crs(4326).geometry.representative_point()
    lat, lon = storms_df["lat"].to_numpy(), storms_df["lon"].to_numpy()
    idx = [int(np.argmin((lat - p.y) ** 2 + (lon - p.x) ** 2)) for p in c]
    s = storms_df.iloc[idx].reset_index(drop=True)
    return pd.concat([catch_gdf[["catch_id"]].reset_index(drop=True),
                      s.drop(columns=["n_years"]).add_prefix("imd_")], axis=1)


def catchment_table(ids, codes, class_maps, hazard, storms, cn_table, pixel_km2, lam=0.2,
                    return_periods=RETURN_PERIODS):
    """
    ids        : int raster of catchment index (-1 outside)
    class_maps : {"2025": arr, "2035_BAU": arr, ...}  (7-class maps, 255 = no data)
    hazard     : uint8 HAND class (0 low .. 3 very high)
    storms     : DataFrame catch_id + imd_P{T}
    Returns long DataFrame: one row per catchment x scenario.
    """
    inv = {v: k for k, v in codes.items()}
    n = len(codes)
    ok = ids >= 0
    flat_id = ids[ok]
    area = np.bincount(flat_id, minlength=n) * pixel_km2
    flood_prone = hazard[ok] >= 2
    storms = storms.set_index("catch_id")
    rows = []
    for scen, cm in class_maps.items():
        c = cm[ok]
        valid = c != 255
        cc = np.where(valid, c, 0)
        cc = np.where(cc >= len(cn_table), BUILTUP, cc)
        cn = np.where(valid, cn_table[cc], 0.0)
        nv = np.bincount(flat_id, weights=valid, minlength=n)
        cn_mean = np.bincount(flat_id, weights=cn, minlength=n) / np.maximum(nv, 1)
        built = (c == BUILTUP) | (c == LOW_IMPACT_BUILT)
        built_km2 = np.bincount(flat_id, weights=built, minlength=n) * pixel_km2
        exposed_km2 = np.bincount(flat_id, weights=built & flood_prone, minlength=n) * pixel_km2
        for i in range(n):
            cid = inv[i]
            r = {"catch_id": cid, "scenario": scen, "area_km2": area[i], "valid_frac": nv[i] * pixel_km2 / max(area[i], 1e-9),
                 "builtup_pct": 100 * built_km2[i] / max(area[i], 1e-9), "mean_CN": cn_mean[i],
                 "builtup_on_floodprone_km2": exposed_km2[i]}
            for T in return_periods:
                P = float(storms.loc[cid, f"imd_P{T}"]) if cid in storms.index else np.nan
                Q = float(scs_runoff_mm(P, cn_mean[i], lam)) if np.isfinite(P) else np.nan
                r[f"P{T}_mm"], r[f"Q{T}_mm"] = P, Q
                r[f"V{T}_Mm3"] = Q * area[i] * 1e-3 if np.isfinite(Q) else np.nan    # mm * km2 = 1e3 m3
            rows.append(r)
    return pd.DataFrame(rows)


def priority_ranking(tab, base="2025", future="2035_BAU", T=100):
    b = tab[tab.scenario == base].set_index("catch_id")
    f = tab[tab.scenario == future].set_index("catch_id")
    d = pd.DataFrame({"area_km2": b["area_km2"],
                      "builtup_pct_now": b["builtup_pct"], "builtup_pct_future": f["builtup_pct"],
                      "dQ_mm": f[f"Q{T}_mm"] - b[f"Q{T}_mm"], "dV_Mm3": f[f"V{T}_Mm3"] - b[f"V{T}_Mm3"],
                      "exposed_now_km2": b["builtup_on_floodprone_km2"],
                      "exposed_future_km2": f["builtup_on_floodprone_km2"]})
    d["priority_score"] = (d["dV_Mm3"].rank(pct=True) + d["exposed_future_km2"].rank(pct=True)) / 2
    d["priority_class"] = pd.cut(d["priority_score"], [0, 0.5, 0.75, 0.9, 1.0001],
                                 labels=["Low", "Medium", "High", "Very high"], include_lowest=True)
    return d.sort_values("priority_score", ascending=False)


def mann_kendall_sen(years, values):
    """Trend of annual maxima: Sen's slope (mm/decade) + Mann-Kendall p-value (Kendall tau, no ties correction)."""
    from scipy.stats import kendalltau
    y = np.asarray(years, float)
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    y, v = y[ok], v[ok]
    i, j = np.triu_indices(len(y), 1)
    slope = np.median((v[j] - v[i]) / (y[j] - y[i])) if len(y) > 2 else np.nan
    tau, p = kendalltau(y, v) if len(y) > 2 else (np.nan, np.nan)
    return {"sen_slope_mm_per_decade": float(10 * slope), "kendall_tau": float(tau), "p_value": float(p),
            "n_years": int(len(y)), "first": int(y.min()) if len(y) else None, "last": int(y.max()) if len(y) else None}
