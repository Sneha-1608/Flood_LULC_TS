"""
src/uncertainty/analysis.py   (Member 4 - M4, M6)
==================================================
Tables built from the Monte-Carlo count pool (nothing here touches rasters, so every table can be
regenerated in seconds - scripts/reproduce_main_table.py uses these functions).
"""
import numpy as np
import pandas as pd

from src.uncertainty.runoff_engine import (RunoffEngine, override_hsg, urbanise_counts, q_lookup,
                                           class_pair_variance, HSGS, AMCS)
from src.uncertainty.stability import rank_stability

RPS = (2, 10, 25, 50, 100)


# ------------------------------------------------------------------------------------------------
# rainfall per unit
# ------------------------------------------------------------------------------------------------
def storms_from_latlon(lat, lon, storms_csv=None, fixed=None, return_periods=RPS):
    """Design 1-day rainfall (mm) per unit: nearest grid cell of the flood notebook's Gumbel table
    (urban_flood/tables/design_storms.csv: lat, lon, P2..P100), else `fixed` {rp: mm} everywhere."""
    from pathlib import Path
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    if storms_csv is not None and Path(storms_csv).exists():
        st = pd.read_csv(storms_csv)
        d = (st["lat"].to_numpy()[None] - lat[:, None]) ** 2 + (st["lon"].to_numpy()[None] - lon[:, None]) ** 2
        near = d.argmin(1)
        return {rp: st[f"P{rp}"].to_numpy()[near].astype(float) for rp in return_periods if f"P{rp}" in st}, "gumbel"
    if not fixed:
        raise ValueError("No design-storm table and no fixed storms given.")
    return {int(rp): np.full(len(lat), float(v)) for rp, v in fixed.items()}, "fixed"


def storms_per_unit(units_gdf, storms_csv=None, fixed=None, return_periods=RPS):
    c = units_gdf.to_crs(4326).geometry.representative_point()
    return storms_from_latlon(c.y.to_numpy(), c.x.to_numpy(), storms_csv, fixed, return_periods)


# ------------------------------------------------------------------------------------------------
# interval tables
# ------------------------------------------------------------------------------------------------
def interval_table(engine, pool, P_unit, unit_ids, point=None, dates=None, wc2021=None, amc="II", lam=0.2,
                   hsg_index=None, extra_cols=None):
    """One row per unit: mean, P5, P50, P95 of runoff volume/depth, mean CN, impervious %, and the
    arg-max point value, the date-ensemble range and the 2021 WorldCover value for comparison."""
    adj = (lambda c: override_hsg(c, hsg_index)) if hsg_index is not None else (lambda c: c)
    R = engine.summarize(adj(pool), P_unit, amc, lam)
    rows = []
    pt = engine.summarize(adj(point), P_unit, amc, lam) if point is not None else None
    dt = [engine.summarize(adj(v), P_unit, amc, lam) for v in (dates or {}).values()]
    wc = engine.summarize(adj(wc2021), P_unit, amc, lam) if wc2021 is not None else None
    for u, uid in enumerate(unit_ids):
        r = {"unit": uid, "P_mm": float(P_unit[u]), "area_km2": float(np.mean(R["area_km2"][:, u]))}
        for k in ("volume_Mm3", "depth_mm", "mean_CN", "impervious_pct"):
            s = R[k][:, u]
            r.update({f"{k}_mean": float(np.mean(s)), f"{k}_p5": float(np.percentile(s, 5)),
                      f"{k}_p50": float(np.percentile(s, 50)), f"{k}_p95": float(np.percentile(s, 95))})
            if pt is not None:
                r[f"{k}_argmax"] = float(pt[k][u])
            if dt:
                v = [d[k][u] for d in dt]
                r[f"{k}_dates_min"], r[f"{k}_dates_max"] = float(np.min(v)), float(np.max(v))
            if wc is not None:
                r[f"{k}_wc2021"] = float(wc[k][u])
        rows.append(r)
    df = pd.DataFrame(rows)
    if extra_cols is not None:
        df = df.merge(extra_cols, on="unit", how="left")
    return df


def total_volume_samples(engine, pool, P_unit, mask=None, amc="II", lam=0.2):
    R = engine.summarize(pool, P_unit, amc, lam)
    v = R["volume_Mm3"] if mask is None else R["volume_Mm3"][:, mask]
    return v.sum(1)


# ------------------------------------------------------------------------------------------------
# M6: Sobol model over the count pool
# ------------------------------------------------------------------------------------------------
FACTORS = ["land_cover_map", "soil_group", "AMC", "Ia_ratio", "rain_multiplier",
           "CN_Trees", "CN_Shrubland", "CN_Grassland", "CN_Cropland", "CN_Built-up", "CN_Bare"]


def make_sobol_model(engine, pool, storms, mask, hsg_levels=("B", "C", "D"), lam_range=(0.05, 0.2),
                     rain_range=(0.8, 1.2), cn_range=5.0, amc_levels=AMCS):
    """Returns f(X) with X in [0,1)^11 -> (n, n_return_periods) total runoff volume (Mm3) over `mask` units."""
    rps = sorted(storms)
    P = np.stack([storms[rp] for rp in rps])                       # (K, U)
    pool_m = np.asarray(pool)[:, mask]                             # (S, U', 7, 4)
    Pm = P[:, mask]
    S = pool_m.shape[0]
    hsg_idx = [HSGS.index(h) for h in hsg_levels]
    pool_h = {h: override_hsg(pool_m, h).astype(np.float64) for h in hsg_idx}

    def f(X):
        X = np.atleast_2d(X)
        out = np.empty((len(X), len(rps)))
        for i, x in enumerate(X):
            s = min(int(x[0] * S), S - 1)
            h = hsg_idx[min(int(x[1] * len(hsg_idx)), len(hsg_idx) - 1)]
            amc = amc_levels[min(int(x[2] * len(amc_levels)), len(amc_levels) - 1)]
            lam = lam_range[0] + x[3] * (lam_range[1] - lam_range[0])
            rain = rain_range[0] + x[4] * (rain_range[1] - rain_range[0])
            shift = np.zeros(7)
            shift[1:7] = (x[5:11] * 2 - 1) * cn_range
            c = pool_h[h][s]                                       # (U', 7, 4)
            for k in range(len(rps)):
                Q = q_lookup(Pm[k] * rain, engine.cn, amc, lam, shift)
                out[i, k] = (c * Q).sum() * engine.px / 1000.0 / 1e6
        return out
    return f, rps


def confusion_shares(engine, pool, P_mean, hsg_index=2, amc="II", lam=0.2, names=None):
    """Which class confusions drive the land-cover part of the runoff variance (pooled over units)."""
    tot = np.asarray(pool, dtype=np.float64).sum(axis=(1, 3))      # (S, 7)
    q = q_lookup(np.array([P_mean]), engine.cn, amc, lam)[0][:, hsg_index]
    pairs, var, resid = class_pair_variance(tot, q)
    names = names or [str(i) for i in range(7)]
    df = pd.DataFrame([{"confusion": f"{names[k]} <-> {names[l]}", "share_of_LC_variance": s} for k, l, s in pairs])
    return df, var, resid


# ------------------------------------------------------------------------------------------------
# rank stability
# ------------------------------------------------------------------------------------------------
def rank_tables(engine, pool, P_unit, keep, wc2021=None, delta_pp=15, convert_from=(4, 3, 2, 6), k=10,
                amc="II", lam=0.2):
    """Stability of catchment rankings: current runoff depth, +delta_pp urban scenario increase,
    2021 -> 2025 change (needs wc2021)."""
    out = {}
    pool_k = np.asarray(pool, dtype=np.float64)[:, keep]
    Pk = np.asarray(P_unit)[keep]
    cur = engine.summarize(pool_k, Pk, amc, lam)["depth_mm"]
    out["current depth (P100)"] = rank_stability(cur, k)
    scn = engine.summarize(urbanise_counts(pool_k, delta_pp, list(convert_from)), Pk, amc, lam)["depth_mm"]
    out[f"+{delta_pp:g} pp scenario increase"] = rank_stability(scn - cur, k)
    if wc2021 is not None:
        base = engine.summarize(np.asarray(wc2021)[keep], Pk, amc, lam)["depth_mm"]
        out["2021 -> 2025 change"] = rank_stability(cur - base[None], k)
    return out
