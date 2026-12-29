"""
src/uncertainty/runoff_engine.py   (Member 4 - M4/M6)
=====================================================
Count-based SCS-CN runoff engine.

Runoff depends only on each pixel's CN (class x soil group x antecedent moisture), so for one
land-cover map it is enough to COUNT pixels per (unit, class, soil group). Everything after that is
a 7 x 4 x 3 lookup:

    counts[unit, class, hsg]  x  Q(P_unit, CN[class, hsg, amc], lambda)  x  pixel area  ->  volume

This keeps memory tiny and makes 200+ Monte-Carlo maps and thousands of Sobol evaluations cheap.

SCS-CN (NRCS NEH-630 ch. 10), metric:  S = 25400/CN - 254  (mm),  Ia = lambda * S,
                                        Q = (P - Ia)^2 / (P - Ia + S)  for P > Ia, else 0.
Antecedent moisture (Chow, Maidment & Mays 1988):  CN_I = 4.2 CN / (10 - 0.058 CN),
                                                   CN_III = 23 CN / (10 + 0.13 CN).
lambda (Ia ratio) is applied directly to S (no S-conversion between lambda = 0.2 and 0.05): stated assumption.
"""
import numpy as np
import yaml

HSGS = ["A", "B", "C", "D"]
AMCS = ["I", "II", "III"]
NUM_CLASSES = 7


def load_cn_table(params_yaml):
    """(7, 4) CN for AMC II from the frozen Member-3 lookup + impervious fraction (7,)."""
    cfg = yaml.safe_load(open(params_yaml))
    cls = cfg["classes"]
    cn = np.array([[float(cls[i]["CN"][h]) if isinstance(cls[i]["CN"], dict) else float(cls[i]["CN"]) for h in HSGS]
                   for i in range(NUM_CLASSES)])
    imp = np.array([float(cls[i]["impervious_fraction"]) for i in range(NUM_CLASSES)])
    names = [cls[i]["name"] for i in range(NUM_CLASSES)]
    scen = cfg.get("scenario", {})
    return {"cn": cn, "impervious_fraction": imp, "names": names,
            "default_hsg": str(cfg.get("default_hsg", "C")).upper(),
            "convert_from": list(scen.get("convert_from", [4, 3, 2, 6])),
            "delta_builtup_pp": float(scen.get("delta_builtup_pp", 15))}


def amc_adjust(cn, amc="II"):
    cn = np.asarray(cn, dtype=np.float64)
    if amc == "I":
        out = 4.2 * cn / (10.0 - 0.058 * cn)
    elif amc == "III":
        out = 23.0 * cn / (10.0 + 0.13 * cn)
    else:
        out = cn.copy()
    return np.where(cn >= 100, 100.0, np.clip(out, 1.0, 100.0))


def scs_runoff_mm(P, cn, lam=0.2):
    """Direct runoff depth (mm) for rainfall P (mm); broadcasts. CN = 100 -> Q = P."""
    P = np.asarray(P, dtype=np.float64)
    cn = np.asarray(cn, dtype=np.float64)
    S = 25400.0 / np.clip(cn, 1.0, 100.0) - 254.0
    Ia = lam * S
    pe = np.maximum(P - Ia, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        Q = np.where(pe > 0, pe * pe / (pe + S), 0.0)
    return np.where(cn >= 100, P, Q)


def q_lookup(P_unit, cn_table, amc="II", lam=0.2, cn_shift=None):
    """Runoff (mm) per (unit, class, hsg): P_unit (U,) mm; cn_table (7,4); cn_shift (7,) added to CN (AMC II)."""
    cn = np.array(cn_table, dtype=np.float64)
    if cn_shift is not None:
        cn = np.clip(cn + np.asarray(cn_shift, dtype=np.float64)[:, None], 30.0, 100.0)
        cn[np.asarray(cn_table) >= 100] = 100.0                      # open water stays 100
    cn = amc_adjust(cn, amc)
    return scs_runoff_mm(np.asarray(P_unit, dtype=np.float64)[:, None, None], cn[None], lam)   # (U,7,4)


def override_hsg(counts, hsg_index):
    """Move every count to one soil group (used when the soil map is a single assumed group)."""
    c = np.asarray(counts)
    out = np.zeros_like(c)
    out[..., hsg_index] = c.sum(-1)
    return out


def urbanise_counts(counts, delta_pp, convert_from, builtup=5):
    """+delta_pp of each unit's mapped area becomes built-up, taken proportionally from `convert_from`
    classes (same rule as subbasin_aggregation.apply_urbanization). counts (..., U, 7, H) float."""
    c = np.asarray(counts, dtype=np.float64).copy()
    tot = c.sum(axis=(-2, -1), keepdims=True)                       # (..., U, 1, 1)
    pool = c[..., convert_from, :]                                  # (..., U, k, H)
    pool_tot = pool.sum(axis=(-2, -1), keepdims=True)
    move = np.minimum(tot * delta_pp / 100.0, pool_tot)
    frac = np.where(pool_tot > 0, pool / np.maximum(pool_tot, 1e-12), 0.0)
    taken = frac * move                                             # per (class, hsg)
    c[..., convert_from, :] -= taken
    c[..., builtup, :] += taken.sum(axis=-2)
    return c


class RunoffEngine:
    """counts: (..., U, 7, 4) pixel counts; px_area_m2: area of one counted pixel."""

    def __init__(self, cn_table, impervious_fraction, px_area_m2):
        self.cn = np.asarray(cn_table, dtype=np.float64)
        self.imp = np.asarray(impervious_fraction, dtype=np.float64)
        self.px = float(px_area_m2)

    def summarize(self, counts, P_unit, amc="II", lam=0.2, cn_shift=None):
        c = np.asarray(counts, dtype=np.float64)
        Q = q_lookup(P_unit, self.cn, amc, lam, cn_shift)            # (U,7,4) mm
        n = c.sum(axis=(-2, -1))                                     # (..., U)
        vol_m3 = (c * Q).sum(axis=(-2, -1)) * self.px / 1000.0       # mm * m2 / 1000 = m3
        cn_used = self.cn.copy()
        if cn_shift is not None:
            cn_used = np.clip(cn_used + np.asarray(cn_shift, dtype=np.float64)[:, None], 30.0, 100.0)
            cn_used[self.cn >= 100] = 100.0
        cn_used = amc_adjust(cn_used, amc)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_cn = np.where(n > 0, (c * cn_used).sum(axis=(-2, -1)) / n, np.nan)
            imp = np.where(n > 0, (c.sum(-1) * self.imp).sum(-1) / n * 100.0, np.nan)
            depth = np.where(n > 0, vol_m3 / (n * self.px) * 1000.0, np.nan)
        return {"volume_Mm3": vol_m3 / 1e6, "depth_mm": depth, "mean_CN": mean_cn, "impervious_pct": imp,
                "area_km2": n * self.px / 1e6}


def counts_from_maps(class_map, unit_map, n_units, hsg_map=None, hsg_default=2, weights=None):
    """Exact counts (U, 7, 4) from a class map (uint8, 255 = nodata) and unit ids (-1 = outside)."""
    cl = np.asarray(class_map).ravel()
    un = np.asarray(unit_map).ravel().astype(np.int64)
    hs = np.full(cl.shape, hsg_default, np.int64) if hsg_map is None else np.asarray(hsg_map).ravel().astype(np.int64)
    ok = (cl < NUM_CLASSES) & (un >= 0) & (un < n_units) & (hs >= 0) & (hs < 4)
    idx = (un[ok] * NUM_CLASSES + cl[ok].astype(np.int64)) * 4 + hs[ok]
    w = None if weights is None else np.asarray(weights).ravel()[ok]
    return np.bincount(idx, weights=w, minlength=n_units * NUM_CLASSES * 4).reshape(n_units, NUM_CLASSES, 4)


def interval_table(samples, q=(5, 50, 95)):
    """samples (S, U) -> dict of arrays: mean, p5, p50, p95."""
    s = np.asarray(samples, dtype=np.float64)
    out = {"mean": np.nanmean(s, 0)}
    for k in q:
        out[f"p{k}"] = np.nanpercentile(s, k, axis=0)
    return out


def class_pair_variance(class_totals, q_class):
    """Exact decomposition of Var(V) for V = sum_k q_k N_k with sum_k N_k constant:
       Var(V) = sum_{k<l} -Cov(N_k, N_l) (q_k - q_l)^2.
    class_totals (S, 7) sample totals per class; q_class (7,) runoff per pixel (any unit).
    Returns (pairs list of (k, l, share), total variance, residual)."""
    N = np.asarray(class_totals, dtype=np.float64)
    q = np.asarray(q_class, dtype=np.float64)
    C = np.cov(N, rowvar=False)
    V = N @ q
    var = float(np.var(V, ddof=1))
    pairs = []
    for k in range(len(q)):
        for l in range(k + 1, len(q)):
            pairs.append((k, l, float(-C[k, l] * (q[k] - q[l]) ** 2)))
    tot = sum(p[2] for p in pairs)
    pairs = [(k, l, v / var if var > 0 else np.nan) for k, l, v in pairs]
    return sorted(pairs, key=lambda t: -abs(t[2]) if np.isfinite(t[2]) else 0), var, var - tot
