"""
src/floodgrowth/growth.py   (LULC5)
===================================
Future construction (urban growth) for any study region (case study: Pune district).

Method (a standard "transition-potential + demand allocation" land-change model, like the
CA-Markov / MOLUSCE / LCM family, with a gradient-boosted classifier as the potential model):
 1. Built-up history 2017-2023 (10 m IO annual LULC -> 30 m, made persistent).
 2. Transition potential  P(non-built -> built in 3 yr | drivers), drivers = elevation, slope, HAND,
    distance to rivers / roads / city centre / existing built-up, built density at 90 m, 450 m and 1.5 km.
 3. Calibrate on 2017->2020, VALIDATE (hindcast) on 2020->2023 with the Figure of Merit
    (Pontius et al. 2008) against two null models (random allocation, distance-to-built only).
 4. Demand = linear trend of built area 2017-2023. Each year 2024..2035 the demanded number of
    pixels is allocated to the highest-potential candidates; drivers that depend on built-up are
    recomputed every year (growth feeds growth).
 5. Scenarios with the SAME demand:
      BAU             : only water and very steep land excluded
      Flood-sensitive : additionally no new construction where HAND < hand_limit (default 5 m)
                        or within river_buffer_m (default 100 m) of a stream channel.
"""
import numpy as np
from scipy import ndimage

DRIVER_NAMES = ["elevation", "slope", "hand", "dist_river", "dist_road", "dist_centre", "dist_built",
                "dens_90m", "dens_450m", "dens_1500m"]


def dynamic_drivers(built, res):
    b = built.astype(np.float32)
    return {"dist_built": (ndimage.distance_transform_edt(~built) * res).astype(np.float32) if built.any()
            else np.full(built.shape, 1e6, np.float32),
            "dens_90m": ndimage.uniform_filter(b, 3, mode="constant"),
            "dens_450m": ndimage.uniform_filter(b, 15, mode="constant"),
            "dens_1500m": ndimage.uniform_filter(b, 51, mode="constant")}


def driver_stack(static, built, res, names=DRIVER_NAMES):
    dyn = dynamic_drivers(built, res)
    layers = []
    used = []
    for n in names:
        a = dyn.get(n, static.get(n))
        if a is None:
            continue
        layers.append(a)
        used.append(n)
    return layers, used


def _sample(cand, y, n_pos, n_neg, rng):
    pos = np.flatnonzero(cand & y)
    neg = np.flatnonzero(cand & ~y)
    pos = rng.choice(pos, size=min(n_pos, pos.size), replace=False)
    neg = rng.choice(neg, size=min(n_neg, neg.size), replace=False)
    idx = np.concatenate([pos, neg])
    return idx, np.concatenate([np.ones(pos.size, np.uint8), np.zeros(neg.size, np.uint8)])


def fit_potential(static, built_t0, built_t1, allowed, res, seed=0, n_pos=100_000, n_neg=300_000):
    """Train P(change) on pixels non-built at t0 inside `allowed`. Returns (model, names, auc, report)."""
    import time
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.inspection import permutation_importance
    t0 = time.time()
    rng = np.random.default_rng(seed)
    layers, names = driver_stack(static, built_t0, res)
    cand = (allowed & ~built_t0).ravel()
    y = (built_t1 & ~built_t0).ravel()
    idx, lab = _sample(cand, y, n_pos, n_neg, rng)
    X = np.stack([l.ravel()[idx] for l in layers], 1)
    perm = rng.permutation(len(idx))
    cut = int(0.8 * len(idx))
    tr, te = perm[:cut], perm[cut:]
    model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.1, max_leaf_nodes=63,
                                           l2_regularization=1.0, early_stopping=True, random_state=seed)
    model.fit(X[tr], lab[tr])
    auc = float(roc_auc_score(lab[te], model.predict_proba(X[te])[:, 1]))
    sub = te[:min(len(te), 20000)]
    pi = permutation_importance(model, X[sub], lab[sub], scoring="roc_auc", n_repeats=2, random_state=seed)
    print(f"    potential model: {len(tr):,} samples, {model.n_iter_} trees, AUC {auc:.3f} ({time.time() - t0:.0f}s)", flush=True)
    rep = {"auc_holdout": auc, "n_train": int(len(tr)), "n_pos": int(lab.sum()), "drivers": names,
           "importance_auc_drop": dict(zip(names, map(float, pi.importances_mean)))}
    return model, names, auc, rep


def potential_map(model, static, built, res, cand, chunk=2_000_000):
    layers, _ = driver_stack(static, built, res)
    flat = np.flatnonzero(cand.ravel())
    p = np.zeros(cand.size, np.float32)
    for i in range(0, flat.size, chunk):
        j = flat[i:i + chunk]
        p[j] = model.predict_proba(np.stack([l.ravel()[j] for l in layers], 1))[:, 1]
    return p.reshape(cand.shape)


def allocate(potential, cand, n_new, rng=None, stochastic=False, gamma=4.0):
    """Choose n_new candidate pixels (top potential, or sampled with p^gamma)."""
    flat = np.flatnonzero(cand.ravel())
    n_new = int(min(n_new, flat.size))
    out = np.zeros(cand.size, bool)
    if n_new <= 0:
        return out.reshape(cand.shape)
    p = potential.ravel()[flat]
    if stochastic:
        rng = rng or np.random.default_rng(0)
        w = np.power(np.maximum(p, 1e-9), gamma)
        pick = rng.choice(flat, size=n_new, replace=False, p=w / w.sum())
    else:
        pick = flat[np.argpartition(-p, n_new - 1)[:n_new]]
    out[pick] = True
    return out.reshape(cand.shape)


def figure_of_merit(built_t0, built_t1_obs, built_t1_sim, region):
    """Pontius FoM = hits / (hits + misses + false alarms), over change only, within region."""
    obs = built_t1_obs & ~built_t0 & region
    sim = built_t1_sim & ~built_t0 & region
    hits, misses, fa = int((obs & sim).sum()), int((obs & ~sim).sum()), int((~obs & sim).sum())
    fom = hits / max(hits + misses + fa, 1)
    return {"fom": fom, "hits": hits, "misses": misses, "false_alarms": fa,
            "producers_acc": hits / max(hits + misses, 1), "users_acc": hits / max(hits + fa, 1)}


def hindcast(static, built, allowed, res, region, t0=2017, t1=2020, t2=2023, seed=0, max_dist_m=5000.0):
    """Calibrate t0->t1, validate t1->t2 with the observed t1->t2 quantity. Includes null models.
    Candidates (for the model AND both nulls) are limited to max_dist_m from built-up land at t1, as in simulate()."""
    import time
    t_start = time.time()
    print(f"  hindcast {t0}->{t1} | {t1}->{t2}", flush=True)
    model, names, auc, rep = fit_potential(static, built[t0], built[t1], allowed, res, seed)
    dist = dynamic_drivers(built[t1], res)["dist_built"]
    cand = allowed & ~built[t1] & region
    if max_dist_m:
        cand &= dist <= max_dist_m
    n_obs = int((built[t2] & ~built[t1] & region).sum())
    print(f"    predicting potential on {int(cand.sum()):,} candidate pixels...", flush=True)
    pot = potential_map(model, static, built[t1], res, cand)
    sim = built[t1] | allocate(pot, cand, n_obs)
    res_model = figure_of_merit(built[t1], built[t2], sim, region)
    rng = np.random.default_rng(seed)
    rand = built[t1] | allocate(rng.random(cand.shape).astype(np.float32), cand, n_obs)
    near = built[t1] | allocate(-dist, cand, n_obs)
    print(f"    FoM {res_model['fom']:.3f} | done in {(time.time() - t_start) / 60:.1f} min", flush=True)
    return {"calibration": f"{t0}->{t1}", "validation": f"{t1}->{t2}", "n_new_observed": n_obs,
            "candidates_within_m": max_dist_m,
            "model": res_model, "null_random": figure_of_merit(built[t1], built[t2], rand, region),
            "null_nearest_to_built": figure_of_merit(built[t1], built[t2], near, region),
            "potential_model": rep}, sim, pot


def demand_trend(built, region, years, kind="linear"):
    ys = np.array(sorted(years))
    area = np.array([int((built[y] & region).sum()) for y in ys], np.float64)
    if kind == "exponential":
        k, c = np.polyfit(ys, np.log(area), 1)
        f = lambda t: float(np.exp(c + k * t))
    else:
        k, c = np.polyfit(ys, area, 1)
        f = lambda t: float(c + k * t)
    return f, dict(zip(ys.tolist(), area.tolist()))


def simulate(model, static, built_start, start_year, end_year, demand_fn, allowed, res, region,
             snapshot_years=(2025, 2030, 2035), stochastic=False, seed=0, max_dist_m=5000.0, recompute_every=3):
    """
    Yearly allocation. Returns (year_built uint16 map: 0 = not built by end, else year), snapshots.
    Speed-ups for a district-size grid on Colab: candidates are limited to max_dist_m from existing
    built-up land (checked in the hindcast: almost all new construction is within this distance) and
    the potential surface is recomputed every `recompute_every` years (the distance limit every year).
    """
    import time
    rng = np.random.default_rng(seed)
    built = built_start.copy()
    year_built = np.zeros(built.shape, np.uint16)
    snaps, pot = {}, None
    t0 = time.time()
    for k, y in enumerate(range(start_year + 1, end_year + 1)):
        need = int(round(demand_fn(y) - (built & region).sum()))
        cand = allowed & ~built & region
        if max_dist_m:
            cand &= dynamic_drivers(built, res)["dist_built"] <= max_dist_m
        new_pot = need > 0 and (pot is None or k % max(1, recompute_every) == 0)
        if need > 0:
            if new_pot:
                pot = potential_map(model, static, built, res, cand)
            new = allocate(pot * cand, cand, need, rng, stochastic)
            built |= new
            year_built[new] = y
        if y in snapshot_years:
            snaps[y] = built.copy()
        print(f"    {y}: +{max(need, 0):,} px{' (potential recomputed)' if new_pot else ''} | "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    return year_built, snaps


def share_within(built_t0, built_t1, res, region, dist_m=5000.0):
    """Share of observed new construction that lies within dist_m of earlier built-up (justifies max_dist_m)."""
    new = built_t1 & ~built_t0 & region
    d = dynamic_drivers(built_t0, res)["dist_built"]
    return float((new & (d <= dist_m)).sum() / max(new.sum(), 1))
