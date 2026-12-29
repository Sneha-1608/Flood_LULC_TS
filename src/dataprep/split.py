"""
src/dataprep/split.py   (global toolkit)
========================================
Automatic, leakage-aware train/val/test split for any region.

  mode "tiles"  (>= min_tiles_for_tile_split MGRS tiles): whole tiles per split - like Pune.
  mode "blocks" (small regions, 1-3 tiles): spatial blocks of block_km x block_km; all dates of a
                location stay in the same block, so the same ground is never in two splits.
Both modes search seeds until every split contains every class that exists in the region
(>= min_class_frac of its labelled pixels), so no split misses e.g. Water or Built-up.
Physical overlap between MGRS tiles and the buffer between blocks are handled afterwards by
src.training.build_seg_cache.spatial_leakage_exclusion (LULC2 B3), identically for both modes.
"""
import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")


def _class_ok(stats, assign, min_frac):
    """stats: DataFrame unit -> class pixel counts (frac_0..6 * n); assign: unit -> split."""
    tot = stats.sum(0)
    present = tot / tot.sum() >= min_frac
    for s in SPLITS:
        sub = stats[[assign[u] == s for u in stats.index]]
        if sub.empty:
            return False
        frac = sub.sum(0) / max(sub.sum(0).sum(), 1)
        if (frac[present] < min_frac / 5).any():
            return False
    return True


def _search(units, weights, stats, ratios, seed, min_frac, tries=500):
    rng = np.random.default_rng(seed)
    best, best_err = None, 1e9
    w = np.asarray(weights, float)
    for _ in range(tries):
        order = rng.permutation(len(units))
        assign, acc = {}, {s: 0.0 for s in SPLITS}
        target = {s: ratios[s] * w.sum() for s in SPLITS}
        for i in order:
            s = max(SPLITS, key=lambda k: target[k] - acc[k])
            assign[units[i]] = s
            acc[s] += w[i]
        if not all(acc[s] > 0 for s in SPLITS):
            continue
        err = sum(abs(acc[s] - target[s]) for s in SPLITS) / w.sum()
        if _class_ok(stats, assign, min_frac) and err < best_err:
            best, best_err = assign, err
            if err < 0.03:
                break
    if best is None:
        raise RuntimeError("No split found with every class in every split - lower split.min_class_frac or use blocks mode.")
    return best, best_err


def make_split(meta, patch_stats, cfg_split, patch_size=256, res=10.0):
    """meta: patch metadata (date,tile,row,col,...); patch_stats: tile,row,col,frac_0..frac_6."""
    tiles = sorted(meta["tile"].unique())
    mode = cfg_split["mode"]
    if mode == "auto":
        mode = "tiles" if len(tiles) >= cfg_split["min_tiles_for_tile_split"] else "blocks"
    st = patch_stats.copy()
    fcols = [f"frac_{k}" for k in range(7)]
    if mode == "tiles":
        st["unit"] = st["tile"]
    else:
        bpx = int(round(cfg_split["block_km"] * 1000 / res / patch_size)) * patch_size
        st["unit"] = st["tile"] + "_" + (st["row"] // bpx).astype(str) + "_" + (st["col"] // bpx).astype(str)
    counts = st.groupby("unit")[fcols].sum()
    n_pos = st.groupby("unit").size()
    assign, err = _search(list(counts.index), n_pos.loc[counts.index].values, counts, cfg_split["ratios"],
                          cfg_split["seed"], cfg_split["min_class_frac"])
    st["split"] = st["unit"].map(assign)
    out = meta.merge(st[["tile", "row", "col", "unit", "split"]], on=["tile", "row", "col"], how="left")
    info = {"mode": mode, "n_units": int(len(counts)), "ratio_error": float(err),
            "patches": out["split"].value_counts().to_dict()}
    if mode == "tiles":
        info.update({f"{s}_tiles": sorted(t for t, v in assign.items() if v == s) for s in SPLITS})
    return out, info
