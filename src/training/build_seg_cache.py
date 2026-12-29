"""
src/training/build_seg_cache.py   (LULC2 v2)
============================================
  1. export_masks_to_npy        data/masks/{tile}_lulc7.tif -> data/cache/masks_npy/{tile}_lulc7.npy
  2. compute_patch_stats        class fractions per (tile,row,col)
  3. tile_footprints            ground footprint (UTM) of every MGRS tile from its B02.tif
  4. spatial_leakage_exclusion  NEW: drop train/val patches that touch (or lie within a buffer of) a
                                MORE held-out patch - across MGRS tile overlaps (~9.8 km), between
                                spatial blocks and across UTM zones. Test is never cut.
  5. select_cache_patches       train: tile/date-stratified, rare-class-aware; val/test: uniform
  6. build_shards               NEW: harmonised reflectance (BOA offset removed) + no-data labels -> 255
  7. sync_cache_to_local
  8. norm_stats_from_cache      NEW: mean/std from TRAIN patches only, valid pixels only
                                (v1 used patches from all 8 tiles incl. val/test, and counted no-data zeros)
  9. class_weights_from_cache   NEW: median-frequency weights from the pixels the network actually
                                sees (v1 combined rare-class over-sampling AND full-tile weights =
                                double compensation -> Built-up precision 0.39 / Bare 0.15)
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import time

import numpy as np
import pandas as pd

from src.common.preprocessing import harmonize_9ch, apply_nodata_to_mask, valid_mask_9ch, CHANNEL_NAMES

NUM_CLASSES = 7
IGNORE_INDEX = 255
HELD_OUT = {"train": ("val", "test"), "val": ("test",), "test": ()}


def _atomic_np_save(path, arr):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def _atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def load_split_metadata(split_csv):
    df = pd.read_csv(split_csv)
    df["path"] = df["path"].astype(str).str.replace(r"^images/", "", regex=True)
    need = {"patch", "date", "tile", "row", "col", "path", "split"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{split_csv} is missing columns {missing}")
    return df


def export_masks_to_npy(masks_dir, out_dir, tiles):
    import rasterio
    masks_dir, out_dir = Path(masks_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for tile in tiles:
        src_path, dst_path = masks_dir / f"{tile}_lulc7.tif", out_dir / f"{tile}_lulc7.npy"
        if dst_path.exists():
            try:
                a = np.load(dst_path, mmap_mode="r")
                with rasterio.open(src_path) as src:
                    if a.shape == (src.height, src.width):
                        print(f"  {tile}: npy mask already exists - skip")
                        continue
            except Exception:
                pass
        with rasterio.open(src_path) as src:
            mask = src.read(1).astype(np.uint8)
        _atomic_np_save(dst_path, mask)
        print(f"  {tile}: saved {mask.shape}")


def compute_patch_stats(meta_df, mask_npy_dir, out_csv, patch_size=256):
    out_csv = Path(out_csv)
    if out_csv.exists():
        print(f"  patch stats already exist - loading {out_csv.name}")
        return pd.read_csv(out_csv)
    pos = meta_df[["tile", "row", "col"]].drop_duplicates()
    records = []
    for tile, g in pos.groupby("tile"):
        mask = np.load(Path(mask_npy_dir) / f"{tile}_lulc7.npy")
        for r, c in zip(g["row"].to_numpy(), g["col"].to_numpy()):
            block = mask[r:r + patch_size, c:c + patch_size]
            counts = np.bincount(block.ravel(), minlength=256)
            n = float(block.size)
            rec = {"tile": tile, "row": int(r), "col": int(c), "valid_frac": 1.0 - counts[IGNORE_INDEX] / n}
            for k in range(NUM_CLASSES):
                rec[f"frac_{k}"] = counts[k] / n
            records.append(rec)
        del mask
    stats = pd.DataFrame(records)
    stats.to_csv(out_csv, index=False)
    return stats


# ----------------------------------------------------------------------------------------
# Spatial leakage control
# ----------------------------------------------------------------------------------------
def tile_footprints(raw_s2_dir, tiles):
    """tile -> dict(left,bottom,right,top,res,crs) from the first B02.tif found for that tile (any CRS)."""
    import rasterio
    out = {}
    for tile in tiles:
        hits = sorted(Path(raw_s2_dir).glob(f"*/{tile}/B02.tif"))
        if not hits:
            raise FileNotFoundError(f"No B02.tif for tile {tile} under {raw_s2_dir}")
        with rasterio.open(hits[0]) as src:
            b = src.bounds
            out[tile] = {"left": b.left, "bottom": b.bottom, "right": b.right, "top": b.top,
                         "res": float(src.res[0]), "crs": str(src.crs)}
    return out


def _to_common(xs, ys, src_crs, dst_crs):
    if src_crs == dst_crs:
        return np.asarray(xs, float), np.asarray(ys, float)
    from rasterio.warp import transform
    x, y = transform(src_crs, dst_crs, list(map(float, xs)), list(map(float, ys)))
    return np.asarray(x), np.asarray(y)


def tile_overlap_table(footprints, split_of_tile, common_crs=None):
    """Ground overlap between tile footprints (in one common CRS). split_of_tile may say 'mixed'."""
    common_crs = common_crs or next(iter(footprints.values()))["crs"]
    box = {}
    for t, f in footprints.items():
        x, y = _to_common([f["left"], f["right"], f["left"], f["right"]], [f["bottom"], f["bottom"], f["top"], f["top"]],
                          f["crs"], common_crs)
        box[t] = (x.min(), y.min(), x.max(), y.max())
    rows = []
    tiles = sorted(box)
    for i, a in enumerate(tiles):
        for b in tiles[i + 1:]:
            A, B = box[a], box[b]
            w, h = min(A[2], B[2]) - max(A[0], B[0]), min(A[3], B[3]) - max(A[1], B[1])
            if w > 0 and h > 0:
                rows.append({"tile_a": a, "split_a": split_of_tile.get(a), "tile_b": b, "split_b": split_of_tile.get(b),
                             "overlap_km2": w * h / 1e6, "overlap_pct_of_tile": 100 * w * h / ((A[2] - A[0]) * (A[3] - A[1])),
                             "cross_split": split_of_tile.get(a) != split_of_tile.get(b) or split_of_tile.get(a) == "mixed"})
    return pd.DataFrame(rows)


def spatial_leakage_exclusion(meta_df, footprints, buffer_m=2560.0, patch_size=256, common_crs=None):
    """
    Adds  exclude_overlap (bool)  and  overlaps_with (str: nearest held-out patch location).
    Works for tile splits AND block splits, across MGRS overlaps and across UTM zones:
    every patch position is placed in one common CRS; a train patch is dropped if any val/test patch
    lies within (patch width + buffer_m) in both x and y (i.e. the squares touch or are closer than the
    buffer); a val patch is dropped the same way with respect to test. Test is never cut.
    """
    from scipy.spatial import cKDTree
    common_crs = common_crs or next(iter(footprints.values()))["crs"]
    pos = meta_df[["tile", "row", "col", "split"]].drop_duplicates(["tile", "row", "col"]).reset_index(drop=True)
    if pos.groupby(["tile", "row", "col"]).size().max() > 1:
        raise ValueError("A location has two splits across dates - split must be by location.")
    cx = np.empty(len(pos)); cy = np.empty(len(pos)); side = np.empty(len(pos))
    for tile, idx in pos.groupby("tile").groups.items():
        f = footprints[tile]
        sub = pos.loc[idx]
        x = f["left"] + (sub["col"].to_numpy() + patch_size / 2) * f["res"]
        y = f["top"] - (sub["row"].to_numpy() + patch_size / 2) * f["res"]
        X, Y = _to_common(x, y, f["crs"], common_crs)
        cx[idx], cy[idx], side[idx] = X, Y, patch_size * f["res"]
    pos["exclude_overlap"] = False
    pos["overlaps_with"] = ""
    split = pos["split"].to_numpy()
    for s in ("train", "val"):
        held = np.isin(split, HELD_OUT[s])
        me = np.flatnonzero(split == s)
        if not held.any() or me.size == 0:
            continue
        tree = cKDTree(np.c_[cx[held], cy[held]])
        r = side.max() + buffer_m - 1e-6
        dist, j = tree.query(np.c_[cx[me], cy[me]], k=1, p=np.inf, distance_upper_bound=r)
        hit = np.isfinite(dist)
        pos.loc[me[hit], "exclude_overlap"] = True
        hidx = np.flatnonzero(held)
        pos.loc[me[hit], "overlaps_with"] = [f"{pos.at[hidx[k], 'tile']}:{pos.at[hidx[k], 'row']}:{pos.at[hidx[k], 'col']}"
                                              for k in j[hit]]
    return meta_df.merge(pos[["tile", "row", "col", "exclude_overlap", "overlaps_with"]], on=["tile", "row", "col"], how="left")


def compute_overlap_exclusion(meta_df, footprints, buffer_m=2560.0, patch_size=256):
    """Backward-compatible name."""
    return spatial_leakage_exclusion(meta_df, footprints, buffer_m, patch_size)


# ----------------------------------------------------------------------------------------
# Patch selection + shards
# ----------------------------------------------------------------------------------------
def select_cache_patches(meta_df, stats_df, out_csv, n_per_split, class_weights,
                         shard_size=250, min_valid_frac=0.7, seed=42, exclude_col=None):
    out_csv = Path(out_csv)
    if out_csv.exists():
        print(f"  selection already exists - loading {out_csv.name}")
        return pd.read_csv(out_csv)
    df = meta_df.merge(stats_df, on=["tile", "row", "col"], how="inner")
    df = df[df["valid_frac"] >= min_valid_frac].copy()
    if exclude_col is not None:
        before = df.groupby("split").size()
        df = df[~df[exclude_col]].copy()
        print("  overlap exclusion (patches kept / before):")
        for s in before.index:
            print(f"    {s:5s}: {int((df['split'] == s).sum()):6d} / {int(before[s]):6d}")
    frac_cols = [f"frac_{k}" for k in range(NUM_CLASSES)]
    w = np.asarray(class_weights, dtype=np.float64)
    rng = np.random.default_rng(seed)
    parts = []
    for split, n_target in n_per_split.items():
        d = df[df["split"] == split]
        if len(d) == 0:
            print(f"  WARNING: no candidates for split '{split}'")
            continue
        score = 1.0 + (d[frac_cols].to_numpy() * w).sum(axis=1) if split == "train" else np.ones(len(d))
        score = pd.Series(score, index=d.index)
        n_target = len(d) if n_target in (None, "all", -1) else int(n_target)
        groups = list(d.groupby(["tile", "date"]).groups.values())
        per_group = max(1, n_target // len(groups))
        chosen = []
        for gidx in groups:
            gidx = np.asarray(gidx)
            k = min(per_group, len(gidx))
            p = score.loc[gidx].to_numpy()
            chosen.extend(rng.choice(gidx, size=k, replace=False, p=p / p.sum()))
        remaining = n_target - len(chosen)
        if remaining > 0:
            rest = np.setdiff1d(d.index.to_numpy(), np.asarray(chosen))
            k = min(remaining, len(rest))
            if k > 0:
                p = score.loc[rest].to_numpy()
                chosen.extend(rng.choice(rest, size=k, replace=False, p=p / p.sum()))
        sel = d.loc[chosen].sample(frac=1.0, random_state=seed).reset_index(drop=True)
        sel["cache_split"] = split
        sel["shard"] = np.arange(len(sel)) // shard_size
        sel["shard_pos"] = np.arange(len(sel)) % shard_size
        parts.append(sel)
        print(f"  {split:5s}: {len(sel):6d} patches selected from {len(d):6d} candidates "
              f"({len(groups)} tile-date groups, {sel['shard'].max() + 1} shards)")
    res = pd.concat(parts, ignore_index=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_csv, index=False)
    return res


def build_shards(selection_df, patches_root, mask_npy_dir, cache_dir, patch_size=256, threads=16,
                 boa_offset=0.1, nodata_to_ignore=True):
    patches_root, mask_npy_dir, cache_dir = Path(patches_root), Path(mask_npy_dir), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    P = patch_size
    prep_meta = {"boa_offset": float(boa_offset), "nodata_to_ignore": bool(nodata_to_ignore),
                 "harmonized": True, "version": "v2"}

    def _load(path):
        a = np.load(patches_root / path)
        return harmonize_9ch(a, boa_offset).astype(np.float16)

    for split, d in selection_df.groupby("cache_split"):
        manifest_path = cache_dir / f"{split}_manifest.json"
        manifest = {"split": split, "shards": {}, "complete": False, **prep_meta}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("boa_offset") != prep_meta["boa_offset"]:
                raise ValueError(f"{manifest_path} was built with different preprocessing; "
                                 "use a new cache_dir.")
        n_shards = int(d["shard"].max()) + 1
        todo = [sid for sid in range(n_shards)
                if not ((s := manifest["shards"].get(str(sid)))
                        and (cache_dir / s["images"]).exists() and (cache_dir / s["masks"]).exists())]
        print(f"\n[{split}] {n_shards} shards total, {n_shards - len(todo)} done, {len(todo)} to build")
        if not todo:
            manifest["complete"] = True
            _atomic_json(manifest_path, manifest)
            continue
        masks = {t: np.load(mask_npy_dir / f"{t}_lulc7.npy", mmap_mode="r") for t in sorted(d["tile"].unique())}
        t_start = time.time()
        for j, sid in enumerate(todo, 1):
            g = d[d["shard"] == sid].sort_values("shard_pos")
            n = len(g)
            imgs = np.empty((n, 9, P, P), dtype=np.float16)
            msks = np.empty((n, P, P), dtype=np.uint8)
            with ThreadPoolExecutor(max_workers=threads) as ex:
                for i, arr in enumerate(ex.map(_load, g["path"].tolist())):
                    if arr.shape != (9, P, P):
                        raise ValueError(f"Bad patch shape {arr.shape}: {g.iloc[i]['path']}")
                    imgs[i] = arr
            for i, (t, r, c) in enumerate(zip(g["tile"], g["row"], g["col"])):
                m = np.array(masks[t][int(r):int(r) + P, int(c):int(c) + P])
                msks[i] = apply_nodata_to_mask(m, imgs[i]) if nodata_to_ignore else m
            img_name, msk_name = f"{split}_{sid:03d}_images.npy", f"{split}_{sid:03d}_masks.npy"
            _atomic_np_save(cache_dir / img_name, imgs)
            _atomic_np_save(cache_dir / msk_name, msks)
            manifest["shards"][str(sid)] = {"images": img_name, "masks": msk_name, "n": int(n)}
            _atomic_json(manifest_path, manifest)
            el = time.time() - t_start
            print(f"  shard {sid + 1:3d}/{n_shards} saved ({n}) | {el / 60:5.1f} min | "
                  f"ETA {el / j * (len(todo) - j) / 60:5.1f} min", flush=True)
        manifest["complete"] = len(manifest["shards"]) == n_shards
        _atomic_json(manifest_path, manifest)


def cache_status(cache_dir, splits=("train", "val", "test")):
    out = {}
    for s in splits:
        p = Path(cache_dir) / f"{s}_manifest.json"
        if not p.exists():
            out[s] = {"complete": False, "shards": 0, "patches": 0}
            continue
        m = json.loads(p.read_text())
        out[s] = {"complete": bool(m.get("complete")), "shards": len(m["shards"]),
                  "patches": int(sum(v["n"] for v in m["shards"].values()))}
    return out


def sync_cache_to_local(drive_cache_dir, local_cache_dir, splits=None):
    src, dst = Path(drive_cache_dir), Path(local_cache_dir)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.iterdir() if p.is_file() and not p.name.endswith(".tmp")
                   and (splits is None or p.name.split("_")[0] in splits or p.suffix == ".csv"))
    total = sum(p.stat().st_size for p in files)
    copied, t0 = 0, time.time()
    for p in files:
        q = dst / p.name
        if q.exists() and q.stat().st_size == p.stat().st_size and p.suffix != ".json":
            copied += p.stat().st_size
            continue
        tmp = dst / (p.name + ".tmp")
        shutil.copyfile(p, tmp)
        os.replace(tmp, q)
        copied += p.stat().st_size
        if p.suffix == ".npy" and p.name.endswith("images.npy"):
            print(f"  copied {p.name} ({copied / 1e9:.1f}/{total / 1e9:.1f} GB, {(time.time() - t0) / 60:.1f} min)")
    print(f"Local cache ready: {dst} ({total / 1e9:.2f} GB)")


# ----------------------------------------------------------------------------------------
# Train-only statistics
# ----------------------------------------------------------------------------------------
def norm_stats_from_cache(cache_dir, out_csv, split="train"):
    """Per-channel mean/std over VALID pixels of the TRAIN cache (float64 accumulation)."""
    m = json.loads((Path(cache_dir) / f"{split}_manifest.json").read_text())
    s1, s2, n = np.zeros(9), np.zeros(9), 0
    for sh in m["shards"].values():
        imgs = np.load(Path(cache_dir) / sh["images"], mmap_mode="r")
        for i in range(0, len(imgs), 25):
            x = np.asarray(imgs[i:i + 25], dtype=np.float64)
            v = valid_mask_9ch(x)
            px = x.transpose(1, 0, 2, 3)[:, v]
            s1 += px.sum(1)
            s2 += (px ** 2).sum(1)
            n += px.shape[1]
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0))
    df = pd.DataFrame({"channel": CHANNEL_NAMES, "mean": mean, "std": std})
    df.attrs["n_pixels"] = n
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df, n


def class_counts_from_cache(cache_dir, split="train"):
    m = json.loads((Path(cache_dir) / f"{split}_manifest.json").read_text())
    counts = np.zeros(256, np.int64)
    for sh in m["shards"].values():
        counts += np.bincount(np.load(Path(cache_dir) / sh["masks"], mmap_mode="r").ravel(), minlength=256)
    return counts[:NUM_CLASSES]


def class_weights_from_counts(counts, mode="median_frequency", max_weight=5.0, min_weight=0.0):
    f = counts / counts.sum()
    if mode == "median_frequency":
        w = np.median(f) / f
    elif mode == "sqrt_median_frequency":
        w = np.sqrt(np.median(f) / f)
    elif mode == "none":
        w = np.ones_like(f)
    else:
        raise ValueError(mode)
    return np.clip(w, min_weight, max_weight), f


def save_class_weights(path, weights, freqs, mode, max_weight, source):
    obj = {"method": mode, "source": source, "max_weight": max_weight,
           "frequencies": {str(i): float(x) for i, x in enumerate(freqs)},
           "training_weights": {str(i): float(x) for i, x in enumerate(weights)}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(path, obj)
    return obj
