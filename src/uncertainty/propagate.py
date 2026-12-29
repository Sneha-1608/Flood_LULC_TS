"""
src/uncertainty/propagate.py   (Member 4 - M4)
==============================================
Monte-Carlo pool: S spatially-correlated land-cover maps per tile -> pixel counts per
(unit, class, soil group), summed over tiles (each grid cell counted by one tile only).

    pool_<layer>.npy  : (S, U, 7, 4) int64   one entry per sampled map
    point_<layer>.npy : (U, 7, 4)            arg-max of the calibrated probabilities (point estimate)
    dates_<layer>.npy : (n_dates, U, 7, 4)   per-date arg-max maps (date-ensemble comparison)
    wc2021_<layer>.npy: (U, 7, 4)            ESA WorldCover 2021 labels (2021 -> 2025 change)
All resumable per tile; seeds are fixed per (experiment seed, tile, sample).
"""
import json
import time
from pathlib import Path

import numpy as np
import rasterio

from src.uncertainty.units import grid_of, unit_raster, tile_centre, ownership_mask, worldcover_counts
from src.uncertainty.runoff_engine import counts_from_maps

NUM_CLASSES = 7


def prepare_units(prob_tifs, layers, cache_dir, mask_dir=None):
    """prob_tifs {tile: probs_<tile>.tif}; layers {name: GeoDataFrame with 'unit_index'}.
    Saves per tile: unit rasters, ownership mask; returns dict tile -> npz path. Also WorldCover counts."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    grids = {t: grid_of(p) for t, p in prob_tifs.items()}
    crs0 = next(iter(grids.values()))["crs"]
    for t, g in grids.items():
        if g["crs"] != crs0:
            raise ValueError("All tiles must share one CRS (one UTM zone) for the ownership rule.")
    centres = {t: tile_centre(g) for t, g in grids.items()}
    out = {}
    for t, g in grids.items():
        f = cache_dir / f"units_{t}.npz"
        if not f.exists():
            own = ownership_mask(g, centres, t)
            arrs = {f"unit_{n}": np.where(own, unit_raster(gdf, g), -1).astype(np.int16) for n, gdf in layers.items()}
            np.savez_compressed(f, own=own, **arrs)
        out[t] = f
    if mask_dir:
        for n, gdf in layers.items():
            wf = cache_dir / f"wc2021_{n}.npy"
            if wf.exists():
                continue
            tot = np.zeros((len(gdf), NUM_CLASSES, 4))
            for t, g in grids.items():
                mt = Path(mask_dir) / f"{t}_lulc7.tif"
                if not mt.exists():
                    print(f"  WorldCover mask missing for {t} - skipped"); continue
                with np.load(out[t]) as z:
                    tot += worldcover_counts(mt, z[f"unit_{n}"], z["own"], len(gdf))
            np.save(wf, tot)
    return out


def point_and_date_counts(prob_tifs, unit_npz, layers_n, out_dir, hsg_default=2):
    """Arg-max (point) counts and per-date arg-max counts per layer."""
    out_dir = Path(out_dir)
    res = {}
    for n, U in layers_n.items():
        pf, df = out_dir / f"point_{n}.npy", out_dir / f"dates_{n}.npz"
        if pf.exists() and df.exists():
            continue
        point = np.zeros((U, NUM_CLASSES, 4))
        per_date = {}
        for t, p in prob_tifs.items():
            with np.load(unit_npz[t]) as z:
                um = z[f"unit_{n}"]
            with rasterio.open(p) as s:
                q = s.read()
            cls = np.where(q[0] == 255, 255, q.argmax(0)).astype(np.uint8)
            point += counts_from_maps(cls, um, U, hsg_default=hsg_default)
            for a in sorted(Path(p).parent.glob(f"argmax_*_{t}.tif")):
                d = a.stem.split("_")[1]
                with rasterio.open(a) as s:
                    per_date.setdefault(d, np.zeros((U, NUM_CLASSES, 4)))
                    per_date[d] += counts_from_maps(s.read(1), um, U, hsg_default=hsg_default)
        np.save(pf, point)
        np.savez_compressed(df, **per_date)
        res[n] = (point, per_date)
    return res


def sample_pool(prob_tifs, unit_npz, layers_n, L_m, n_samples, seed, out_dir, hsg_default=2, device=None,
                tag=None, verbose=True):
    """Draw n_samples maps per tile on the GPU (torch) and store counts per layer."""
    import torch
    from src.uncertainty.sample_maps import TorchSampler
    out_dir = Path(out_dir)
    tag = tag or f"L{int(L_m)}"
    pdir = out_dir / f"pool_{tag}"
    pdir.mkdir(parents=True, exist_ok=True)
    meta = {"L_m": L_m, "n_samples": n_samples, "seed": seed, "tiles": sorted(prob_tifs), "hsg_default": hsg_default}
    mf = pdir / "meta.json"
    if mf.exists() and json.loads(mf.read_text()) != meta:
        raise ValueError(f"{pdir} was made with other settings - use another tag or delete it.")
    mf.write_text(json.dumps(meta))
    t0 = time.time()
    for ti, (t, p) in enumerate(sorted(prob_tifs.items())):
        tf = pdir / f"{t}.npz"
        if tf.exists():
            continue
        with rasterio.open(p) as s:
            q = s.read()
            res_m = abs(s.transform.a)
        smp = TorchSampler(q, device)
        dev = smp.device
        with np.load(unit_npz[t]) as z:
            umaps = {n: torch.from_numpy(z[f"unit_{n}"].astype(np.int64)).to(dev) for n in layers_n}
        cnt = {n: np.zeros((n_samples, U, NUM_CLASSES, 4), np.int64) for n, U in layers_n.items()}
        gen = torch.Generator(device=dev)
        for s_ in range(n_samples):
            gen.manual_seed(int(seed) * 1_000_003 + ti * 100_003 + s_)
            m = smp.sample(L_m, res_m, gen)
            for n, U in layers_n.items():
                cnt[n][s_] = smp.counts(m, umaps[n], U, hsg_default=hsg_default).cpu().numpy()
            if verbose and (s_ + 1) % 50 == 0:
                print(f"    {tag} {t}: {s_ + 1}/{n_samples} maps ({(time.time() - t0) / 60:.1f} min)", flush=True)
        np.savez_compressed(pdir / f"{t}.tmp.npz", **cnt)
        (pdir / f"{t}.tmp.npz").replace(tf)
        del smp
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if verbose:
            print(f"  {tag}: tile {t} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    pools = {}
    for n, U in layers_n.items():
        tot = np.zeros((n_samples, U, NUM_CLASSES, 4), np.int64)
        for t in prob_tifs:
            with np.load(pdir / f"{t}.npz") as z:
                tot += z[n]
        np.save(out_dir / f"pool_{tag}_{n}.npy", tot)
        pools[n] = tot
    return pools
