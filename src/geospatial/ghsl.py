"""
src/geospatial/ghsl.py   (Member 3 - v3, audit C4)
==================================================
INDEPENDENT reference for the built-up fraction: GHS-BUILT-S R2023A, epoch 2018, 10 m
(European Commission JRC; derived from a Sentinel-2 composite, independent of ESA WorldCover).
Value = built-up surface in m2 per 10 m cell (0..100) -> per cent of the cell.

Data: public AWS bucket s3://jrc-ghsl/ghs-built-s (eu-central-1, no sign-in). The 10 m tiles are found
by listing the bucket (the exact folder names are discovered at run time and printed), only the tiles that
overlap our Sentinel-2 tiles are read (HTTP range requests, nothing large is downloaded), and they are
re-projected (area average) onto each Sentinel-2 tile grid:

    data/cache/ghsl_2018_10m/<TILE>_ghsl2018_builtpct.npy   uint8 0..100, 255 = no data

Caveats to state in the paper: GHSL measures BUILDING surface (roads are not built-up surface), and
it is for 2018 while our images are 2025, so it is an independent check, not ground truth.
"""
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

BUCKET_URL = "https://jrc-ghsl.s3.eu-central-1.amazonaws.com"
ROOT_PREFIX = "ghs-built-s/"
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.zip",
                GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="3", VSI_CACHE="TRUE", GDAL_HTTP_MULTIRANGE="YES")


def _s3_list(prefix, delimiter="/", max_pages=200):
    import requests
    keys, prefixes, token = [], [], None
    for _ in range(max_pages):
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if delimiter:
            params["delimiter"] = delimiter
        if token:
            params["continuation-token"] = token
        r = requests.get(BUCKET_URL + "/", params=params, timeout=60)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        ns = {"s": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {}
        q = (lambda p: "s:" + p) if ns else (lambda p: p)
        keys += [e.findtext(q("Key"), namespaces=ns) for e in root.findall(q("Contents"), ns)]
        prefixes += [e.findtext(q("Prefix"), namespaces=ns) for e in root.findall(q("CommonPrefixes"), ns)]
        if root.findtext(q("IsTruncated"), namespaces=ns) != "true":
            break
        token = root.findtext(q("NextContinuationToken"), namespaces=ns)
    return keys, prefixes


def _relevant(name):
    """Keep folders/files that can contain the 2018, 10 m, total (not NRES) built-up surface."""
    m = re.search(r"E(\d{4})", name)
    if m and m.group(1) != "2018":
        return False
    if re.search(r"_(100|1000|3ss|30ss)(?=[_/.]|$)", name):
        return False
    return "NRES" not in name.upper()


def find_10m_2018_keys(max_depth=7, verbose=True):
    """Breadth-first walk of the bucket, pruned to 2018 / 10 m. Returns list of .tif (or .zip) keys."""
    frontier, found = [ROOT_PREFIX], []
    for depth in range(max_depth):
        nxt = []
        for p in frontier:
            keys, subs = _s3_list(p)
            found += [k for k in keys if re.search(r"\.(tif|zip)$", k, re.I) and _relevant(k.rsplit("/", 1)[-1])
                      and ("E2018" in k or "/2018/" in k)]
            nxt += [s for s in subs if _relevant(s.rstrip("/").rsplit("/", 1)[-1])]
        if verbose:
            print(f"  [GHSL] depth {depth}: {len(nxt)} folders to visit, {len(found)} candidate files", flush=True)
        if found and not nxt:
            break
        frontier = nxt
        if not frontier:
            break
    tifs = [k for k in found if k.lower().endswith(".tif")]
    return tifs or found


def _gdal_path(key):
    url = f"{BUCKET_URL}/{key}"
    if key.lower().endswith(".zip"):
        inner = key.rsplit("/", 1)[-1][:-4] + ".tif"
        return f"/vsizip//vsicurl/{url}/{inner}"
    return f"/vsicurl/{url}"


def tiles_for_footprints(keys, footprints, verbose=True):
    """keys: candidate GHSL tiles; footprints: list of (crs, bounds) of our Sentinel-2 tiles.
    Uses the R<row>_C<col> naming to open only a few headers; falls back to opening every header."""
    import rasterio
    from rasterio.warp import transform_bounds
    rc = {k: tuple(map(int, m.groups())) for k in keys if (m := re.search(r"_R(\d+)_C(\d+)", k))}
    with rasterio.Env(**GDAL_ENV):
        def bounds_of(k):
            with rasterio.open(_gdal_path(k)) as s:
                return s.crs, s.bounds
        if rc:
            k0 = next(iter(rc))
            crs, b = bounds_of(k0)
            r0, c0 = rc[k0]
            w, h = b.right - b.left, b.top - b.bottom
            x0, y0 = b.left - (c0 - 1) * w, b.top + (r0 - 1) * h
            want = set()
            for fcrs, fb in footprints:
                l, bo, r, t = transform_bounds(fcrs, crs, *fb, densify_pts=21)
                for c in range(int((l - x0) // w) + 1, int((r - x0) // w) + 2):
                    for rr in range(int((y0 - t) // h) + 1, int((y0 - bo) // h) + 2):
                        want.add((rr, c))
            chosen = [k for k, v in rc.items() if v in want]
        else:
            if verbose:
                print(f"  [GHSL] no R/C names - opening {len(keys)} headers (slow)")
            chosen = []
            for k in keys:
                crs, b = bounds_of(k)
                for fcrs, fb in footprints:
                    l, bo, r, t = transform_bounds(fcrs, crs, *fb, densify_pts=21)
                    if l < b.right and r > b.left and bo < b.top and t > b.bottom:
                        chosen.append(k)
                        break
    if verbose:
        print(f"  [GHSL] tiles overlapping our area: {[k.rsplit('/', 1)[-1] for k in chosen]}")
    return chosen


def ghsl_on_grid(keys, ref_tif, out_npy, strip_rows=1024, verbose=True):
    """Area-average GHSL built-up surface (m2 per 10 m cell = %) onto the grid of ref_tif -> uint8 npy."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import Window
    out_npy = Path(out_npy)
    if out_npy.exists():
        return out_npy
    with rasterio.open(ref_tif) as ref:
        H, W, crs, tr = ref.height, ref.width, ref.crs, ref.transform
    out = np.full((H, W), 255, np.uint8)
    t0 = time.time()
    with rasterio.Env(**GDAL_ENV):
        for k in keys:
            with rasterio.open(_gdal_path(k)) as src:
                nod = src.nodata if src.nodata is not None else 65535
                with WarpedVRT(src, crs=crs, transform=tr, width=W, height=H, resampling=Resampling.average,
                               src_nodata=nod, nodata=nod) as vrt:
                    for r0 in range(0, H, strip_rows):
                        h = min(strip_rows, H - r0)
                        a = vrt.read(1, window=Window(0, r0, W, h)).astype(np.float32)
                        ok = (a != nod) & (a >= 0) & (a <= 100)
                        blk = out[r0:r0 + h]
                        blk[ok] = np.rint(a[ok]).astype(np.uint8)
                        if verbose and (r0 // strip_rows) % 4 == 0:
                            print(f"    {Path(ref_tif).stem}: rows {r0 + h}/{H} ({time.time() - t0:.0f}s)", flush=True)
    tmp = out_npy.with_name(out_npy.name + ".tmp.npy")
    np.save(tmp, out)
    tmp.replace(out_npy)
    if verbose:
        v = out[out != 255]
        print(f"  [GHSL] {out_npy.name}: {v.size / out.size * 100:.1f}% covered, mean built-up {v.mean():.2f}%")
    return out_npy


def prepare_ghsl_for_tiles(tiles, masks_dir, out_dir, verbose=True):
    """Full pipeline for the given Sentinel-2 tiles (uses <masks_dir>/<tile>_lulc7.tif as the grid)."""
    import rasterio
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tiles if not (out_dir / f"{t}_ghsl2018_builtpct.npy").exists()]
    if not todo:
        return out_dir
    keys = find_10m_2018_keys(verbose=verbose)
    if not keys:
        raise RuntimeError("No GHS-BUILT-S 2018 10 m files found in the bucket listing.")
    if verbose:
        print(f"  [GHSL] {len(keys)} files, e.g. {keys[0]}")
    fps = []
    for t in todo:
        with rasterio.open(Path(masks_dir) / f"{t}_lulc7.tif") as s:
            fps.append((s.crs, s.bounds))
    chosen = tiles_for_footprints(keys, fps, verbose=verbose)
    if not chosen:
        raise RuntimeError("No GHSL tile overlaps the Sentinel-2 tiles.")
    for t in todo:
        ghsl_on_grid(chosen, Path(masks_dir) / f"{t}_lulc7.tif", out_dir / f"{t}_ghsl2018_builtpct.npy", verbose=verbose)
    return out_dir
