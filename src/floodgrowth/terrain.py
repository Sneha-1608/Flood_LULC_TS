"""
src/floodgrowth/terrain.py   (LULC5)
====================================
Flood-prone terrain from the Copernicus 30 m DEM.

HAND (Height Above Nearest Drainage, Renno et al. 2008; Nobre et al. 2011) is the vertical
distance from a pixel to the stream cell it drains into. Low HAND = land that rivers reach first
when they overflow. Classes used here (configurable):
    very high  HAND <  2 m      high  2-5 m      moderate  5-10 m      low  > 10 m
Streams = cells whose upstream area exceeds `stream_area_km2` (default 5 km2).
"""
import heapq
import numpy as np
from scipy import ndimage

HAND_BREAKS = (2.0, 5.0, 10.0)          # -> classes 3 (very high), 2 (high), 1 (moderate), 0 (low)
HAZARD_NAMES = ["Low (>10 m)", "Moderate (5-10 m)", "High (2-5 m)", "Very high (<2 m)"]
HAZARD_COLORS = ["#f7f7f7", "#fdd49e", "#fc8d59", "#b30000"]


def slope_deg(dem, res):
    gy, gx = np.gradient(dem.astype(np.float64), res)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)


def hand_and_streams(dem, grid, stream_area_km2=5.0, tmp_tif="/content/_dem_for_pysheds.tif"):
    """Returns (hand float32 m, streams bool, upstream_area_km2 float32) with pysheds."""
    from pathlib import Path
    from src.floodgrowth.geo import save_tif
    from pysheds.grid import Grid as PGrid
    Path(tmp_tif).parent.mkdir(parents=True, exist_ok=True)
    save_tif(tmp_tif, dem.astype(np.float32), grid, nodata=-9999.0)
    pg = PGrid.from_raster(tmp_tif)
    d = pg.read_raster(tmp_tif)
    d = pg.fill_pits(d)
    d = pg.fill_depressions(d)
    d = pg.resolve_flats(d)
    dirmap = (64, 128, 1, 2, 4, 8, 16, 32)
    fdir = pg.flowdir(d, dirmap=dirmap)
    acc = pg.accumulation(fdir, dirmap=dirmap)
    up_km2 = np.asarray(acc, np.float32) * grid.pixel_area_km2()
    streams = up_km2 >= stream_area_km2
    hand = pg.compute_hand(fdir, pg.read_raster(tmp_tif), streams, dirmap=dirmap)
    hand = np.asarray(hand, np.float32)
    hand[~np.isfinite(hand)] = np.nanmax(hand[np.isfinite(hand)]) if np.isfinite(hand).any() else 999.0
    return np.maximum(hand, 0), streams, up_km2


def hazard_class(hand, breaks=HAND_BREAKS):
    h = np.asarray(hand)
    out = np.zeros(h.shape, np.uint8)
    out[h < breaks[2]] = 1
    out[h < breaks[1]] = 2
    out[h < breaks[0]] = 3
    return out


def distance_to(mask_bool, res):
    """Euclidean distance (m) to the nearest True pixel (large value if none)."""
    if not mask_bool.any():
        return np.full(mask_bool.shape, 1e6, np.float32)
    return (ndimage.distance_transform_edt(~mask_bool) * res).astype(np.float32)


def distance_to_point(grid, x, y):
    a, _, c, _, e, f = grid.transform
    cols = c + a * (np.arange(grid.width) + 0.5)
    rows = f + e * (np.arange(grid.height) + 0.5)
    return np.hypot(cols[None, :] - x, rows[:, None] - y).astype(np.float32)


def hand_fallback(dem, water_mask):
    """
    Approximation used only if pysheds is unavailable: elevation above the Euclidean-nearest
    surface-water pixel (JRC/IO water as the drainage network). Flagged in the outputs.
    """
    idx = ndimage.distance_transform_edt(~water_mask, return_distances=False, return_indices=True)
    return np.maximum(dem - dem[tuple(idx)], 0).astype(np.float32)


def _jit(f):
    try:
        from numba import njit
        return njit(cache=False)(f)
    except ImportError:                      # pure-python fallback (only practical for small grids/tests)
        return f


@_jit
def _pf_fill(dem, eps):
    """Priority-flood with epsilon (Barnes et al. 2014): every cell gets a strictly-downhill path to the edge."""
    H, W = dem.shape
    filled = dem.copy()
    closed = np.zeros((H, W), np.bool_)
    heap = [(filled[0, 0], np.int64(0))]
    heap.pop()
    for r in range(H):
        for c in range(W):
            if r == 0 or c == 0 or r == H - 1 or c == W - 1:
                closed[r, c] = True
                heapq.heappush(heap, (filled[r, c], np.int64(r * W + c)))
    dr = (-1, -1, -1, 0, 0, 1, 1, 1)
    dc = (-1, 0, 1, -1, 1, -1, 0, 1)
    while len(heap) > 0:
        e, i = heapq.heappop(heap)
        r, c = i // W, i % W
        for k in range(8):
            rr, cc = r + dr[k], c + dc[k]
            if rr < 0 or cc < 0 or rr >= H or cc >= W or closed[rr, cc]:
                continue
            closed[rr, cc] = True
            if filled[rr, cc] <= e:
                filled[rr, cc] = e + eps
            heapq.heappush(heap, (filled[rr, cc], np.int64(rr * W + cc)))
    return filled


@_jit
def _d8_receivers(filled):
    """Steepest-descent receiver (flat index) of every cell; -1 on the grid edge (outlets)."""
    H, W = filled.shape
    rec = np.full(H * W, -1, np.int64)
    dr = (-1, -1, -1, 0, 0, 1, 1, 1)
    dc = (-1, 0, 1, -1, 1, -1, 0, 1)
    for r in range(1, H - 1):
        for c in range(1, W - 1):
            best, bi = 0.0, -1
            for k in range(8):
                rr, cc = r + dr[k], c + dc[k]
                d = 1.4142135623730951 if (dr[k] != 0 and dc[k] != 0) else 1.0
                s = (filled[r, c] - filled[rr, cc]) / d
                if s > best:
                    best, bi = s, rr * W + cc
            rec[r * W + c] = bi
    return rec


@_jit
def _accumulate_and_drain(order, rec, dem_flat, stream_cells):
    """order = cells sorted by filled elevation (ascending). Returns (upstream cell count, drainage elevation)."""
    n = order.size
    acc = np.ones(n, np.float64)
    for j in range(n - 1, -1, -1):               # upstream -> downstream
        i = order[j]
        if rec[i] >= 0:
            acc[rec[i]] += acc[i]
    stream = acc >= stream_cells
    drain = np.empty(n, np.float64)
    for j in range(n):                           # downstream -> upstream
        i = order[j]
        if stream[i] or rec[i] < 0:
            drain[i] = dem_flat[i]
        else:
            drain[i] = drain[rec[i]]
    return acc, drain


def hand_d8(dem, pixel_km2, stream_area_km2=5.0, eps=1e-5):
    """HAND without pysheds (numba): priority-flood fill -> D8 receivers -> flow accumulation -> streams
    (upstream area >= stream_area_km2) -> HAND = elevation - elevation of the stream cell each pixel drains to.
    Returns (hand float32 m, streams bool, upstream_area_km2 float32)."""
    d = np.asarray(dem, np.float64).copy()
    bad = ~np.isfinite(d)
    if bad.any():
        d[bad] = np.nanmin(d)
    filled = _pf_fill(d, eps)
    rec = _d8_receivers(filled)
    order = np.argsort(filled.ravel(), kind="stable").astype(np.int64)
    acc, drain = _accumulate_and_drain(order, rec, d.ravel(), float(stream_area_km2 / pixel_km2))
    H, W = d.shape
    up_km2 = (acc * pixel_km2).astype(np.float32).reshape(H, W)
    streams = up_km2 >= stream_area_km2
    hand = np.maximum(d.ravel() - drain, 0).astype(np.float32).reshape(H, W)
    return hand, streams, up_km2


