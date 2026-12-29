"""
src/uncertainty/units.py   (Member 4)
=====================================
Spatial units on each tile's uncertainty grid.

  * unit_raster      : polygons (sub-basins, HydroBASINS catchments) -> int16 ids on a tile grid (-1 outside)
  * ownership_mask   : Sentinel-2 MGRS tiles overlap by ~10 km; every grid cell is counted by exactly ONE
                       tile (the tile whose centre is nearest), so nothing is counted twice
  * worldcover_counts: exact class counts of the 10 m ESA WorldCover 2021 labels per unit (the 2021 map
                       for the 2021 -> 2025 change), expressed in uncertainty-grid pixel equivalents
"""
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window

NUM_CLASSES = 7


def grid_of(tif):
    with rasterio.open(tif) as s:
        return {"crs": s.crs, "transform": s.transform, "height": s.height, "width": s.width,
                "res": abs(s.transform.a), "bounds": s.bounds}


def unit_raster(gdf, grid, id_col="unit_index"):
    g = gdf.to_crs(grid["crs"])
    shapes = [(geom, int(i)) for geom, i in zip(g.geometry, g[id_col]) if geom is not None and not geom.is_empty]
    return rasterize(shapes, out_shape=(grid["height"], grid["width"]), transform=grid["transform"], fill=-1,
                     dtype="int16", all_touched=False)


def tile_centre(grid):
    b = grid["bounds"]
    return (b.left + b.right) / 2, (b.bottom + b.top) / 2


def ownership_mask(grid, centres, me):
    """centres {tile: (x, y)} in the SAME CRS as grid. True where `me` is the nearest tile centre."""
    H, W, t = grid["height"], grid["width"], grid["transform"]
    xs = t.c + (np.arange(W) + 0.5) * t.a
    ys = t.f + (np.arange(H) + 0.5) * t.e
    X, Y = np.meshgrid(xs, ys)
    best = np.full((H, W), np.inf)
    own = np.zeros((H, W), bool)
    for k, (cx, cy) in centres.items():
        d = (X - cx) ** 2 + (Y - cy) ** 2
        if k == me:
            mine = d
        better = d < best
        best = np.where(better, d, best)
    own = mine <= best
    return own


def worldcover_counts(mask10_tif, unit30, own30, n_units, factor=3, hsg_index=2, band_rows=256):
    """Class counts (U, 7, 4) of the 10 m WorldCover-2021 labels, in 30 m pixel equivalents (= count / 9)."""
    out = np.zeros((n_units, NUM_CLASSES, 4), np.float64)
    Hc, Wc = unit30.shape
    with rasterio.open(mask10_tif) as s:
        for r0 in range(0, Hc, band_rows):
            r1 = min(Hc, r0 + band_rows)
            a = s.read(1, window=Window(0, r0 * factor, Wc * factor, (r1 - r0) * factor))
            a = a.reshape(r1 - r0, factor, Wc, factor).transpose(0, 2, 1, 3).reshape(r1 - r0, Wc, factor * factor)
            u = np.where(own30[r0:r1], unit30[r0:r1], -1)
            for k in range(NUM_CLASSES):
                n = (a == k).sum(-1)                               # (rows, Wc) fine pixels of class k
                ok = (u >= 0) & (n > 0)
                out[:, k, hsg_index] += np.bincount(u[ok], weights=n[ok], minlength=n_units)[:n_units]
    return out / (factor * factor)
