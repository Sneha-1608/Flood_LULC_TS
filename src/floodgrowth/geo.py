"""
src/floodgrowth/geo.py   (LULC5 - flood risk + future construction)
====================================================================
Analysis grid and raster I/O.

All layers of LULC5 live on ONE grid: the region AOI in its own UTM zone (Pune: 43N), 30 m pixels, origin
snapped to multiples of 30 m (so it nests exactly inside the 10 m Sentinel-2 grid: 3 x 3 pixels).
Every array is (rows, cols); `grid.mask` is True inside the district polygon.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GDAL_ENV = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "5", "GDAL_HTTP_RETRY_DELAY": "2",
            "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF,.tiff,.vrt"}
for _k, _v in GDAL_ENV.items():
    os.environ.setdefault(_k, _v)
os.environ.setdefault("GDAL_CACHEMAX", "512")     # env var only: rasterio.Env() needs an int for this key


@dataclass
class Grid:
    crs: str
    transform: tuple            # affine as 6-tuple (a, b, c, d, e, f)
    width: int
    height: int
    res: float
    mask: np.ndarray = None

    @property
    def affine(self):
        from affine import Affine
        return Affine(*self.transform)

    @property
    def bounds(self):
        a, _, c, _, e, f = self.transform
        return c, f + e * self.height, c + a * self.width, f      # left, bottom, right, top

    def scaled(self, factor):
        """Finer grid (factor 3 -> 10 m) covering the same area."""
        a, b, c, d, e, f = self.transform
        return Grid(self.crs, (a / factor, b, c, d, e / factor, f), self.width * factor, self.height * factor,
                    self.res / factor)

    def pixel_area_km2(self):
        return self.res * self.res / 1e6

    def to_json(self, path):
        Path(path).write_text(json.dumps({"crs": self.crs, "transform": list(self.transform), "width": self.width,
                                          "height": self.height, "res": self.res}))

    @classmethod
    def from_json(cls, path, mask_path=None):
        d = json.loads(Path(path).read_text())
        g = cls(d["crs"], tuple(d["transform"]), d["width"], d["height"], d["res"])
        if mask_path and Path(mask_path).exists():
            g.mask = np.load(mask_path)
        return g


def make_grid(boundary_geojson, crs=None, res=30.0, buffer_m=0.0):
    """crs=None -> UTM zone of the AOI centroid (works anywhere)."""
    import geopandas as gpd
    from rasterio.features import geometry_mask
    gdf = gpd.read_file(boundary_geojson) if not hasattr(boundary_geojson, "geometry") else boundary_geojson
    if crs is None:
        from src.common.region import utm_epsg
        c = gdf.to_crs(4326).geometry.union_all().centroid if hasattr(gdf.geometry, "union_all") else gdf.to_crs(4326).unary_union.centroid
        crs = utm_epsg(c.x, c.y)
    gdf = gdf.to_crs(crs)
    geom = gdf.geometry.union_all() if hasattr(gdf.geometry, "union_all") else gdf.geometry.unary_union
    if buffer_m:
        geom = geom.buffer(buffer_m)
    l, b, r, t = geom.bounds
    l, b = np.floor(l / res) * res, np.floor(b / res) * res
    r, t = np.ceil(r / res) * res, np.ceil(t / res) * res
    w, h = int(round((r - l) / res)), int(round((t - b) / res))
    g = Grid(crs, (res, 0.0, l, 0.0, -res, t), w, h, res)
    g.mask = ~geometry_mask([geom.__geo_interface__], out_shape=(h, w), transform=g.affine)
    return g, geom


def save_tif(path, arr, grid, nodata=None, dtype=None, tags=None, colormap=None):
    import rasterio
    arr = np.asarray(arr)
    dtype = dtype or arr.dtype
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    count = 1 if arr.ndim == 2 else arr.shape[0]
    with rasterio.open(path, "w", driver="GTiff", height=grid.height, width=grid.width, count=count, dtype=dtype,
                       crs=grid.crs, transform=grid.affine, nodata=nodata, compress="deflate", tiled=True,
                       blockxsize=512, blockysize=512) as dst:
        dst.write(arr.astype(dtype)[None] if arr.ndim == 2 else arr.astype(dtype))
        if tags:
            dst.update_tags(**{k: str(v) for k, v in tags.items()})
        if colormap:
            dst.write_colormap(1, colormap)
    return path


def read_tif(path):
    import rasterio
    with rasterio.open(path) as s:
        return s.read(1)


def warp_into(src_href, dst_array, grid, resampling="nearest", src_nodata=None, dst_nodata=None, band=1,
              only_fill_nodata=True):
    """Reproject one raster (local path or signed URL) into dst_array (in place, mosaicking)."""
    import rasterio
    from rasterio.warp import reproject, Resampling
    tmp = np.full(dst_array.shape, dst_nodata if dst_nodata is not None else 0, dtype=dst_array.dtype)
    with rasterio.Env(**GDAL_ENV), rasterio.open(src_href) as src:
        reproject(source=rasterio.band(src, band), destination=tmp, src_transform=src.transform, src_crs=src.crs,
                  src_nodata=src_nodata if src_nodata is not None else src.nodata, dst_transform=grid.affine,
                  dst_crs=grid.crs, dst_nodata=dst_nodata, resampling=getattr(Resampling, resampling))
    ok = tmp != dst_nodata if dst_nodata is not None else np.ones(tmp.shape, bool)
    if only_fill_nodata and dst_nodata is not None:
        ok &= dst_array == dst_nodata
    dst_array[ok] = tmp[ok]
    return dst_array


def block_reduce_mean(a, f):
    """(H*f, W*f) -> (H, W) mean over f x f blocks."""
    H, W = a.shape[0] // f, a.shape[1] // f
    return a[:H * f, :W * f].reshape(H, f, W, f).mean(axis=(1, 3))


def stac_items(collection, bbox_wgs84, datetime=None, query=None, limit=None):
    import planetary_computer
    import pystac_client
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                    modifier=planetary_computer.sign_inplace)
    s = cat.search(collections=[collection], bbox=list(bbox_wgs84), datetime=datetime, query=query, max_items=limit)
    return list(s.items())


def grid_bbox_wgs84(grid, pad_deg=0.02):
    from rasterio.warp import transform_bounds
    l, b, r, t = transform_bounds(grid.crs, "EPSG:4326", *grid.bounds)
    return (l - pad_deg, b - pad_deg, r + pad_deg, t + pad_deg)


def to_wgs84_png(arr, grid, out_png, cmap=None, vmin=None, vmax=None, max_width=1800, categorical_colors=None,
                 nodata=None, alpha=0.85):
    """Reproject a grid array to EPSG:4326 and save a transparent PNG + its lat/lon bounds (for web maps)."""
    import rasterio
    from rasterio.warp import calculate_default_transform, reproject, Resampling
    from PIL import Image
    l, b, r, t = grid.bounds
    dst_t, w, h = calculate_default_transform(grid.crs, "EPSG:4326", grid.width, grid.height, l, b, r, t)
    scale = max(1.0, w / max_width)
    w2, h2 = int(w / scale), int(h / scale)
    dst_t = dst_t * dst_t.scale(w / w2, h / h2)
    src = np.asarray(arr, np.float32).copy()
    if nodata is not None:
        src[arr == nodata] = np.nan
    if grid.mask is not None:
        src[~grid.mask] = np.nan
    dst = np.full((h2, w2), np.nan, np.float32)
    reproject(src, dst, src_transform=grid.affine, src_crs=grid.crs, dst_transform=dst_t, dst_crs="EPSG:4326",
              resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
    rgba = np.zeros((h2, w2, 4), np.uint8)
    ok = np.isfinite(dst)
    if categorical_colors is not None:
        for k, col in categorical_colors.items():
            m = ok & (dst == k)
            c = tuple(int(col.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
            rgba[m, :3] = c
            rgba[m, 3] = int(255 * alpha)
    else:
        import matplotlib
        cm = matplotlib.colormaps[cmap or "viridis"]
        lo = np.nanmin(dst) if vmin is None else vmin
        hi = np.nanmax(dst) if vmax is None else vmax
        z = np.clip((dst - lo) / max(hi - lo, 1e-9), 0, 1)
        col = (cm(np.nan_to_num(z)) * 255).astype(np.uint8)
        rgba[ok] = col[ok]
        rgba[ok, 3] = int(255 * alpha)
    Image.fromarray(rgba, "RGBA").save(out_png)
    west, north = dst_t.c, dst_t.f
    east, south = west + dst_t.a * w2, north + dst_t.e * h2
    return {"png": str(out_png), "bounds": [[south, west], [north, east]]}
