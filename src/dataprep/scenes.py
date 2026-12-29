"""
src/dataprep/scenes.py   (global toolkit)
========================================
Find the Sentinel-2 L2A tiles that cover an AOI and choose N low-cloud, season-spread dates on which
(almost) every tile is clear. Works for any region; replaces the hand-picked Pune date table.
"""
from collections import defaultdict

import numpy as np
import pandas as pd


def search_items(aoi_gdf, year, max_cloud=5.0, months=None, collection="sentinel-2-l2a"):
    import planetary_computer
    import pystac_client
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                    modifier=planetary_computer.sign_inplace)
    geom = aoi_gdf.geometry.iloc[0].__geo_interface__
    items = list(cat.search(collections=[collection], intersects=geom, datetime=f"{year}-01-01/{year}-12-31",
                            query={"eo:cloud_cover": {"lt": max_cloud}}).items())
    if months:
        items = [it for it in items if it.datetime.month in set(months)]
    return items


def items_table(items, aoi_gdf):
    """One row per (date, tile) with the lowest cloud, plus the share of the AOI the tile covers."""
    from shapely.geometry import shape
    import geopandas as gpd
    aoi = aoi_gdf.geometry.iloc[0]
    utm = aoi_gdf.estimate_utm_crs()
    aoi_area = gpd.GeoSeries([aoi], crs=4326).to_crs(utm).area.iloc[0]
    rows = []
    for it in items:
        g = shape(it.geometry)
        inter = gpd.GeoSeries([g.intersection(aoi)], crs=4326).to_crs(utm).area.iloc[0]
        rows.append({"id": it.id, "date": it.datetime.date().isoformat(), "month": it.datetime.month,
                     "tile": it.properties.get("s2:mgrs_tile"), "cloud_cover": it.properties.get("eo:cloud_cover"),
                     "processing_baseline": it.properties.get("s2:processing_baseline"),
                     "aoi_frac": inter / aoi_area, "geometry": g})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("cloud_cover").drop_duplicates(["date", "tile"]).reset_index(drop=True)


def choose_tiles(df, min_aoi_frac=0.03):
    """Tiles whose footprint covers at least min_aoi_frac of the AOI (MGRS tiles overlap, so small slivers are dropped)."""
    cov = df.groupby("tile")["aoi_frac"].max()
    keep = cov[cov >= min_aoi_frac].index.tolist()
    return sorted(keep), cov.sort_values(ascending=False)


def choose_dates(df, tiles, n_dates=6, min_tile_share=1.0):
    """
    Dates on which at least min_tile_share of the chosen tiles are clear, spread over the year:
    greedy pick that maximises (tiles clear, month distance to already chosen dates, low cloud).
    """
    d = df[df["tile"].isin(tiles)]
    per_date = d.groupby("date").agg(n_tiles=("tile", "nunique"), mean_cloud=("cloud_cover", "mean"),
                                     month=("month", "first")).reset_index()
    need = int(np.ceil(min_tile_share * len(tiles)))
    cand = per_date[per_date["n_tiles"] >= need].copy()
    if len(cand) < n_dates and min_tile_share > 0.5:
        return choose_dates(df, tiles, n_dates, min_tile_share - 0.125)
    chosen = []
    while len(chosen) < min(n_dates, len(cand)):
        best, best_s = None, -1e9
        for _, r in cand[~cand["date"].isin(chosen)].iterrows():
            if chosen:
                gaps = [min(abs(r["month"] - pd.Timestamp(c).month), 12 - abs(r["month"] - pd.Timestamp(c).month))
                        for c in chosen]
                spread = min(gaps)
            else:
                spread = 6
            s = 10 * r["n_tiles"] + 3 * spread - r["mean_cloud"]
            if s > best_s:
                best, best_s = r["date"], s
        chosen.append(best)
    return sorted(chosen), per_date


def selection_table(df, tiles, dates):
    sel = df[df["tile"].isin(tiles) & df["date"].isin(dates)].copy()
    return sel.drop(columns=["geometry"]).sort_values(["date", "tile"]).reset_index(drop=True)
