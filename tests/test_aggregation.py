"""Class areas per sub-basin must sum to 100 % (plan Day 1-2)."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

GROUPS = ["built_up_pct", "vegetation_pct", "water_pct", "other_pct"]


def test_synthetic_subbasins_sum_to_100(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box
    from rasterio.transform import from_origin
    sa = pytest.importorskip("src.geospatial.subbasin_aggregation")
    rng = np.random.default_rng(0)
    a = rng.integers(0, 7, (200, 200)).astype(np.uint8); a[:20, :20] = 255
    tif = tmp_path / "lulc.tif"
    with rasterio.open(tif, "w", driver="GTiff", height=200, width=200, count=1, dtype="uint8", nodata=255,
                       crs="EPSG:32643", transform=from_origin(400000, 2000000, 10, 10)) as d:
        d.write(a, 1)
    g = gpd.GeoDataFrame({"subbasin_id": ["A", "B"]},
                         geometry=[box(400000, 1998000, 401000, 2000000), box(401000, 1998000, 402000, 2000000)],
                         crs="EPSG:32643")
    gp = tmp_path / "sb.gpkg"; g.to_file(gp, layer="subbasins", driver="GPKG")
    root = Path(__file__).resolve().parents[1]
    yml = next(p for p in [root / "configs/lulc_to_hydro_params.yaml"] if p.exists())
    df = sa.aggregate_subbasins(tif, gp, yml, layer="subbasins", hsg="C")
    assert np.allclose(df[GROUPS].sum(1), 100.0, atol=1e-3)
    pc = [c for c in df.columns if c.startswith("pct_")]
    assert np.allclose(df[pc].sum(1), 100.0, atol=1e-3)


def test_project_tables_sum_to_100():
    root = Path(__file__).resolve().parents[1]
    tabs = [p for p in root.glob("subbasin_tables/**/*.csv")]
    if not tabs:
        pytest.skip("no sub-basin tables in this checkout")
    for p in tabs:
        df = pd.read_csv(p)
        if set(GROUPS) <= set(df.columns):
            assert np.allclose(df[GROUPS].sum(1), 100.0, atol=0.05), p.name
