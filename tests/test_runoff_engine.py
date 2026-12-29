import numpy as np
import pytest
from src.uncertainty.runoff_engine import (scs_runoff_mm, amc_adjust, RunoffEngine, counts_from_maps, urbanise_counts,
                                           class_pair_variance, q_lookup, override_hsg)

CN = np.array([[100, 100, 100, 100], [36, 60, 73, 79], [35, 56, 70, 77], [49, 69, 79, 84],
               [67, 78, 85, 89], [89, 92, 94, 95], [77, 86, 91, 94]], float)
IMP = np.array([0, 0, 0, 0, 0, 0.85, 0])


def test_scs_known_values():
    assert scs_runoff_mm(100, 80, 0.2) == pytest.approx(50.54, abs=0.01)      # S 63.5, Ia 12.7
    assert scs_runoff_mm(10, 80, 0.2) == 0.0                                  # P < Ia
    assert scs_runoff_mm(73.0, 100) == pytest.approx(73.0)                    # open water: Q = P
    assert scs_runoff_mm(100, 80, 0.05) > scs_runoff_mm(100, 80, 0.2)         # smaller Ia -> more runoff


def test_amc():
    assert amc_adjust(80, "I") == pytest.approx(62.69, abs=0.01)
    assert amc_adjust(80, "III") == pytest.approx(90.20, abs=0.01)
    assert amc_adjust(100, "I") == 100


def test_engine_equals_pixelwise():
    rng = np.random.default_rng(0)
    cls = rng.integers(0, 7, (120, 90)).astype(np.uint8); cls[0, :5] = 255
    unit = rng.integers(-1, 3, (120, 90))
    hsg = rng.integers(0, 4, (120, 90))
    P = np.array([80.0, 120.0, 150.0])
    eng = RunoffEngine(CN, IMP, 900.0)
    c = counts_from_maps(cls, unit, 3, hsg)
    res = eng.summarize(c, P, amc="II", lam=0.2)
    for u in range(3):
        m = (unit == u) & (cls < 7)
        q = scs_runoff_mm(P[u], CN[cls[m], hsg[m]], 0.2)
        assert res["volume_Mm3"][u] == pytest.approx(q.sum() * 900 / 1000 / 1e6, rel=1e-12)
        assert res["mean_CN"][u] == pytest.approx(CN[cls[m], hsg[m]].mean(), rel=1e-12)
        assert res["impervious_pct"][u] == pytest.approx(IMP[cls[m]].mean() * 100, rel=1e-12)


def test_engine_matches_member3_point_estimate():
    sa = pytest.importorskip("src.geospatial.subbasin_aggregation")
    rng = np.random.default_rng(1)
    cls = rng.integers(0, 7, (60, 60)).astype(np.uint8)
    c = counts_from_maps(cls, np.zeros_like(cls, int), 1, hsg_default=2)
    eng = RunoffEngine(CN, IMP, 900.0)
    f = c.sum(-1)[0] / c.sum()
    P = {"CN": CN[:, 2], "pervious": np.array([0, 1, 1, 1, 1, 0, 1], bool), "impervious_fraction": IMP,
         "runoff_coef": np.zeros(7), "manning_n": np.zeros(7), "groups": {"water": [0], "vegetation": [1, 2, 3, 4],
                                                                         "built_up": [5], "other": [6]}}
    v = sa.parameters_from_fractions(f, P)
    r = eng.summarize(c, np.array([100.0]))
    assert r["mean_CN"][0] == pytest.approx(v["mean_CN"], rel=1e-12)
    assert r["impervious_pct"][0] == pytest.approx(v["impervious_pct"], rel=1e-12)


def test_urbanise_counts():
    c = np.zeros((2, 7, 4)); c[0, 4, 2] = 60; c[0, 1, 2] = 30; c[0, 5, 2] = 10; c[1, 0, 2] = 100
    u = urbanise_counts(c, 15, [4, 3, 2, 6])
    assert u.sum() == pytest.approx(c.sum())
    assert u[0, 5].sum() == pytest.approx(25.0) and u[0, 4].sum() == pytest.approx(45.0) and u[0, 1].sum() == 30
    assert np.allclose(u[1], c[1])                                         # nothing convertible: unchanged


def test_override_hsg_and_lookup_shapes():
    c = np.ones((3, 7, 4))
    o = override_hsg(c, 3)
    assert o[..., 3].sum() == c.sum() and o[..., :3].sum() == 0
    assert q_lookup(np.array([50.0, 60.0]), CN, "III", 0.05, cn_shift=np.full(7, 2.0)).shape == (2, 7, 4)


def test_class_pair_variance_exact():
    rng = np.random.default_rng(2)
    S = 400
    base = np.array([10, 200, 300, 250, 3000, 150, 90], float)
    N = np.tile(base, (S, 1))
    swap = rng.normal(0, 20, S)                      # cropland <-> built-up confusion
    N[:, 4] -= swap; N[:, 5] += swap
    swap2 = rng.normal(0, 5, S)                      # grass <-> shrub
    N[:, 3] -= swap2; N[:, 2] += swap2
    q = scs_runoff_mm(150.0, CN[:, 2])
    pairs, var, resid = class_pair_variance(N, q)
    assert abs(resid) < 1e-6 * var
    assert (pairs[0][0], pairs[0][1]) == (4, 5) and pairs[0][2] > 0.9
