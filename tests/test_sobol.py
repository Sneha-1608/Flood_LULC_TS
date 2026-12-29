import numpy as np
from src.uncertainty.sobol import run_sobol, ishigami, ishigami_analytic
from src.uncertainty.stability import rank_stability


def test_ishigami():
    r = run_sobol(ishigami, 3, N=4096, seed=0, n_boot=100)[0]
    a = ishigami_analytic()
    assert np.allclose(r["S1"], a["S1"], atol=0.04), (r["S1"], a["S1"])
    assert np.allclose(r["ST"], a["ST"], atol=0.04), (r["ST"], a["ST"])
    assert np.all(r["S1_lo"] <= r["S1_hi"])


def test_rank_stability():
    v = np.tile(np.arange(20.0), (30, 1))
    r = rank_stability(v, k=5)
    assert r["tau_median"] == 1.0 and r["topk_median"] == 1.0
    noisy = v + np.random.default_rng(0).normal(0, 3, v.shape)
    r2 = rank_stability(noisy, k=5)
    assert 0 < r2["tau_median"] < 1
