import numpy as np
import pytest
from src.uncertainty.sample_maps import (sample_classes_np, gaussian_field_np, validate_frequencies,
                                         empirical_corr_length)


def _probs(H=64, W=64, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.full(7, 0.6), size=(H, W)).transpose(2, 0, 1)
    p[:, :3, :3] = np.nan                                                   # no-data corner
    return p


@pytest.mark.parametrize("L", [0.0, 150.0])
def test_sampled_frequencies_match_probabilities(L):
    p = _probs()
    df, worst = validate_frequencies(p, 300, L, 30.0, seed=1)
    assert worst < 0.03, df


def test_nodata_and_zero_probability():
    p = _probs()
    p[:, 10, 10] = 0; p[4, 10, 10] = 1.0                                     # certain pixel
    m = sample_classes_np(p, 90.0, 30.0, np.random.default_rng(0))
    assert (m[:3, :3] == 255).all() and m[10, 10] == 4


def test_correlation_length():
    f = gaussian_field_np((400, 400), 30.0, 300.0, np.random.default_rng(3))
    assert abs(f.std() - 1) < 0.05
    L = empirical_corr_length(f, 30.0)
    assert 200 <= L <= 420, L


def test_spatial_correlation_widens_area_spread():
    p = np.full((7, 96, 96), 1 / 7)
    spread = {}
    for L in (0.0, 600.0):
        rng = np.random.default_rng(4)
        tot = [np.sum(sample_classes_np(p, L, 30.0, rng) == 5) for _ in range(60)]
        spread[L] = np.std(tot)
    assert spread[600.0] > 3 * spread[0.0]
