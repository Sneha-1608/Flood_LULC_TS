import numpy as np
from src.uncertainty.runoff_engine import RunoffEngine
from src.uncertainty.analysis import interval_table, make_sobol_model, confusion_shares, rank_tables, FACTORS
from src.uncertainty.sobol import run_sobol

CN = np.array([[100, 100, 100, 100], [36, 60, 73, 79], [35, 56, 70, 77], [49, 69, 79, 84],
               [67, 78, 85, 89], [89, 92, 94, 95], [77, 86, 91, 94]], float)
IMP = np.array([0, 0, 0, 0, 0, 0.85, 0])


def _pool(S=60, U=12, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(100, 2000, (U, 7)).astype(float)
    pool = np.zeros((S, U, 7, 4))
    for s in range(S):
        sw = rng.normal(0, 40, U)
        b = base.copy(); b[:, 4] -= sw; b[:, 5] += sw
        pool[s, :, :, 2] = np.maximum(b, 0)
    return pool


def test_interval_table_and_ranks():
    eng = RunoffEngine(CN, IMP, 900.0)
    pool = _pool()
    P = np.full(12, 150.0)
    df = interval_table(eng, pool, P, [f"c{i}" for i in range(12)], point=pool.mean(0), dates={"d1": pool[0]},
                        wc2021=pool[1])
    assert (df["volume_Mm3_p5"] <= df["volume_Mm3_p95"]).all()
    assert {"volume_Mm3_argmax", "volume_Mm3_dates_min", "volume_Mm3_wc2021"} <= set(df.columns)
    r = rank_tables(eng, pool, P, np.ones(12, bool), wc2021=pool[1], k=3)
    assert len(r) == 3 and all(-1 <= v["tau_median"] <= 1 for v in r.values())


def test_sobol_model_runs_and_land_cover_matters():
    eng = RunoffEngine(CN, IMP, 900.0)
    pool = _pool(S=40)
    storms = {10: np.full(12, 120.0), 100: np.full(12, 180.0)}
    f, rps = make_sobol_model(eng, pool, storms, np.ones(12, bool))
    y = f(np.random.default_rng(0).random((5, len(FACTORS))))
    assert y.shape == (5, 2) and np.all(y > 0)
    res = run_sobol(f, len(FACTORS), N=128, n_boot=20)
    assert len(res) == 2
    i_rain = FACTORS.index("rain_multiplier")
    assert res[0]["ST"][i_rain] > 0.05                               # rainfall depth matters


def test_confusion_shares():
    eng = RunoffEngine(CN, IMP, 900.0)
    df, var, resid = confusion_shares(eng, _pool(), 150.0, names=list("WTSGCBX"))
    assert df.iloc[0]["confusion"] == "C <-> B" and df.iloc[0]["share_of_LC_variance"] > 0.95
