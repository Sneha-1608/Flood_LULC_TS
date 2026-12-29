"""
src/uncertainty/sobol.py   (Member 4 - M6)
==========================================
Variance-based global sensitivity (Sobol indices) without extra dependencies.

  Sampling : Saltelli scheme with two scrambled Sobol' matrices A, B (N x D) and the D hybrids A_B^(i)
             -> N (D + 2) model runs.
  Estimators (Saltelli et al. 2010, Comput. Phys. Commun. 181):
      first order  S_i  = mean( f(B) * (f(A_B^i) - f(A)) ) / V
      total order  ST_i = mean( (f(A) - f(A_B^i))^2 ) / (2 V)          (Jansen 1999)
  95% CIs by bootstrap over the N rows.
Factors are given on [0, 1) and mapped by the caller (discrete factors: floor(u * n_levels)).
Tested on the Ishigami function (analytic indices) in tests/test_sobol.py; SALib is used only as an
optional cross-check if it is installed.
"""
import numpy as np


def saltelli_matrices(N, D, seed=0):
    from scipy.stats import qmc
    m = int(np.ceil(np.log2(max(N, 2))))
    base = qmc.Sobol(d=2 * D, scramble=True, seed=seed).random_base2(m)[:N]
    A, B = base[:, :D], base[:, D:]
    AB = np.repeat(A[None], D, axis=0)
    for i in range(D):
        AB[i, :, i] = B[:, i]
    return A, B, AB


def sobol_indices(fA, fB, fAB, n_boot=500, seed=0):
    """fA, fB (N,), fAB (D, N) -> dict S1, ST with 95% bootstrap CIs (arrays of length D)."""
    fA, fB, fAB = map(lambda a: np.asarray(a, dtype=np.float64), (fA, fB, fAB))
    D, N = fAB.shape

    def est(ix):
        a, b, ab = fA[ix], fB[ix], fAB[:, ix]
        V = np.var(np.concatenate([a, b]), ddof=1)
        if V <= 0:
            return np.zeros(D), np.zeros(D)
        s1 = np.mean(b[None] * (ab - a[None]), axis=1) / V
        st = 0.5 * np.mean((a[None] - ab) ** 2, axis=1) / V
        return s1, st

    s1, st = est(np.arange(N))
    rng = np.random.default_rng(seed)
    bs = [est(rng.integers(0, N, N)) for _ in range(n_boot)]
    b1, bt = np.array([b[0] for b in bs]), np.array([b[1] for b in bs])
    return {"S1": s1, "S1_lo": np.percentile(b1, 2.5, 0), "S1_hi": np.percentile(b1, 97.5, 0),
            "ST": st, "ST_lo": np.percentile(bt, 2.5, 0), "ST_hi": np.percentile(bt, 97.5, 0),
            "variance": float(np.var(np.concatenate([fA, fB]), ddof=1)), "N": int(N)}


def run_sobol(model, D, N=1024, seed=0, n_boot=500):
    """model: callable (n, D) array on [0,1) -> (n,) or (n, K) outputs. Returns list of index dicts (one per output)."""
    A, B, AB = saltelli_matrices(N, D, seed)
    yA, yB = np.asarray(model(A)), np.asarray(model(B))
    yAB = np.stack([np.asarray(model(AB[i])) for i in range(D)])
    if yA.ndim == 1:
        return [sobol_indices(yA, yB, yAB, n_boot, seed)]
    return [sobol_indices(yA[:, k], yB[:, k], yAB[:, :, k], n_boot, seed) for k in range(yA.shape[1])]


def ishigami(X, a=7.0, b=0.1):
    x = (np.asarray(X) * 2 - 1) * np.pi
    return np.sin(x[:, 0]) + a * np.sin(x[:, 1]) ** 2 + b * x[:, 2] ** 4 * np.sin(x[:, 0])


def ishigami_analytic(a=7.0, b=0.1):
    V = a ** 2 / 8 + b * np.pi ** 4 / 5 + b ** 2 * np.pi ** 8 / 18 + 0.5
    V1 = 0.5 * (1 + b * np.pi ** 4 / 5) ** 2
    V2 = a ** 2 / 8
    V13 = b ** 2 * np.pi ** 8 * (1 / 18 - 1 / 50)
    return {"S1": np.array([V1, V2, 0.0]) / V, "ST": np.array([V1 + V13, V2, V13]) / V}
