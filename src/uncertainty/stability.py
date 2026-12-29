"""
src/uncertainty/stability.py   (Member 4)
=========================================
Is the ranking of catchments robust to land-cover uncertainty?
For every Monte-Carlo map: Kendall's tau between its ranking and the reference ranking, and the
overlap of the top-k lists. Reference = ranking of the Monte-Carlo MEAN.
"""
import numpy as np
from scipy.stats import kendalltau


def rank_stability(values, k=10, reference=None):
    """values (S, U): one score per sample and unit (higher = more critical). Returns dict of arrays/summary."""
    v = np.asarray(values, dtype=np.float64)
    ref = np.nanmean(v, 0) if reference is None else np.asarray(reference, dtype=np.float64)
    k = min(k, v.shape[1])
    top_ref = set(np.argsort(-ref)[:k])
    taus, over = [], []
    for s in range(v.shape[0]):
        taus.append(kendalltau(v[s], ref).statistic)
        over.append(len(top_ref & set(np.argsort(-v[s])[:k])) / k)
    taus, over = np.array(taus), np.array(over)
    rank_samples = np.argsort(np.argsort(-v, axis=1), axis=1) + 1
    return {"tau": taus, "topk_overlap": over, "k": k, "n_units": int(v.shape[1]),
            "tau_median": float(np.nanmedian(taus)), "tau_p5": float(np.nanpercentile(taus, 5)),
            "topk_median": float(np.median(over)), "topk_p5": float(np.percentile(over, 5)),
            "rank_p5": np.percentile(rank_samples, 5, 0), "rank_p95": np.percentile(rank_samples, 95, 0),
            "reference": ref}
