"""
src/uncertainty/calibration.py   (Member 4 - supports M3)
=========================================================
Temperature scaling (Guo et al. 2017) of the v2 segmentation model, so that the class probabilities
fed to the map sampler mean what they say.

  * logits are collected from the v2 cache: 'val' split (fit T) and 'test' split (held-out tiles, report)
  * T minimises the negative log-likelihood on validation pixels (1-D bounded search)
  * reported before/after: NLL, Brier score, expected calibration error (ECE, 15 bins), accuracy
"""
import numpy as np


def collect_logits(ckpt_path, cache_dir, split, n_patches=600, px_per_patch=2048, seed=0, device=None,
                   batch_size=16):
    """Random pixels of `n_patches` cached patches -> (logits (N,7) float32, labels (N,) int64)."""
    import torch
    from src.models.seg_unet import load_seg_model
    from src.datasets.lulc_dataset import CachedLULCDataset
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ck = load_seg_model(ckpt_path, device=device)
    model.eval()
    ds = CachedLULCDataset(cache_dir, split, np.asarray(ck["norm_mean"], np.float32),
                           np.asarray(ck["norm_std"], np.float32))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), min(n_patches, len(ds)), replace=False)
    L, Y = [], []
    with torch.no_grad():
        for i in range(0, len(idx), batch_size):
            items = [ds[int(j)] for j in idx[i:i + batch_size]]
            x = torch.stack([torch.as_tensor(it[0]) for it in items]).to(device)
            y = torch.stack([torch.as_tensor(it[1]) for it in items]).long()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                lg = model(x).float()
            lg = lg.permute(0, 2, 3, 1).reshape(-1, lg.shape[1]).cpu().numpy()
            y = y.reshape(-1).numpy()
            ok = np.where(y < lg.shape[1])[0]
            for b in range(len(items)):                          # px_per_patch random valid pixels per patch
                seg = ok[(ok >= b * x.shape[2] * x.shape[3]) & (ok < (b + 1) * x.shape[2] * x.shape[3])]
                if len(seg):
                    pick = rng.choice(seg, min(px_per_patch, len(seg)), replace=False)
                    L.append(lg[pick]); Y.append(y[pick])
    return np.concatenate(L).astype(np.float32), np.concatenate(Y).astype(np.int64)


def _log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def nll(logits, labels, T=1.0):
    lp = _log_softmax(np.asarray(logits, np.float64) / T)
    return float(-lp[np.arange(len(labels)), labels].mean())


def fit_temperature(logits, labels, lo=0.25, hi=8.0):
    """argmin_T NLL(T) by golden-section search on log T (NLL is unimodal in T)."""
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda lt: nll(logits, labels, float(np.exp(lt))), bounds=(np.log(lo), np.log(hi)),
                        method="bounded", options={"xatol": 1e-4})
    return float(np.exp(r.x))


def calibration_report(logits, labels, T=1.0, bins=15):
    lp = _log_softmax(np.asarray(logits, np.float64) / T)
    p = np.exp(lp)
    conf, pred = p.max(1), p.argmax(1)
    correct = (pred == labels).astype(np.float64)
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    ece, rows = 0.0, []
    for i in range(bins):
        sel = b == i
        if sel.any():
            gap = abs(correct[sel].mean() - conf[sel].mean())
            ece += sel.mean() * gap
            rows.append((float((edges[i] + edges[i + 1]) / 2), float(conf[sel].mean()), float(correct[sel].mean()),
                         int(sel.sum())))
    onehot = np.eye(p.shape[1])[labels]
    return {"T": float(T), "nll": float(-lp[np.arange(len(labels)), labels].mean()),
            "brier": float(((p - onehot) ** 2).sum(1).mean()), "ece": float(ece), "accuracy": float(correct.mean()),
            "n_pixels": int(len(labels)), "reliability": rows}
