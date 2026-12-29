"""
src/training/seg_metrics.py   (LULC2 v2)
========================================
Confusion-matrix metrics (rows = reference, columns = prediction), ignore_index aware.

v2 additions (reviewers of a remote-sensing venue expect these):
  * Cohen's kappa, producer's / user's accuracy (= recall / precision), frequency-weighted IoU
  * per-patch confusion matrices  -> spatial BLOCK bootstrap 95% confidence intervals
  * paired block bootstrap for "model A vs model B" differences (is the gain real?)
The bootstrap resamples spatial blocks (default 4x4 patches = 10.24 km, all dates of a location
in the same block) so spatial autocorrelation does not make the intervals too narrow.
"""
import numpy as np

try:
    import torch
except ImportError:            # numpy-only use (tests, CPU reporting)
    torch = None


class ConfusionMatrix:
    """Streaming GPU/CPU confusion matrix."""

    def __init__(self, num_classes=7, ignore_index=255, device="cpu"):
        self.num_classes, self.ignore_index = num_classes, ignore_index
        self.mat = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)

    @torch.no_grad() if torch is not None else (lambda f: f)
    def update(self, preds, target):
        k = (target != self.ignore_index) & (target >= 0) & (target < self.num_classes)
        idx = target[k].long() * self.num_classes + preds[k].long()
        self.mat += torch.bincount(idx, minlength=self.num_classes ** 2).reshape(
            self.num_classes, self.num_classes)

    def numpy(self):
        return self.mat.detach().cpu().numpy()


def batch_confusion(pred, target, num_classes=7, ignore_index=255):
    """numpy pred/target (B,H,W) -> per-sample confusion matrices (B,C,C) int64."""
    pred = np.asarray(pred).reshape(len(pred), -1).astype(np.int64)
    target = np.asarray(target).reshape(len(target), -1).astype(np.int64)
    B, C = pred.shape[0], num_classes
    out = np.zeros((B, C, C), np.int64)
    for b in range(B):
        t, p = target[b], pred[b]
        k = (t != ignore_index) & (t >= 0) & (t < C) & (p >= 0) & (p < C)
        out[b] = np.bincount(t[k] * C + p[k], minlength=C * C).reshape(C, C)
    return out


def metrics_from_confusion(cm, class_names):
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    support = cm.sum(1)
    total = cm.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), np.nan)
        precision = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        recall = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), np.nan)
        oa = tp.sum() / total if total > 0 else np.nan
        pe = (cm.sum(0) * cm.sum(1)).sum() / total ** 2 if total > 0 else np.nan
        kappa = (oa - pe) / (1 - pe) if total > 0 and pe < 1 else np.nan
        freq = support / total if total > 0 else np.full_like(support, np.nan)
        fwiou = np.nansum(freq * iou)
    return {
        "overall_accuracy": float(oa),
        "miou": float(np.nanmean(iou)) if np.isfinite(iou).any() else float("nan"),
        "mean_f1": float(np.nanmean(f1)) if np.isfinite(f1).any() else float("nan"),
        "kappa": float(kappa),
        "fw_iou": float(fwiou),
        "n_pixels": int(total),
        "per_class": {
            name: {"iou": float(iou[i]), "precision": float(precision[i]), "recall": float(recall[i]),
                   "users_acc": float(precision[i]), "producers_acc": float(recall[i]),
                   "f1": float(f1[i]), "support_pixels": int(support[i])}
            for i, name in enumerate(class_names)
        },
    }


def safe_metric_name(name):
    return name.replace("/", "_").replace(" ", "_")


# ----------------------------------------------------------------------------------------
# Block bootstrap
# ----------------------------------------------------------------------------------------
def block_ids(tiles, rows, cols, block_px=1024):
    """Spatial block id per patch: same tile and same (row//block, col//block). Dates share blocks."""
    keys = [f"{t}_{int(r) // block_px}_{int(c) // block_px}" for t, r, c in zip(tiles, rows, cols)]
    uniq, inv = np.unique(np.asarray(keys), return_inverse=True)
    return inv, uniq


def _group_sum(patch_cms, groups):
    G = int(groups.max()) + 1
    C = patch_cms.shape[-1]
    out = np.zeros((G, C * C), np.float64)
    np.add.at(out, groups, patch_cms.reshape(len(patch_cms), -1))
    return out


def _scalar_metrics(flat_cm, C):
    cm = flat_cm.reshape(C, C)
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    tot = cm.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), np.nan)
        prec = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        rec = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), np.nan)
        oa = tp.sum() / tot
        pe = (cm.sum(0) * cm.sum(1)).sum() / tot ** 2
        kappa = (oa - pe) / (1 - pe)
    return np.concatenate([[np.nanmean(iou), oa, np.nanmean(f1), kappa], iou, f1])


def _metric_names(class_names):
    return (["miou", "overall_accuracy", "mean_f1", "kappa"] + [f"iou_{c}" for c in class_names]
            + [f"f1_{c}" for c in class_names])


def block_bootstrap(patch_cms, groups, class_names, n_boot=1000, seed=0, alpha=0.05):
    """95% CI of the main metrics by resampling spatial blocks. Returns DataFrame-like dict."""
    C = patch_cms.shape[-1]
    gsum = _group_sum(np.asarray(patch_cms), np.asarray(groups))
    G = len(gsum)
    rng = np.random.default_rng(seed)
    point = _scalar_metrics(gsum.sum(0), C)
    boots = np.empty((n_boot, len(point)))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(np.float64)
        boots[b] = _scalar_metrics(w @ gsum, C)
    lo = np.nanpercentile(boots, 100 * alpha / 2, axis=0)
    hi = np.nanpercentile(boots, 100 * (1 - alpha / 2), axis=0)
    names = _metric_names(class_names)
    return {n: {"value": float(p), "ci_low": float(l), "ci_high": float(h)}
            for n, p, l, h in zip(names, point, lo, hi)} | {"_n_blocks": G, "_n_boot": n_boot}


def paired_block_bootstrap(cms_a, cms_b, groups, class_names, n_boot=1000, seed=0, alpha=0.05):
    """Difference A - B with CI and two-sided bootstrap p-value (same blocks for both models)."""
    C = cms_a.shape[-1]
    ga, gb = _group_sum(cms_a, groups), _group_sum(cms_b, groups)
    G = len(ga)
    rng = np.random.default_rng(seed)
    point = _scalar_metrics(ga.sum(0), C) - _scalar_metrics(gb.sum(0), C)
    boots = np.empty((n_boot, len(point)))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(np.float64)
        boots[b] = _scalar_metrics(w @ ga, C) - _scalar_metrics(w @ gb, C)
    lo = np.nanpercentile(boots, 100 * alpha / 2, axis=0)
    hi = np.nanpercentile(boots, 100 * (1 - alpha / 2), axis=0)
    p = np.minimum(1.0, 2 * np.minimum((boots <= 0).mean(0), (boots >= 0).mean(0)))
    names = _metric_names(class_names)
    return {n: {"delta": float(d), "ci_low": float(l), "ci_high": float(h), "p_value": float(pp)}
            for n, d, l, h, pp in zip(names, point, lo, hi, p)}
