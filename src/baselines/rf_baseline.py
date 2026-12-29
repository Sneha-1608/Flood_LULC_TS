"""
src/baselines/rf_baseline.py   (LULC2 v2)
=========================================
Pixel-wise Random Forest on the same 9 harmonised features - the classical baseline a
remote-sensing reviewer expects next to a U-Net.  Trained on a class-balanced pixel sample of
the TRAIN cache, tested on the random pixel sample that evaluate_full_patch_set() drew from
EVERY test patch (the U-Net predictions for exactly the same pixels are stored next to it, so
the comparison is paired and fair).
"""
import json
from pathlib import Path

import numpy as np

IGNORE_INDEX = 255


def sample_train_pixels(cache_dir, per_class=20000, seed=0, split="train", num_classes=7):
    """Class-balanced pixel sample from the (harmonised) v2 train cache. Returns X (n,9), y (n,)."""
    rng = np.random.default_rng(seed)
    m = json.loads((Path(cache_dir) / f"{split}_manifest.json").read_text())
    X_parts, y_parts = [[] for _ in range(num_classes)], [[] for _ in range(num_classes)]
    shards = list(m["shards"].values())
    rng.shuffle(shards)
    per_shard = int(np.ceil(per_class / max(1, len(shards)))) * 2
    for sh in shards:
        imgs = np.load(Path(cache_dir) / sh["images"], mmap_mode="r")
        msks = np.load(Path(cache_dir) / sh["masks"], mmap_mode="r")
        lab = np.asarray(msks).reshape(len(msks), -1)
        for k in range(num_classes):
            if sum(len(a) for a in y_parts[k]) >= per_class:
                continue
            pi, px = np.nonzero(lab == k)
            if pi.size == 0:
                continue
            sel = rng.choice(pi.size, size=min(per_shard, pi.size), replace=False)
            feats = np.asarray(imgs[pi[sel]], dtype=np.float32).reshape(len(sel), 9, -1)
            X_parts[k].append(feats[np.arange(len(sel)), :, px[sel]])
            y_parts[k].append(np.full(len(sel), k, np.uint8))
    X = np.concatenate([np.concatenate(a)[:per_class] for a in X_parts if a])
    y = np.concatenate([np.concatenate(a)[:per_class] for a in y_parts if a])
    return X, y


def train_rf(X, y, n_estimators=200, max_depth=None, min_samples_leaf=2, seed=0, n_jobs=-1):
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                n_jobs=n_jobs, random_state=seed)
    rf.fit(X, y)
    return rf


def pixel_confusion(y_true, y_pred, num_classes=7):
    ok = (y_true < num_classes) & (y_pred < num_classes)
    return np.bincount(y_true[ok].astype(np.int64) * num_classes + y_pred[ok].astype(np.int64),
                       minlength=num_classes ** 2).reshape(num_classes, num_classes)


def per_patch_pixel_cms(y_true, y_pred, patch_idx, n_patches, num_classes=7):
    """(n_patches, C, C) confusion matrices from a pixel sample (for the block bootstrap)."""
    out = np.zeros((n_patches, num_classes * num_classes), np.int64)
    ok = (y_true < num_classes) & (y_pred < num_classes)
    flat = y_true[ok].astype(np.int64) * num_classes + y_pred[ok].astype(np.int64)
    np.add.at(out, (patch_idx[ok], flat), 1)
    return out.reshape(n_patches, num_classes, num_classes)
