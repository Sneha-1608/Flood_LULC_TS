"""
src/datasets/multi_task_dataset.py   (Member 3 - v3, on the LULC2 v2 cache)
===========================================================================
Multi-task dataset: (image, mask, builtup_fraction) for every 256x256 patch.

It re-uses Member 2's v2 shard cache (harmonised true reflectance, no-data labels = 255,
overlap-excluded split), so there is NO extra data preparation - the regression target is
computed on the fly from the mask:

    built-up fraction = WorldCover built-up pixels / valid pixels      (0..1)

AUDIT C4: this target is the WorldCover-2021 BUILT-UP FRACTION, not an independent measure of
imperviousness (it comes from the same labels as the segmentation). It is called by its real name
here; agreement with an INDEPENDENT reference (GHS-BUILT-S 2018, 10 m) is tested separately.

Pixels labelled 255 (no data) are excluded from the denominator.
A patch with no valid pixel gets target = -1 and is ignored by the regression loss.
The fraction is computed AFTER augmentation; flips/rotations do not change it.

Returns
-------
image         : float32 (9, 256, 256)   normalised
mask          : int64   (256, 256)      classes 0..6, 255 = ignore
target        : float32 scalar          built-up fraction in [0, 1]  (-1 = invalid)
"""
import numpy as np
import torch

from src.datasets.lulc_dataset import (CachedLULCDataset, SegAugment, load_norm_stats,  # noqa: F401
                                       normalize, worker_init_fn, CLASS_NAMES,           # noqa: F401
                                       NUM_CLASSES, IGNORE_INDEX)                        # noqa: F401

BUILTUP_CLASS = 5


def impervious_fraction(mask, builtup_class=BUILTUP_CLASS, ignore_index=IGNORE_INDEX):
    """Built-up share of the valid pixels (0..1). Returns -1.0 if no valid pixel."""
    mask = np.asarray(mask)
    valid = mask != ignore_index
    n_valid = int(valid.sum())
    if n_valid == 0:
        return -1.0
    return float((mask[valid] == builtup_class).sum()) / n_valid


builtup_fraction = impervious_fraction          # honest name; old name kept so old imports still work


def impervious_percent(mask, builtup_class=BUILTUP_CLASS, ignore_index=IGNORE_INDEX):
    f = impervious_fraction(mask, builtup_class, ignore_index)
    return float("nan") if f < 0 else 100.0 * f


class MultiTaskLULCDataset(CachedLULCDataset):
    """CachedLULCDataset (v2) + a patch-level built-up-fraction regression target."""

    def __init__(self, cache_dir, split, mean, std, transform=None, max_samples=None,
                 builtup_class=BUILTUP_CLASS, ignore_index=IGNORE_INDEX):
        super().__init__(cache_dir, split, mean, std, transform=transform, max_samples=max_samples)
        self.builtup_class = int(builtup_class)
        self.ignore_index = int(ignore_index)

    def __getitem__(self, idx):
        image, mask = self.raw_item(idx)                 # v2 cache: true reflectance, no-data labels = 255

        if self.transform is not None:
            image, mask = self.transform(image, mask)

        target = impervious_fraction(mask, self.builtup_class, self.ignore_index)
        image = normalize(image, self.mean, self.std, self.zero_invalid)

        return (torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(mask).astype(np.int64)),
                torch.tensor(target, dtype=torch.float32))
