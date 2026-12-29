"""
src/datasets/lulc_dataset.py   (LULC2 v2 - backward compatible with LULC3 imports)
====================================================================================
* CachedLULCDataset  - packed float16 shards on local SSD (used for training / val).
                       v2 shards already hold harmonised reflectance and masks with
                       no-data -> 255, so this class only normalises (+ optional channel subset).
* LULCDataset        - reads Member 1's .npy patches directly from Drive and applies the
                       SAME preprocessing (harmonize + no-data labels) on the fly.
* SegAugment         - flips / rot90 + spectral jitter that keeps no-data pixels no-data and
                       recomputes the indices (multispectral replacement for hue shift).

Changes vs v1 (see audit):
  - normalize() zeroes no-data pixels (train/inference consistency, L3)
  - spectral jitter floors valid pixels at MIN_REFL instead of 0 (keeps validity invariant)
  - optional `channels` subset (for the 6-band vs 9-channel ablation)
  - LULCDataset harmonises Member 1 patches (BOA offset, L1) and masks no-data labels (L2)
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.common.preprocessing import (CHANNEL_NAMES, EPS, MIN_REFL, IGNORE_INDEX,  # noqa: F401
                                      harmonize_9ch, apply_nodata_to_mask, normalize,
                                      recompute_indices, valid_mask_9ch, default_prep)

CLASS_NAMES = ["Water", "Trees", "Shrubland", "Grassland",
               "Cropland", "Built-up", "Bare/Sparse"]
CLASS_COLORS = ["#419BDF", "#397D49", "#DFC35A", "#88B053",
                "#E49635", "#C4281B", "#A59B8F"]
NUM_CLASSES = 7


def load_norm_stats(norm_csv):
    """normalization_stats CSV (channel, mean, std) -> (mean[9], std[9]) float32."""
    stats = pd.read_csv(norm_csv)
    mean = stats["mean"].to_numpy(dtype=np.float32)
    std = np.clip(stats["std"].to_numpy(dtype=np.float32), 1e-6, None)
    assert mean.shape == (9,) and std.shape == (9,), "normalization stats must have 9 rows"
    return mean, std


def worker_init_fn(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed((seed + worker_id) % (2 ** 32))


class SegAugment:
    """Geometric (Albumentations) + spectral augmentation on UN-normalised (9,H,W) reflectance."""

    def __init__(self, geometric=True, spectral_p=0.5, brightness=0.10, contrast=0.10, band_gain=0.03):
        import albumentations as A
        self.geo = A.Compose([A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
                              A.RandomRotate90(p=0.5)]) if geometric else None
        self.spectral_p = float(spectral_p)
        self.brightness, self.contrast, self.band_gain = float(brightness), float(contrast), float(band_gain)

    def __call__(self, image, mask):
        if self.geo is not None:
            out = self.geo(image=np.ascontiguousarray(image.transpose(1, 2, 0)),
                           mask=np.ascontiguousarray(mask))
            image = np.ascontiguousarray(out["image"].transpose(2, 0, 1))
            mask = np.ascontiguousarray(out["mask"])
        if self.spectral_p > 0 and np.random.rand() < self.spectral_p:
            image = self._spectral(image)
        return image, mask

    def _spectral(self, img):
        img = img.astype(np.float32, copy=True)
        valid = valid_mask_9ch(img)
        if valid.sum() < 16:
            return img
        bands = img[:6]
        b = np.random.uniform(1 - self.brightness, 1 + self.brightness)
        c = np.random.uniform(1 - self.contrast, 1 + self.contrast)
        g = np.random.uniform(1 - self.band_gain, 1 + self.band_gain, size=(6, 1, 1)).astype(np.float32)
        mu = bands[:, valid].mean(axis=1).reshape(6, 1, 1)
        bands = ((bands - mu) * c + mu) * b * g
        bands = np.maximum(bands, MIN_REFL) * valid[None]
        img[:6] = bands
        return recompute_indices(img)


def _to_tensors(image, mask, channels):
    if channels is not None and len(channels) != image.shape[0]:
        image = image[list(channels)]
    return (torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)),
            torch.from_numpy(np.asarray(mask).astype(np.int64)))


class LULCDataset(Dataset):
    """
    Member 1's patches read straight from Drive (used for the FULL test-set evaluation).
    dataframe rows of patch_metadata_with_split.csv; mask_npy_dir = data/cache/masks_npy.
    prep: preprocessing dict (default_prep() for v2, LEGACY_PREP for the v1 model).
    """

    def __init__(self, dataframe, images_root, masks_root, normalization_stats_path=None,
                 transform=None, mask_npy_dir=None, prep=None, mean=None, std=None):
        self.df = dataframe.reset_index(drop=True).copy()
        self.df["path"] = self.df["path"].astype(str).str.replace(r"^images/", "", regex=True)
        self.images_root, self.masks_root = Path(images_root), Path(masks_root)
        self.mask_npy_dir = Path(mask_npy_dir) if mask_npy_dir else None
        self.transform = transform
        self.prep = prep or default_prep()
        self.mean, self.std = mean, std
        if normalization_stats_path is not None:
            self.mean, self.std = load_norm_stats(normalization_stats_path)
        self._mask_mm = {}

    def __len__(self):
        return len(self.df)

    def _read_mask(self, tile, r, c, h, w):
        if self.mask_npy_dir is not None:
            if tile not in self._mask_mm:
                self._mask_mm[tile] = np.load(self.mask_npy_dir / f"{tile}_lulc7.npy", mmap_mode="r")
            return np.array(self._mask_mm[tile][r:r + h, c:c + w], dtype=np.uint8)
        import rasterio
        from rasterio.windows import Window
        with rasterio.open(self.masks_root / f"{tile}_lulc7.tif") as src:
            return src.read(1, window=Window(c, r, w, h)).astype(np.uint8)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        raw = np.load(self.images_root / row["path"]).astype(np.float32)
        image = harmonize_9ch(raw, self.prep["boa_offset"])
        mask = self._read_mask(row["tile"], int(row["row"]), int(row["col"]),
                               int(row["height"]), int(row["width"]))
        if self.prep.get("nodata_to_ignore", True):
            mask = apply_nodata_to_mask(mask, image)
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        if self.mean is not None:
            image = normalize(image, self.mean, self.std, self.prep.get("zero_invalid", True))
        return _to_tensors(image, mask, self.prep.get("channels"))


class CachedLULCDataset(Dataset):
    """
    <cache_dir>/<split>_manifest.json + shards:
        <split>_NNN_images.npy  float16 (N,9,256,256)   (v2: harmonised reflectance)
        <split>_NNN_masks.npy   uint8   (N,256,256)     (v2: no-data already 255)
    """

    def __init__(self, cache_dir, split, mean, std, transform=None, max_samples=None,
                 channels=None, zero_invalid=True):
        self.cache_dir = Path(cache_dir)
        manifest_path = self.cache_dir / f"{split}_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"{manifest_path} not found - run the cache-building stage first.")
        manifest = json.loads(manifest_path.read_text())
        self.shards = sorted(manifest["shards"].values(), key=lambda s: s["images"])
        self.cache_meta = {k: v for k, v in manifest.items() if k != "shards"}
        index = [np.stack([np.full(int(s["n"]), si), np.arange(int(s["n"]))], axis=1)
                 for si, s in enumerate(self.shards)]
        self.index = np.concatenate(index, axis=0) if index else np.zeros((0, 2), int)
        if max_samples is not None:
            self.index = self.index[:int(max_samples)]
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.transform = transform
        self.channels = channels
        self.zero_invalid = zero_invalid
        self._mm = {}

    def __len__(self):
        return len(self.index)

    def _arrays(self, si):
        if si not in self._mm:
            s = self.shards[si]
            self._mm[si] = (np.load(self.cache_dir / s["images"], mmap_mode="r"),
                            np.load(self.cache_dir / s["masks"], mmap_mode="r"))
        return self._mm[si]

    def raw_item(self, idx):
        si, li = self.index[idx]
        imgs, masks = self._arrays(int(si))
        return np.asarray(imgs[li], dtype=np.float32), np.array(masks[li], dtype=np.uint8)

    def __getitem__(self, idx):
        image, mask = self.raw_item(idx)
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        image = normalize(image, self.mean, self.std, self.zero_invalid)
        return _to_tensors(image, mask, self.channels)
