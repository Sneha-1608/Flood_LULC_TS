"""
src/common/preprocessing.py   (LULC2 v2 - shared by training, evaluation and inference)
========================================================================================
ONE place that turns Member 1's stored values into model input, so training, evaluation
and inference can never disagree.

Why this exists (loopholes found in the v1 pipeline)
-----------------------------------------------------
L1  Sentinel-2 L2A products with processing baseline >= 04.00 (every scene since 25-Jan-2022,
    so all of our 2025 scenes) carry BOA_ADD_OFFSET = -1000:
        surface reflectance = (DN - 1000) / 10000
    Member 1 used DN / 10000, so every band is +0.1 too bright and NDVI / NDWI / NDBI are biased
    (the stored B02 mean of 0.156 is ~0.1 above typical Deccan dry-season blue reflectance).
    harmonize_9ch() removes the offset and recomputes the three indices from corrected bands.

L2  Pixels with no Sentinel-2 data (B02 == 0, tile/orbit edges) still carried a WorldCover label,
    so the network was trained and scored on "empty image -> some class". apply_nodata_to_mask()
    sets those labels to ignore (255).

L3  In training, no-data pixels were normalised to (0 - mean)/std (about -6), but at inference
    they were set to 0. normalize() now zeroes invalid pixels in both places.

Validity invariant used everywhere:  a pixel is valid  <=>  channel 0 (B02) > 0.
Valid pixels are floored at MIN_REFL after the offset is removed so the invariant survives
offset subtraction, augmentation and float16 storage.

Channel order: 0 B02, 1 B03, 2 B04, 3 B08, 4 B11, 5 B12, 6 NDVI, 7 NDWI, 8 NDBI
"""
from pathlib import Path

import numpy as np

CHANNEL_NAMES = ["B02", "B03", "B04", "B08", "B11", "B12", "NDVI", "NDWI", "NDBI"]
EPS = 1e-10
MIN_REFL = 1e-4                    # floor for valid pixels (representable in float16)
L2A_BOA_OFFSET = 0.1               # 1000 DN / 10000 quantification value
IGNORE_INDEX = 255

LEGACY_PREP = {"boa_offset": 0.0, "zero_invalid": False, "nodata_to_ignore": False,
               "channels": list(range(9)), "version": "v1-legacy"}


def default_prep(boa_offset=L2A_BOA_OFFSET, channels=None):
    return {"boa_offset": float(boa_offset), "zero_invalid": True, "nodata_to_ignore": True,
            "channels": list(range(9)) if channels is None else [int(c) for c in channels],
            "version": "v2"}


def valid_mask_9ch(img):
    """img (9,H,W) or (N,9,H,W) -> bool mask (H,W) / (N,H,W)."""
    b02 = img[..., 0, :, :]
    return np.isfinite(b02) & (b02 > 0)


def recompute_indices(img):
    """Recompute NDVI/NDWI/NDBI (channels 6-8) in place from bands 0-5. Works on (9,H,W) or (N,9,H,W)."""
    b03, b04, b08, b11 = (img[..., i, :, :] for i in (1, 2, 3, 4))
    valid = valid_mask_9ch(img)
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (b08 - b04) / (b08 + b04 + EPS)
        ndwi = (b03 - b08) / (b03 + b08 + EPS)
        ndbi = (b11 - b08) / (b11 + b08 + EPS)
    for ch, v in ((6, ndvi), (7, ndwi), (8, ndbi)):
        img[..., ch, :, :] = np.where(valid, np.clip(np.nan_to_num(v), -1.0, 1.0), 0.0)
    return img


def harmonize_9ch(img, boa_offset=L2A_BOA_OFFSET):
    """
    Member-1 9-channel array (DN/10000 units, offset NOT removed) -> physically correct
    surface reflectance + indices.  Accepts (9,H,W) or (N,9,H,W); returns float32 copy.
    With boa_offset=0 it only cleans NaN/inf and recomputes indices (no-op for clean data).
    """
    img = np.nan_to_num(np.asarray(img, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
    valid = valid_mask_9ch(img)
    bands = img[..., :6, :, :]
    if boa_offset:
        bands -= np.float32(boa_offset)
    bands = np.maximum(bands, MIN_REFL)
    bands *= np.expand_dims(valid, -3)                    # invalid pixels -> exactly 0
    img[..., :6, :, :] = bands
    return recompute_indices(img)


def apply_nodata_to_mask(mask, img, ignore_index=IGNORE_INDEX):
    """Set the label to ignore wherever the image has no data. mask (H,W)/(N,H,W)."""
    mask = np.array(mask, copy=True)
    mask[~valid_mask_9ch(img)] = ignore_index
    return mask


def normalize(image, mean, std, zero_invalid=True):
    """image (9,H,W) float32 -> standardised; invalid pixels -> 0 (= channel mean) if zero_invalid."""
    mean = np.asarray(mean, np.float32).reshape(-1, 1, 1)
    std = np.asarray(std, np.float32).reshape(-1, 1, 1)
    out = (image - mean) / std
    if zero_invalid:
        out = out * valid_mask_9ch(image)[None]
    return out.astype(np.float32, copy=False)


def prep_from_checkpoint(ck):
    """Preprocessing used to train a checkpoint (v1 checkpoints have none -> legacy)."""
    prep = dict(LEGACY_PREP)
    prep.update(ck.get("preprocessing") or {})
    return prep


# ----------------------------------------------------------------------------------------
# Data audit helpers
# ----------------------------------------------------------------------------------------
def detect_boa_offset(raw_s2_dir, dates, tiles, band="B02", windows_per_scene=4, win=512, seed=0):
    """
    Evidence for the +1000 DN offset straight from the downloaded GeoTIFFs.
    With the offset present, valid DN below 1000 are practically absent (even water / shadow
    have surface reflectance > 0, so DN >= 1000). Returns a dict with the statistics.
    """
    import rasterio
    from rasterio.windows import Window

    rng = np.random.default_rng(seed)
    vals = []
    for d in dates:
        for t in tiles:
            p = Path(raw_s2_dir) / d / t / f"{band}.tif"
            if not p.exists():
                continue
            with rasterio.open(p) as src:
                for _ in range(windows_per_scene):
                    r = int(rng.integers(0, max(1, src.height - win)))
                    c = int(rng.integers(0, max(1, src.width - win)))
                    a = src.read(1, window=Window(c, r, win, win)).ravel()
                    a = a[a > 0]
                    if a.size:
                        vals.append(rng.choice(a, size=min(5000, a.size), replace=False))
    if not vals:
        return {"n": 0, "offset_detected": None}
    v = np.concatenate(vals).astype(np.float64)
    frac_below = float((v < 1000).mean())
    return {"band": band, "n": int(v.size), "p0.1": float(np.percentile(v, 0.1)),
            "p1": float(np.percentile(v, 1)), "median": float(np.median(v)),
            "frac_valid_dn_below_1000": frac_below,
            "offset_detected": bool(frac_below < 0.005)}


def stac_processing_baselines(scene_ids, collection="sentinel-2-l2a"):
    """Ask Planetary Computer for s2:processing_baseline of each scene id (needs internet)."""
    import pystac_client
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
    out = {}
    for i in range(0, len(scene_ids), 50):
        chunk = list(scene_ids[i:i + 50])
        for it in cat.search(collections=[collection], ids=chunk).items():
            out[it.id] = it.properties.get("s2:processing_baseline")
    return out
