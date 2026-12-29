# Model card: Sentinel-2 7-class land-cover U-Net (v2) and multi-task head (v3)

**Developers:** Swati Shinde, Vinay Rangari, Sneha Attarde, Khushi Dudhalkar, Ananya Komarwar, Ritul Aloorkar (Pimpri Chinchwad College of Engineering, Pune, India). **Version:** v2 segmentation (unet_r50_9ch_v2_s42), v3 multi-task, v4 uncertainty.

## Intended use
Land-cover maps (10 m) of a monsoon city region for urban flood-risk screening, urban growth monitoring and sub-basin
hydrologic parameters (SCS curve number, impervious %, Manning's n). **Not for** legal, cadastral or plot-level decisions.

## Model
U-Net, ResNet-50 encoder (ImageNet initialisation), 9 inputs: B2, B3, B4, B8, B11, B12, NDVI, NDWI, NDBI (true reflectance,
BOA offset removed). Classes: Water, Trees, Shrubland, Grassland, Cropland, Built-up, Bare/Sparse. Multi-task v3 adds a
patch-level built-up-fraction head. Probabilities are temperature-scaled (T = 1.12, fitted on the validation tile; this worsened calibration on the test tiles, see Evaluation).

## Training data
Sentinel-2 L2A (Microsoft Planetary Computer), 8 MGRS tiles around Pune, 6 dates in 2025; labels ESA WorldCover 2021 (10 m).
Split by tile (train 5 / val 1 / test 2); training patches overlapping the held-out tiles (+2.56 km) removed.

## Evaluation (held-out tiles, all test patches, 95 % spatial-block bootstrap CI)
| metric | value |
|---|---|
| overall accuracy | 77.9 [76.6, 79.0] |
| mIoU | 39.8 [38.2, 41.0] |
| multi-task v3 mIoU | 39.2 [37.6, 40.3] |
| test ECE before / after temperature scaling | 0.010 / 0.031 |

## Limitations
* Labels are from 2021, images from 2025: real change since 2021 is counted as error; built-up is over-predicted
  (user's accuracy about 43 %); trees and bare land are weak classes.
* Hydrologic soil group is a single assumed group (C) - its effect is quantified by the Sobol analysis (M6).
* Uncertainty intervals assume spatially correlated errors with a chosen correlation length (sensitivity in M4).

## Ethical considerations
Open data only; no personal data. Flood-exposure maps can affect property values - present them as screening results.
