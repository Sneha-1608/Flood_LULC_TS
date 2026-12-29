# Flood_LULC_TS - land cover, urban growth and flood exposure from Sentinel-1/2 (Pune, India)

Sentinel-2 -> leakage-free 7-class U-Net (LULC1-2) -> multi-task built-up fraction (LULC3) -> calibrated probabilities,
spatially-correlated map sampling, count-based SCS-CN runoff with intervals, Sobol variance decomposition (LULC4)
-> urban growth 2017-2035 and flood exposure with Sentinel-1 (Urban_Growth_Flood_Risk). Any region: one region file.

## Setup
    pip install -r requirements.txt            # exact versions of the Colab run: requirements-colab.txt
    docker build -t flood-lulc .               # CPU image: tests + table reproduction
    python -m pytest -q tests                  # unit tests (engine, sampler, Sobol, aggregation sums to 100 %)

## Reproduce the main table (seconds, no GPU)
    python scripts/reproduce_main_table.py --exp configs/exp_m4_main.yaml

## Run order (Google Colab, project on Google Drive)
| notebook | member | GPU | produces |
|---|---|---|---|
| LULC1_modified_global | 1 | - | region config, scenes, patches, labels, split |
| LULC2_modified | 2 | yes | v2 U-Net, full test evaluation with CIs, hand-off |
| LULC3_modified | 3 | yes | multi-task v3, GHSL check, sub-basin tables |
| LULC4_modified | 4 | yes | calibration, uncertainty intervals, Sobol, rank stability, packaging |
| Urban_Growth_Flood_Risk_2017-2035 | all | Y3 only | built-up 2017-2026, growth to 2035, Sentinel-1 floods, figures |

## Experiments (one file each, fixed seeds)
* `configs/exp_m3_calibration.yaml`
* `configs/exp_m4_main.yaml`
* `configs/exp_m4_probmaps.yaml`
* `configs/exp_m4_sweep.yaml`
* `configs/exp_m6_sobol.yaml`
* `configs/exp_rank_stability.yaml`

## Structure
    src/          common, dataprep, datasets, models, losses, training, inference, geospatial, floodgrowth, uncertainty
    configs/      region files, experiment files, lulc_to_hydro_params.yaml (CN lookup, soil group C assumed)
    scripts/      reproduce_main_table.py
    tests/        pytest unit tests
    reports/      claims_table.md, v2/, v3/, v4/ result tables and figures
    notebooks/ (LULC1-4, Urban_Growth_Flood_Risk), MODEL_CARD.md, CITATION.cff, LICENSE, Dockerfile

## Data and checkpoints
The train/val/test split is in `data/splits/`. Sentinel-1/2 scenes are open data (Microsoft Planetary Computer) and are re-downloaded by the notebooks. Large derived files (patches, probability maps, checkpoints, count pools) are not in git and are available from the authors on request.

Pre-audit versions of LULC1-3 and their results are kept in `legacy/` for transparency only.
