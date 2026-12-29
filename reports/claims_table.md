# Claims table
Main results of the paper and the file that holds each one.

| id | claim | evidence (file) | value | status |
|---|---|---|---|---|
| C1 | U-Net mIoU on unseen tiles (95% block CI) | `reports/v2/full_test_eval/summary.json` | 39.8 [38.2, 41.0] | supported |
| C2 | U-Net beats Random Forest (mIoU) | `reports/v2/unet_r50_9ch_v2_s42/rf_baseline.json` | RF 23.4 | supported |
| C3 | Leakage-free protocol: v2 - v1 mIoU (paired) | `reports/v2/full_test_eval/summary.json` | +1.28 pp, p=0.000 | supported |
| C4 | Multi-task head changes mIoU vs v2 (paired) | `reports/v3/multitask/full_test_eval/summary_v3.json` | -0.63 pp [-0.81, -0.45] | supported |
| C5 | Regression head reduces built-up fraction error vs class map (WorldCover ref.) | `reports/v3/multitask/full_test_eval/summary_v3.json` | -0.80 pp MAE | supported |
| C6 | Temperature scaling improves calibration on the validation tile but does not transfer to the test tiles | `reports/v4/calibration.json` | ECE validation 0.040 -> 0.014, test 0.010 -> 0.031 (T=1.12) | supported |
| C7 | Land-cover error changes catchment runoff little (correlation length 500 m only; other lengths were not run) | `reports/v4/table_m4_corrlength_sweep.csv` | median catchment 90% interval width 2.16% | supported |
| C8 | Dominant source of runoff variance per return period (Sobol ST) | `reports/v4/table_m6_sobol.csv` | P2: AMC 0.65; P10: AMC 0.59; P25: AMC 0.56; P50: AMC 0.54; P100: AMC 0.52 | supported |
| C9 | Catchment rankings are stable for present runoff but not for the 2021 -> 2025 change (Kendall tau median) | `reports/v4/table_rank_stability.csv` | current depth (P100): 0.98; +15 pp scenario increase: 0.90; 2021 -> 2025 change: 0.55 | supported |
| C10 | Growth, floods, exposure, scenarios (Urban Growth notebook) | `urban_flood/tables/paper_numbers.txt` | see file | supported |
