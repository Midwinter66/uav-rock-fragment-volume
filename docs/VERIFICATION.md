# Reproducibility checks

This record distinguishes verification of deposited results from reruns of the analysis. The public analysis checkout used for the initial verification was [91137d5](https://github.com/Midwinter66/uav-rock-fragment-volume/tree/91137d5b92b54e6f91a7a375b5b34ac315d62cc2). The convenience entry points in the current release add subset selection and diagnostic checks without changing the measurement algorithms.

## Public inputs

- [Field observations, v1.0.0-local-field-data](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-local-field-data), [SHA-256 manifest](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/download/v1.0.0-local-field-data/SHA256SUMS.txt).
- [YOLO11m-seg checkpoint, v1.0.0-segmentation-model](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-segmentation-model), SHA-256 `9d93f950cba98012c2769391cafa95985873557b930d9279b83e6aec3f4640d6`.
- [Deposited intermediate data](../repro_data/), with checksums in `repro_data/SHA256SUMS.txt` and `repro_data/site_inventory/SHA256SUMS`.
- [Original external CT meshes](https://doi.org/10.5281/zenodo.14850374).

All six field release assets and all four checkpoint release assets were anonymously downloaded and matched their SHA-256 digests and byte counts. Both orthophoto world files agree with the raster transforms (0.01 m pixels); the study DOM is 8,783 × 21,713 pixels and the validation DOM is 7,269 × 22,729 pixels. The two LAZ blocks contain 61,641,369 and 85,080,023 points. No geographic CRS or GPS time dimension is present; the study orthophoto and point clouds use a shared local metric frame.

## Test results

| Stage | Scope | Result |
|---|---|---|
| Deposited results and checksums | Snapshot | Passed; consolidated inventory 113,082, volume-estimable subset 69,433. |
| Segmentation and mask fusion | Representative native 1024 × 1024 validation window, all three physical scales | 284 annotated references; 410 coarse predictions with 269 matches, 1,509 multiscale predictions with 272 matches. All 284 paired records match the reference table. Common matches: 263; mean mask IoU 0.789840 and 0.831563. |
| Local surface measurement and correction | Eleven selected cases from public field observations (one per six FED classes and five excluded statuses), complete mask union | All 11 gate and volume statuses agree; point-count maximum absolute difference 0. Six estimable cases: maximum raw-volume difference 8.884e-7 m³, maximum corrected-volume difference 6.102e-7 m³, sample corrected-total relative difference +1.255e-6%; maximum individual corrected relative difference 0.001428%. |
| CT correction training | Rerun from deposited 465 unshifted descriptor records, original split 326/70/69 | All 69 test ratios match exactly; CT MAPE 53.59%, 7.22%, 6.08% for raw, constant, LightGBM. |
| Table 2 and S4–S6 | Recalculation from deposited calibration records, with recorded baseline model and refitted shifted model | Passed; three totals 1,512.12, 1,035.90 and 1,580.49 m³; maximum cumulative FED-distribution difference 0.438 percentage points. |
| S7 duplicated mask cells | Recalculate from 69,433 deposited eligible masks | 1,063,014 duplicate occurrences of 52,201,513 counted cells (2.0364%). The volume-allocation summary is deposited; the public-field full reallocation was not repeated. |

The complete three-window evaluation was also rerun locally for verification: 888 reference instances, 854 single-scale matches, 860 multiscale matches, 839 common matches; all 888 paired rows agreed with the deposited table. The representative public-input check above is distinguished from that local run.

## Commands

Use the [reproduction guide](../REPRODUCE.md) for input placement and environment setup. From the repository root, run:

```bash
python scripts/check_results.py
python src/validation/evaluate_segmentation.py --image-id far_scale_id81_x819_y8190_crop1024 --device cpu --out outputs/validation_smoke
python scripts/prepare_ct_training_records.py --planes repro_data/calibration/planes465.csv.gz --out outputs/ct_records
python src/volume_measurement/train_volume_correction.py --data-dir outputs/ct_records --output-dir outputs/baseline_from_records
python scripts/analyze_calibration_sensitivity.py --planes repro_data/calibration/planes465.csv.gz --site repro_data/calibration/site_features.csv.gz --baseline repro_data/calibration/lightgbm_4feat_model.txt --out outputs/check
python scripts/reproduce_supplement.py --shifted-model outputs/check/perturbed.txt --out outputs/supplement
python scripts/check_geometry_sample.py --out outputs/geometry_smoke
```

Use fresh output directories. The last command uses the actual field data and selects only the eleven defined cases, not the total rock inventory. `--metadata-only` checks the field headers and world-file alignment without volume integration.

### Tested environments

| Step | Tested dependencies |
|---|---|
| Representative segmentation (Windows CPU) | Python 3.12.12, torch 2.9.1+cpu, Ultralytics 8.4.40, OpenCV 4.12.0, NumPy 2.2.6, Pillow 11.3.0, SciPy 1.16.3, rasterio 1.5.2 |
| Field geometry and supplementary calculations (Windows CPU) | Python 3.12.10, NumPy 2.4.3, pandas 3.0.1, SciPy 1.18.1, LightGBM 4.7.0, laspy 2.7.0, lazrs 0.9.0, rasterio 1.5.2 |
| Independent CT and statistical replay (Linux CPU) | Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, LightGBM 4.7.0 |

The full study-site segmentation, complete point integration for every candidate, original UAV network training, CT mesh reconstruction, and public-field full per-pixel volume reallocation were not rerun as part of this public-input check. The external UAV training imagery and associated labels are not distributed. The code, intermediate records, checkpoint, and field observations support the stages described in the guide; these checks do not establish independent absolute field-volume accuracy.
