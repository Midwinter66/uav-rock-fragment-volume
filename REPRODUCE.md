# Reproduction guide

This guide distinguishes between checking the frozen current results and rerunning the complete measurement chain.

## 1. Verify the frozen result snapshot

Run:

```bash
python scripts/verify_current_results.py
```

The check reads the small JSON/CSV files in `results/` and verifies the reported counts, volume sums, CT split and uncertainty against the current experiment record. It does not claim that the original UAV and point-cloud processing has been rerun.

## 2. Required private or separately deposited inputs

The following inputs are required for a complete rerun and are not included in this release candidate:

- the study-site DOM and its georeferencing metadata;
- registered point-cloud blocks used by the current gate run;
- the trained YOLO11m-seg checkpoint `best.pt`;
- external UAV rock images and annotations used for segmentation training;
- the three source crops used by the 888-instance reference-annotation evaluation;
- the T01/L01 external CT mesh files and the associated redistribution permission.

Do not substitute old README results or the historical V5/S1C folders for these current inputs.

## 3. Environment

Create the Python 3.10 environment from `environment.yml` or install `requirements.txt`. The model-training and raster/point-cloud steps require the corresponding native dependencies and, for practical runtimes, a compatible GPU environment.

From the repository root, set `PYTHONPATH` to the local source directory before invoking the scientific scripts:

```bash
# Linux/macOS
export PYTHONPATH="$PWD/src"

# Windows PowerShell
$env:PYTHONPATH = "$PWD\src"
```

Before a full run, verify that the following imports succeed:

```bash
python -c "import cv2, lightgbm, numpy, pandas, rasterio, scipy, torch, trimesh, ultralytics"
```

## 4. External CT feature set and LightGBM correction

The current external correction chain uses the current scale factor recorded in `configs/current_experiment.yaml` and the feature/model scripts in `src/volume_measurement/`.

The conceptual order is:

```text
CT meshes
  -> build_ct_dataset.py
  -> four shape descriptors and r = V_ref / V_2.5D
  -> train_volume_correction.py
  -> held-out predictions and LightGBM metrics
```

Use explicit `--data-dir`, `--output-dir`, `--model-test` and related path arguments. Do not rely on the historical default directories embedded in older scripts.

## 5. Mine-site inventory and geometry gate

The current mine-site result is based on the frozen 2D inventory and the local-mask/ground-plane geometry run. The relevant implementation is:

```text
src/rockseg/
  tiling.py, segmentation.py, fusion.py, validation_3d.py, volume.py

src/volume_measurement/
  run_geometry_gate.py
  shape_features.py
  apply_volume_correction.py
```

The gate script has historical defaults. For a current replay, pass the current frozen inventory, current point-cloud/DOM paths, current LightGBM model and current output directory explicitly. If using the legacy metrics bridge, pass it explicitly and record that choice in the run log.

## 6. Figure 7 and the 888 reference polygons

Place the three authorized 1024 px PNGs in data/reference_annotation/crops/ and matching LabelMe JSONs in data/reference_annotation/annotations/. Use the IDs in src/validation/run_native_1024.py. Provide models/segmentation_checkpoint.pt and set PYTHONPATH as above. Run from the repository root.

    python src/validation/run_native_1024.py

Compare outputs/validation_1024/summary_1024.json with results/reference_annotation_evaluation/. Use matched references and common-mask IoU. Incomplete annotations prevent estimating full-scene precision. The companion evaluate_multiscale.py supplies matching utilities. Do not resize the inputs to 960 px.

## 7. CT sensitivity and Table 2

Use the original rock-level split (326/70/69). The scale factor is 19.696184871503984 and the grid spacing is 10 mm. With authorized meshes in data/meshes/T01 and L01, and the baseline samples.csv and splits.json in data/ct, rebuild the six shifts.

    python scripts/build_plane_variants.py --meshes data/meshes --dataset data/ct --out outputs/ct

For the following step, provide the baseline four-feature model and the frozen site_features.csv. This file contains a unique instance_id, FED_m, V_replay (raw cubic metres), V_est_m3 (baseline cubic metres), H_std_norm, fill_ratio, solidity and compactness for each of 69,433 objects.

    python scripts/replay_calibration.py --planes outputs/ct/planes465.csv --site data/site_features.csv --baseline models/volume_correction/lightgbm_current.txt --out outputs/check

Compare ct_sensitivity.csv, site_scenarios.csv and cdf_gaps.csv with results/calibration_sensitivity/. LightGBM 4.7.0 selected iteration 159. Only shifts of 0, 10, 20 and 30 percent enter training and validation. The 69 held-out rocks were reused in exploratory diagnostics. Maximum CDF gaps are percentage points, computed after aggregating ties.

The standalone verification reads included tables. Fresh inference and retraining require external inputs. No raw site data or model weights are bundled.
