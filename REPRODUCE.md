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

## 6. 888-instance reference evaluation

The formal evaluation code is under `src/validation/`. The current formal tables in `results/reference_annotation_evaluation/` correspond to 888 manually annotated instances across three non-overlapping subareas.

The current release candidate does not include the three source crop images referenced by the original evaluation manifest. Therefore the code is traceable and the result tables are inspectable, but a fresh local replay of this evaluation is blocked until those images are restored or deposited.

## 7. Reproducibility status

| Level | Status |
|---|---|
| Read and inspect current reported results | Ready |
| Recalculate current result totals from supplied summaries | Ready |
| Rerun external CT model with supplied derived data | Depends on environment and data permissions |
| Rerun complete mine-site DOM/point-cloud chain | Requires restricted inputs and checkpoint |
| Rerun 888-instance evaluation from raw crops | Blocked until three source crops are restored |

This wording is intentional: it prevents the homepage from claiming a one-click reproduction that the current package does not yet provide.
