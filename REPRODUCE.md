# Reproducing the muckpile measurements

Start in the repository root. Choose the question you want to check. The three annotation windows come from a separate blast-muckpile DOM. They test segmentation and do not supply the fragments in Table 2.

| Goal | Required inputs | Start here |
|---|---|---|
| Check the reported numbers | Repository and Python standard library | [Snapshot check](#snapshot-check) |
| Reproduce the three volume estimates and FED curves | Bundled compressed CSVs and baseline model | [Calibration replay](#calibration-replay) |
| Rebuild CT training records | Original meshes and the rock-level split | [CT reconstruction](#ct-reconstruction) |
| Retrain the UAV segmentation model | Released training and validation tiles, polygon labels and training configuration | [UAV segmentation training](#retrain-the-uav-segmentation-model) |
| Repeat the mask comparison | Bundled three labelled windows and separately supplied segmentation weights | [Figures 7–8](#figures-78) |
| Rebuild site measurements | Site DOM, point clouds, inventory, gate labels and calibration files | [Site measurements](#site-measurements) |

The [data inventory](DATA_AVAILABILITY.md) lists access restrictions. The snapshot check runs with the repository alone. Calibration replay also runs with the bundled inputs once the scientific Python dependencies are installed. Write new runs under `outputs/` and keep [the reference results](results/) unchanged.

## Visual audit

Use the [visual result walkthrough](docs/RESULTS_WALKTHROUGH.md) to inspect intermediate evidence and the corresponding source files before rerunning any experiment. Generate the standalone HTML with python scripts/visualize_results.py.

## Snapshot check

```bash
python scripts/check_results.py
```

Look for `Snapshot verification passed.` The script checks reported counts, mean IoU, FED groups, subarea results, and other headline statistics. It counts matched references, computes mean IoU on common matches and sums size-bin volumes. For quantities such as expanded uncertainty it checks saved values against manuscript numbers. It does not run the networks or reconstruct surfaces.

## Environment for reruns

```bash
conda env create -f environment.yml
conda activate rockseg-measurement
```

The [environment](environment.yml) uses Python 3.10 and [requirements.txt](requirements.txt). Set the source path in the same shell before running the commands below.

**PowerShell**

```powershell
$env:PYTHONPATH = "$PWD\src"
```

**Linux or macOS**

```bash
export PYTHONPATH="$PWD/src"
```

Record the commit and installed versions when comparing runs. The perturbation replay used LightGBM 4.7.0. The dependency ranges allow other versions.

## Retrain the UAV segmentation model

Download and extract the [UAV segmentation training dataset](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/download/v1.0.0-uav-training-data/RockSeg_UAV_Training_Dataset.zip). Its SHA-256 is `bf7b6af3bf0e387bfd99ecd591656755faf542359a4488f89ca3dddc4cd2ef07`, also listed on the [release page](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-uav-training-data).

| Path in the extracted ZIP | Use |
|---|---|
| `source_images/` and `source_mapping.csv` | Inspect the 10 source photographs and trace each tile and label to its source photograph. The training script reads the tiles directly. |
| `images/train/` and `labels/train/` | Train on the 39 image tiles and their corresponding YOLO segmentation labels. |
| `images/val/` and `labels/val/` | Run the training-time validation on the 7 image tiles and their corresponding labels. |
| `data.yaml`, `train_config.yaml` and `train.py` | Define the relative dataset paths, model training settings and training entry point. |

Each label file shares its base name with the image in the same split. It contains one row per rock polygon, with class `0` followed by normalized vertex coordinates. The tiles are 1280 × 1280 pixels and the training input size is 1024 × 1024 pixels. Four source photographs contributed tiles to both splits. The 7 validation tiles are used during model training. For evaluation on the three independently annotated field windows, use [Figures 7–8](#figures-78).

Run the following from the **extracted dataset folder** in a Python environment with PyTorch configured for your hardware:

```bash
python -m pip install ultralytics==8.4.40
python train.py
```

`train.py` starts from Ultralytics' pretrained `yolo11m-seg.pt`. To replay the manuscript's inference and evaluation with the released trained model, use the separately published checkpoint linked in [Figures 7–8](#figures-78).

## Calibration replay

**Question.** How do two models trained with different CT reference planes change the volume assigned to the same site fragments?

These inputs are bundled in this repository; use the following paths.

| Path | Required contents |
|---|---|
| `repro_data/calibration/planes465.csv.gz` | Six rows per CT rock, one per plane shift. Include `sample_id`, `split`, `pct`, `true`, `raw`, `target` and the four descriptors. |
| `repro_data/calibration/site_features.csv.gz` | 69,433 unique `instance_id` values, `FED_m`, `V_replay` (raw m³), `V_est_m3` (baseline m³) and the four descriptors. |
| `repro_data/calibration/lightgbm_4feat_model.txt` | The baseline model from the same split used to generate the site estimates. |

The model inputs, in order, are `H_std_norm` (relative height dispersion), `fill_ratio` (volume filling ratio), `solidity` (footprint solidity) and `compactness` (normalized boundary length).

```bash
python scripts/analyze_calibration_sensitivity.py --planes repro_data/calibration/planes465.csv.gz --site repro_data/calibration/site_features.csv.gz --baseline repro_data/calibration/lightgbm_4feat_model.txt --out outputs/check
```

The [replay script](scripts/analyze_calibration_sensitivity.py) fits the perturbation model and checks the supplied baseline predictions against the site table. It predicts one ratio per fragment. Multiply each raw volume by its own ratio before summing. A single multiplier for the whole inventory would cancel out of the normalized distribution.

To calculate a cumulative curve, group equal FED values, sort by FED and divide cumulative volume by total volume for that scheme. P50 and P80 are the first diameters reaching 0.50 and 0.80. Compare unrounded values before rounding for display.

| Output in `outputs/check/` | Expected comparison |
|---|---|
| [site_scenarios.csv](results/calibration_sensitivity/site_scenarios.csv) | Raw, baseline and perturbed totals of 1,512.12, 1,035.90 and 1,580.49 m³. P50 spans 0.9431–0.9468 m and P80 spans 1.4916–1.4964 m. |
| [cdf_gaps.csv](results/calibration_sensitivity/cdf_gaps.csv) | Maximum gaps of 0.149, 0.336 and 0.438 percentage points for raw–baseline, baseline–perturbed and raw–perturbed. |
| [ct_sensitivity.csv](results/calibration_sensitivity/ct_sensitivity.csv) | At 20% shift, volume MAPE is 22.85% for baseline and 7.56% for perturbation training. At 0% it is 6.08% and 18.19%, respectively. |
| `perturbed.txt` | The reference run selected 159 boosting iterations. |

The 52.57% change uses the **baseline** total as its denominator. It compares calibration assumptions. Neither total has an independent site volume reference.

## CT reconstruction

Use the T01 and L01 OBJ groups from the [external CT dataset](https://doi.org/10.5281/zenodo.14850374) in `data/meshes/T01/` and `data/meshes/L01/`. Use fresh output paths. If you already have the original `samples.csv` and `splits.json` in `data/ct/`, skip the first command.

```bash
python src/volume_measurement/build_ct_dataset.py --source-root data/meshes --grid-res-mm 10 --scale-factor 19.696184871503984 --output-dir data/ct
python src/volume_measurement/train_volume_correction.py --data-dir data/ct --output-dir outputs/baseline
python scripts/prepare_ct_plane_shifts.py --meshes data/meshes --dataset data/ct --out outputs/ct
```

1. **Match sampling scale.** Uniformly scale mesh coordinates by the ratio of median site FED to median original CT FED (approximately 156.76 / 7.96 mm). Use the full-precision factor above. A 10 mm grid after scaling corresponds to about 0.508 mm on the original mesh. Closed reference volume scales with the cube of the factor.
2. **Keep rocks separate.** Check the original IDs as well as the split counts of 326 training, 70 validation and 69 test rocks. The baseline uses the lowest vertex as zero elevation. The target is closed volume divided by the visible-surface integral.
3. **Vary the reference plane.** Raise it by a fraction of the original maximum height and clamp negative heights to zero. Recompute the integral, descriptors and target while keeping footprint and closed volume fixed. Training and validation use 0%, 10%, 20% and 30% (1,304 and 280 records). The 15% and 25% levels are diagnostic only.
4. **Compare results.** Check `outputs/baseline/test_predictions_4feat.csv` against [the 69 CT predictions](results/ct_test_predictions.csv). The unshifted test MAPEs are 53.59% for the raw integral, 7.22% for the training-set constant and 6.08% for LightGBM. The same test rocks were reused for exploratory sensitivity analysis.

To retrain the baseline correction from the deposited CT descriptor records without reconstructing every mesh, run:
```bash
python scripts/prepare_ct_training_records.py --planes repro_data/calibration/planes465.csv.gz --out outputs/ct_records
python src/volume_measurement/train_volume_correction.py --data-dir outputs/ct_records --output-dir outputs/baseline_from_records
```
This uses the same 465 unshifted CT records and original rock-level partition. It tests the calibration training step, not CT surface reconstruction.

Return to [calibration replay](#calibration-replay) when the site feature table is available.

## Figures 7–8

Download the [segmentation checkpoint](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-segmentation-model), place it at `models/segmentation_checkpoint.pt` and verify its [SHA-256](models/segmentation_checkpoint.sha256). The exact 1024 × 1024 PNGs and LabelMe annotations are bundled under `repro_data/reference_annotation/crops/` and `repro_data/reference_annotation/annotations/`. The three stems are:

```text
far_scale_id81_x819_y8190_crop1024
far_scale_id91_x2457_y9009_crop1024
far_scale_id188_x3276_y18837_crop1024
```

```bash
python src/validation/evaluate_segmentation.py
```

For a faster smoke test, evaluate only the first window with CPU inference and a separate output directory:
```bash
python src/validation/evaluate_segmentation.py --image-id far_scale_id81_x819_y8190_crop1024 --device cpu --out outputs/validation_smoke
```
The one-window test processes all three physical scales and the same fusion and matching functions. It is not the full three-window evaluation.

The native windows span 10.24 m at 10 mm per pixel. Mask matching is performed on the original 1024 × 1024 pixel grid. At confidence ≥ 0.25 and mask IoU ≥ 0.50, compare `outputs/validation_1024/summary_1024.json` with the [reference summary](results/reference_annotation_evaluation/experiment_report_formal_operating.json).

| Check | Coarse | Multiscale |
|---|---:|---:|
| Candidates | 1,472 | 4,427 |
| Matched out of 888 | 854 | 860 |
| Mean IoU on 839 common matches | 0.805 | 0.842 |

The 21 new matches and 15 lost matches give a net gain of six. Unmatched candidates can include unlabelled fragments. Use [recall by FED group](results/reference_annotation_evaluation/fed_group_metrics_formal_operating.csv) with its sample counts.

## Site measurements

**Stages 1–2.** Download the [local-coordinate field observations](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-local-field-data) and verify each asset against the [SHA-256 manifest](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/download/v1.0.0-local-field-data/SHA256SUMS.txt). Extract the **contents** of the `study_area/` folder from `Study_DOM.zip` so that `data/study_site/DOM.tif` and `data/study_site/DOM.tfw` exist directly at those paths (not in a nested folder). Put `BlockB.laz` and `BlockY.laz` in `data/study_site/point_cloud/`. Extract the contents of `validation_area/` from `Validation_DOM.zip` into a separate directory; it is not part of the study-area volume inventory. The original-georeferenced download has been withdrawn. The current bundled inventory and derived calibration records support the snapshot and replay checks without those files.

With the matching segmentation checkpoint available locally, inspect the study configuration and run the 2D pipeline:

```bash
python scripts/segment_study_area.py --show-config
python scripts/segment_study_area.py --output outputs/site_2d
```

The recorded results are 336,941 raw predictions, 205,447 within-scale instances and 113,082 consolidated candidates. The script uses the settings in [the fusion manifest](results/multiscale_fusion_manifest.json), not the generic pipeline defaults.

**Stages 3–4.** To repeat the geometric measurements on the exact frozen masks, use the deposited inventory directly, without repeating segmentation or decompressing the archived JSON and CSV:

```bash
python src/volume_measurement/measure_fragments.py --inventory-dir repro_data/site_inventory --legacy-metrics repro_data/site_inventory/site_geometry.csv.gz --output-dir outputs/site
```

The default model and held-out prediction file are the bundled baseline LightGBM and its 69 CT test predictions. To use a newly reconstructed CT model, pass `--model outputs/baseline/lightgbm_4feat_model.txt --model-test outputs/baseline/test_predictions_4feat.csv`. The legacy labels are used only for comparison, not as new geometric measurements.

For a bounded geometry smoke test instead of the full inventory:
```bash
python scripts/check_geometry_sample.py --out outputs/geometry_smoke
```
This selects one estimable fragment in each of six FED classes and one in each of five excluded statuses. It decodes the released LAZ blocks and uses the complete deposited mask union but retains only the points needed for the eleven selected queries. It checks metadata, reruns geometric screening and volume integration, applies the baseline model, and reports per-fragment differences. The sample totals are not the whole-site volumes. Use `--metadata-only` for the header and world-file check alone.

Check `outputs/site/instance_metrics.csv` and `outputs/site/summary.json`. Of 101,242 retained candidates, 69,433 met the criteria for surface integration. Excluded objects receive no volume. The aggregate summary cannot reconstruct the per-fragment feature table. Use a fresh output directory and keep the deposited data unchanged.

**Stages 5–6.** Use [calibration replay](#calibration-replay) with the separately prepared feature table. The baseline uncertainty calculation holds individual correction ratios fixed during geometric propagation. At 10 mm assumed vertical standard uncertainty, the 7.38% external CT residual proxy contributes 76.48 m³ in both correlation scenarios. With `k = 2`, the expanded uncertainties are 152.97 and 210.52 m³. These exclude unmeasured site transfer bias.

After calibration replay, recompute feature coverage, size-bin volumes and the duplicate grid-cell count:
```bash
python scripts/reproduce_supplement.py --shifted-model outputs/check/perturbed.txt --out outputs/supplement
```
The separate [shared-pixel volume allocation](results/calibration_sensitivity/overlap_summary.csv) is supplied as a result summary. Recomputing its volume reallocation independently requires rerunning the affected per-fragment surfaces on the full field inputs; the public helper above verifies the duplicate count but does not claim to repeat that reallocation. See [table definitions](results/calibration_sensitivity/README.md).
