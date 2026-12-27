# Reproducing the muckpile measurements

Start in the repository root. Choose the question you want to check. The three annotation windows come from a separate blast-muckpile DOM. They test segmentation and do not supply the fragments in Table 2.

| Goal | Required inputs | Start here |
|---|---|---|
| Check the reported numbers | Repository and Python standard library | [Snapshot check](#snapshot-check) |
| Reproduce the three volume estimates and FED curves | Bundled compressed CSVs and baseline model | [Calibration replay](#calibration-replay) |
| Rebuild CT training records | Original meshes and the rock-level split | [CT reconstruction](#ct-reconstruction) |
| Repeat the mask comparison | Bundled three labelled windows and separately supplied segmentation weights | [Figures 7–8](#figures-78) |
| Rebuild site measurements | Site DOM, point clouds, inventory, gate labels and calibration files | [Site measurements](#site-measurements) |

The [data inventory](DATA_AVAILABILITY.md) lists access restrictions. The snapshot check runs with the repository alone. Calibration replay also runs with the bundled inputs once the scientific Python dependencies are installed. Write new runs under `outputs/` and keep [the reference results](results/) unchanged.

## Visual audit

Use the [visual result walkthrough](docs/RESULTS_WALKTHROUGH.md) to inspect intermediate evidence and the corresponding source files before rerunning any experiment. Generate the standalone HTML with python scripts/render_result_audit.py.

## Snapshot check

```bash
python scripts/verify_current_results.py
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
python scripts/replay_calibration.py --planes repro_data/calibration/planes465.csv.gz --site repro_data/calibration/site_features.csv.gz --baseline repro_data/calibration/lightgbm_4feat_model.txt --out outputs/check
```

The [replay script](scripts/replay_calibration.py) fits the perturbation model and checks the supplied baseline predictions against the site table. It predicts one ratio per fragment. Multiply each raw volume by its own ratio before summing. A single multiplier for the whole inventory would cancel out of the normalized distribution.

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
python scripts/build_plane_variants.py --meshes data/meshes --dataset data/ct --out outputs/ct
```

1. **Match sampling scale.** Uniformly scale mesh coordinates by the ratio of median site FED to median original CT FED (approximately 156.76 / 7.96 mm). Use the full-precision factor above. A 10 mm grid after scaling corresponds to about 0.508 mm on the original mesh. Closed reference volume scales with the cube of the factor.
2. **Keep rocks separate.** Check the original IDs as well as the split counts of 326 training, 70 validation and 69 test rocks. The baseline uses the lowest vertex as zero elevation. The target is closed volume divided by the visible-surface integral.
3. **Vary the reference plane.** Raise it by a fraction of the original maximum height and clamp negative heights to zero. Recompute the integral, descriptors and target while keeping footprint and closed volume fixed. Training and validation use 0%, 10%, 20% and 30% (1,304 and 280 records). The 15% and 25% levels are diagnostic only.
4. **Compare results.** Check `outputs/baseline/test_predictions_4feat.csv` against [the 69 CT predictions](results/ct_test_predictions.csv). The unshifted test MAPEs are 53.59% for the raw integral, 7.22% for the training-set constant and 6.08% for LightGBM. The same test rocks were reused for exploratory sensitivity analysis.

Return to [calibration replay](#calibration-replay) when the site feature table is available.

## Figures 7–8

Provide `models/segmentation_checkpoint.pt` and verify its [SHA-256](models/segmentation_checkpoint.sha256). The exact 1024 × 1024 PNGs and LabelMe annotations are bundled under `repro_data/reference_annotation/crops/` and `repro_data/reference_annotation/annotations/`. The three stems are:

```text
far_scale_id81_x819_y8190_crop1024
far_scale_id91_x2457_y9009_crop1024
far_scale_id188_x3276_y18837_crop1024
```

```bash
python src/validation/run_native_1024.py
```

The native windows span 10.24 m at 10 mm per pixel. Mask matching is performed on the original 1024 × 1024 pixel grid. At confidence ≥ 0.25 and mask IoU ≥ 0.50, compare `outputs/validation_1024/summary_1024.json` with the [reference summary](results/reference_annotation_evaluation/experiment_report_formal_operating.json).

| Check | Coarse | Multiscale |
|---|---:|---:|
| Candidates | 1,472 | 4,427 |
| Matched out of 888 | 854 | 860 |
| Mean IoU on 839 common matches | 0.805 | 0.842 |

The 21 new matches and 15 lost matches give a net gain of six. Unmatched candidates can include unlabelled fragments. Use [recall by FED group](results/reference_annotation_evaluation/fed_group_metrics_formal_operating.csv) with its sample counts.

## Site measurements

**Stages 1–2.** To rerun the full DOM, configure [MultiScaleRockDetectionPipeline](src/rockseg/pipeline.py) with the site DOM, checkpoint and [recorded fusion settings](results/multiscale_fusion_manifest.json). Call `run()` with a fresh output directory. The reference counts are 336,941 raw predictions, 205,447 within-scale instances and 113,082 final candidates. This is a Python API. The Figures 7–8 command only processes the three evaluation windows.

Download [Study_DOM.zip, BlockB.laz and BlockY.laz](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-site-data). Extract the contents of study_area/ into data/study_site/ and place both LAZ files in data/study_site/point_cloud/. Keep Validation_DOM.zip separate. The validation orthophoto is not an input to the volume estimates.

**Stages 3–4.** The [geometry script](src/volume_measurement/run_geometry_gate.py) reads these paths relative to the repository root:

```text
data/study_site/
├── DOM.tif
├── point_cloud/           BlockB.laz, BlockY.laz
├── frozen_2d_inventory/   rock_instances.json, rock_masks.npz
└── legacy_gate/           accepted_bbox.json, rejected_bbox.json
```

Use matching inventory IDs. The legacy labels support comparison with the earlier gate. Alternatively supply `--legacy-metrics` with an authorized CSV containing `instance_id` and `legacy_bbox_gate` (accepted or rejected). Use the paired model and test predictions from CT reconstruction.

```bash
python src/volume_measurement/run_geometry_gate.py --model outputs/baseline/lightgbm_4feat_model.txt --model-test outputs/baseline/test_predictions_4feat.csv --output-dir outputs/site
```

Check `outputs/site/instance_metrics.csv` and `outputs/site/summary.json`. Of 101,242 retained candidates, 69,433 met the criteria for surface integration. Excluded objects receive no volume. The aggregated [site summary](results/site_volume_results.json) cannot reconstruct the per-fragment feature table.

**Stages 5–6.** Use [calibration replay](#calibration-replay) with the separately prepared feature table. The baseline uncertainty calculation holds individual correction ratios fixed during geometric propagation. At 10 mm assumed vertical standard uncertainty, the 7.38% external CT residual proxy contributes 76.48 m³ in both correlation scenarios. With `k = 2`, the expanded uncertainties are 152.97 and 210.52 m³. These exclude unmeasured site transfer bias.

[Feature coverage](results/calibration_sensitivity/shift_coverage.csv), [size-bin volumes](results/calibration_sensitivity/fed_bins.csv) and [shared-pixel allocation](results/calibration_sensitivity/overlap_summary.csv) are supplied as summaries. The replay command does not regenerate those diagnostics. See [table definitions](results/calibration_sensitivity/README.md).
