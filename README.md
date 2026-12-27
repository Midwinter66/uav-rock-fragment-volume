# Physical-Scale-Driven 2D–3D Measurement of Rock Fragment Size Distributions and Conditional Volumes in Blast Muckpiles

[Check the results](#quick-check) · [Reproduction guide](REPRODUCE.md) · [Paper-to-code map](#paper-to-code-map) · [Data access](DATA_AVAILABILITY.md)

A drone survey shows the exposed surfaces of a blast muckpile. It cannot show where each fragment ends beneath its neighbours. **How much does that missing geometry matter when estimating total volume and the size distribution of the fragments?**

We held the same 69,433 measurable fragments fixed and changed how we estimated their volumes. The two CT calibrations gave totals that differed by **52.57%** relative to the baseline. Across three weighting schemes, the largest gap between cumulative size distributions was only **0.438 percentage points**.

## How the measurement works

![External training data and site observations enter a six-stage workflow from segmentation to regional statistics.](docs/assets/workflow_overview.png)

1. **Detect fragments at three scales.** The same YOLO11m-seg weights process 10.24, 5.12 and 2.56 m windows from a UAV digital orthophoto map (DOM). Each input is 1024 × 1024 pixels.
2. **Consolidate masks.** Merge repeated observations within each scale and resolve duplicates across scales. This leaves 113,082 candidate masks.
3. **Check geometric support.** Link masks to the registered point cloud. Of 101,242 candidates assessed for volume estimation, 69,433 met the geometric criteria.
4. **Measure visible volume.** Integrate positive surface heights above a local plane fitted to surrounding points. Calculate four shape descriptors per fragment.
5. **Compare CT calibrations.** Train LightGBM on closed CT meshes using either the lowest mesh elevation or a set of raised reference planes. Each model predicts a separate correction ratio for each site fragment.
6. **Aggregate and compare.** Sum individual volumes and use them as weights in the size distribution. Evaluate measurement uncertainty under the baseline calibration separately.

## What changed when the calibration changed?

Footprint-equivalent diameter (FED) is the diameter of a circle with the same area as the fragment mask. P50 and P80 are the smallest diameters at which cumulative volume reaches 50% and 80%. Only the volume weights change between rows.

| Volume weights | Aggregate volume (m³) | FED P50 (m) | FED P80 (m) |
|---|---:|---:|---:|
| Raw 2.5D surface integral | 1,512.12 | 0.9431 | 1.4916 |
| Baseline CT calibration | 1,035.90 | 0.9452 | 1.4916 |
| Perturbation-based CT calibration | 1,580.49 | 0.9468 | 1.4964 |

**Why did the curves stay close?** Fragments with FED ≥ 0.50 m contributed 84.18–84.61% of volume in all three schemes. Across size bins at and above 0.50 m, the second calibration increased volumes by similar amounts (51.60–53.77%). Dividing each cumulative sum by its own total largely cancelled this common increase.

[Table 2 values](results/calibration_sensitivity/site_scenarios.csv) · [Pairwise curve gaps](results/calibration_sensitivity/cdf_gaps.csv) · [Size bins](results/calibration_sensitivity/fed_bins.csv)

### What the evidence supports

- **Mask agreement.** In three 1024 × 1024 windows from a separate blast-muckpile DOM, recall on 888 partial annotations rose from 0.962 to 0.968. Mean mask IoU rose from 0.805 to 0.842 on 839 common matches (21 gained, 15 lost). Incomplete labels preclude a full-scene precision estimate.
- **External volume accuracy.** On 69 held-out CT meshes at the baseline plane, volume MAPE was 53.59% for raw integration, 7.22% for a constant ratio and 6.08% for LightGBM. Only 24.74% of site fragments fell within all four baseline training ranges. This rose to 43.51% with perturbation training.
- **Conditional uncertainty.** For the baseline total of 1,035.90 m³, expanded uncertainty was ±152.97 m³ with independent geometric terms across fragments and ±210.52 m³ with fully correlated terms (assumed vertical standard uncertainty 10 mm, `k = 2`). This budget excludes calibration transfer bias.

The totals describe the measurable subset. All three curves share the same masks, site reference planes and FED values. Their agreement on this muckpile does not establish field accuracy.

## Visual evidence and audit

[**Open the step-by-step visual audit**](docs/RESULTS_WALKTHROUGH.md) — actual manuscript figures, stage counts, subarea metrics, calibration checks and linked implementation at every step. Generate a standalone review page with the command in the walkthrough.

## Quick check

From the repository root, run this standard-library check without a GPU or the full raw scene.

```bash
python scripts/verify_current_results.py
```

It checks reported values against bundled tables and recomputes selected statistics. The bundled [reproduction data](repro_data/README.md) also permit replaying the CT calibration scenarios from the published derived features and baseline model. The full UAV network inference still requires its checkpoint and the full scene. Follow the [reproduction guide](REPRODUCE.md).

## Paper-to-code map

| Paper | Implementation | Evidence |
|---|---|---|
| Sections 2.2–2.3, 3.2 | [Tiling](src/rockseg/tiling.py), [segmentation](src/rockseg/segmentation.py), [fusion](src/rockseg/fusion.py) | [Full DOM run](results/multiscale_fusion_manifest.json) |
| Section 3.1, Figs. 7–8 | [Native-window validation](src/validation/run_native_1024.py) | [Paired evaluation](results/reference_annotation_evaluation/experiment_report_formal.md) |
| Sections 2.4–2.5, 3.3 | [Geometry and integration](src/volume_measurement/run_geometry_gate.py), [descriptors](src/volume_measurement/shape_features.py) | [Site summary](results/site_volume_results.json) |
| Sections 2.6, 3.4, Table 1 | [Build CT data](src/volume_measurement/build_ct_dataset.py), [train baseline](src/volume_measurement/train_volume_correction.py) | [CT predictions](results/ct_test_predictions.csv) |
| Tables S4–S5 | [Generate plane shifts](scripts/build_plane_variants.py), [compare models](scripts/replay_calibration.py) | [CT errors](results/calibration_sensitivity/ct_sensitivity.csv), [feature coverage](results/calibration_sensitivity/shift_coverage.csv) |
| Sections 2.7, 3.5, Tables 2 and S3 | [Regional statistics](scripts/replay_calibration.py), [uncertainty](src/volume_measurement/run_geometry_gate.py) | [Volumes and quantiles](results/calibration_sensitivity/site_scenarios.csv), [budget](results/site_volume_results.json) |
| Tables S6–S7 | [Summary checks](scripts/verify_current_results.py) | [Size bins](results/calibration_sensitivity/fed_bins.csv), [shared pixels](results/calibration_sensitivity/overlap_summary.csv) |

## Repository guide

| Directory | Contents |
|---|---|
| [src](src/) | Segmentation, mask fusion, geometric measurement and annotation matching |
| [scripts](scripts/) | Snapshot checks, CT variants and calibration replay |
| [configs](configs/) | Experiment settings and input paths |
| [results](results/) | Compact CSV and JSON tables for the paper |
| [repro_data](repro_data/) | Three native evaluation crops and annotations, CT shift records, site features and baseline LightGBM model |
| [models](models/) | Segmentation checkpoint checksum and access notes |
| [docs](docs/) | Workflow illustration |

## Access and citation

Download the [study and validation orthophotos and both registered point-cloud blocks](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-site-data) from GitHub Releases. These field data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The repository includes the [full derived inventory](repro_data/site_inventory/), validation annotations, CT-derived calibration inputs and analysis results. The [original CT meshes](https://doi.org/10.5281/zenodo.14850374) are available from Zenodo. See the [data inventory](DATA_AVAILABILITY.md) for input requirements and the [license notes](LICENSE_STATUS.md) for terms. The external training imagery and segmentation checkpoint are not included.

When referring to these results, use the manuscript title above and record the Git commit used for the analysis.
