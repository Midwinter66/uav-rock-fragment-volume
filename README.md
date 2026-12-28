# RockSeg

**Physical-Scale-Driven 2D–3D Measurement of Rock Fragment Size Distributions and Conditional Volumes in Blast Muckpiles**

This repository contains the code accompanying the manuscript “Physical-Scale-Driven 2D–3D Measurement of Rock Fragment Size Distributions and Conditional Volumes in Blast Muckpiles”, prepared for double-anonymized peer review.

RockSeg measures exposed rock fragments from UAV orthophotos and registered point clouds. It combines multiscale instance segmentation, mask consolidation, local surface integration and CT-based volume calibration.

[Data and models](#data-and-models) · [Quick start](#quick-start) · [Results](#results) · [Reproduction guide](REPRODUCE.md) · [Paper-to-code map](docs/PAPER_TO_CODE.md)

![Measurement workflow using UAV images, point clouds and external CT meshes](https://raw.githubusercontent.com/Midwinter66/uav-rock-fragment-volume/58ac38789932320eb2dedffc898d85b3e01df761/docs/assets/workflow_overview.png)

## Data and models

| Resource | Access |
|---|---|
| Field orthophotos and registered point clouds | [Local-coordinate field dataset](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-local-field-data) · [SHA-256 manifest](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/download/v1.0.0-local-field-data/SHA256SUMS.txt) |
| UAV segmentation training dataset | [Download the ZIP](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/download/v1.0.0-uav-training-data/RockSeg_UAV_Training_Dataset.zip) · [Training instructions](REPRODUCE.md#retrain-the-uav-segmentation-model) |
| Segmentation checkpoint | [Download YOLO11m-seg weights](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-segmentation-model) · [SHA-256](models/segmentation_checkpoint.sha256) |
| Validation crops and reference masks | [Three annotated windows](repro_data/reference_annotation/) |
| Consolidated site inventory | [113,082 candidate fragments and geometric measurements](repro_data/site_inventory/) |
| CT calibration inputs and model | [Derived features, plane shifts and baseline model](repro_data/calibration/) |
| Original external CT meshes | [Zenodo dataset](https://doi.org/10.5281/zenodo.14850374) |

The training ZIP contains 10 source UAV photographs with identifying metadata removed, 39 training tiles, 7 training-time validation tiles, and matching YOLO polygon labels. Use the source photographs and the included mapping to trace each tile to its source. To retrain the model, use the existing tile and label splits with the bundled configuration. The three annotated field windows listed separately above are used for the manuscript's segmentation evaluation.

The field data are available in local metric coordinates under CC BY 4.0. Field-data links in older code snapshots are obsolete. Use the local-coordinate release linked above. See [license notes](LICENSE_STATUS.md) for the separate software, model and data terms.

## Quick start

Clone the repository and verify the archived measurements using Python, without a GPU:

~~~bash
git clone https://github.com/Midwinter66/uav-rock-fragment-volume.git
cd uav-rock-fragment-volume
python scripts/check_results.py
~~~

For calibration replay, create the scientific Python environment:

~~~bash
conda env create -f environment.yml
conda activate rockseg-measurement
python scripts/analyze_calibration_sensitivity.py --planes repro_data/calibration/planes465.csv.gz --site repro_data/calibration/site_features.csv.gz --baseline repro_data/calibration/lightgbm_4feat_model.txt --out outputs/check
~~~

Generate an HTML walkthrough of the measurement stages from the bundled figures and tables:

~~~bash
python scripts/visualize_results.py --output outputs/results.html
~~~

See [REPRODUCE.md](REPRODUCE.md) for complete instructions to reconstruct CT calibration, evaluate segmentation and rerun site geometry. The full site rerun requires the field observations and checkpoint; the archived result check does not repeat network inference.

## Results

| Measurement | Value |
|---|---:|
| Consolidated candidate masks | 113,082 |
| Fragments meeting volume-estimation criteria | 69,433 |
| Mean mask IoU on 839 common matches | 0.805 → 0.842 |
| Held-out CT volume MAPE (raw / constant / LightGBM) | 53.59% / 7.22% / 6.08% |
| Baseline calibrated conditional volume | 1,035.90 m³ |
| Maximum difference between cumulative volume-weighted FED curves | 0.438 percentage points |

![External CT calibration performance and reference-plane sensitivity](https://raw.githubusercontent.com/Midwinter66/uav-rock-fragment-volume/e161a8285fe94bdfb94b6c613c3f723a7612c44a/docs/assets/review/fig11.png)

![Cumulative fragment-size distributions and volume sensitivity](https://raw.githubusercontent.com/Midwinter66/uav-rock-fragment-volume/e161a8285fe94bdfb94b6c613c3f723a7612c44a/docs/assets/review/fig12.png)

The external CT calibration does not establish absolute field-volume accuracy. The three volume scenarios use the same measurable rock inventory; their totals and normalized size distributions describe that subset.

[View the step-by-step results](docs/RESULTS_WALKTHROUGH.md) · [Result tables](results/) · [Measurement code map](docs/PAPER_TO_CODE.md) · [Verification details](docs/VERIFICATION.md)

## Repository structure

~~~text
configs/                 Measurement settings
scripts/                 Inference, calibration, verification and visualization
src/
  rockseg/               Physical-scale tiling, segmentation and mask fusion
  validation/            Reference-mask matching and segmentation evaluation
  volume_measurement/    Local-plane integration and CT volume calibration
repro_data/              Derived features, reference annotations and inventory
results/                 Archived numerical results used in the manuscript
models/                  Model access and checksum
docs/                    Workflow, figures and reproduction evidence
~~~

## Citation and license

If you use this work, refer to the manuscript title above, cite the original [CT dataset](https://doi.org/10.5281/zenodo.14850374) when appropriate, and record the repository commit used for analysis. The manuscript is being prepared for submission; publication details will be added when available.

Source code and segmentation weights are distributed under [AGPL-3.0](LICENSE). Field data, derived records and third-party materials have separate terms; see [license notes](LICENSE_STATUS.md).
