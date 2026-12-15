# Physical-Scale-Driven 2D–3D Measurement of Rock Fragment Size Distributions and Conditional Volumes in Blast Muckpiles

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/Segmentation-YOLO11m--seg-287f8c" alt="YOLO11m-seg">
  <img src="https://img.shields.io/badge/Correction-LightGBM-365b6b" alt="LightGBM">
  <img src="https://img.shields.io/badge/Status-Manuscript%20Review-555555" alt="Manuscript Review">
</p>

This repository contains the code and small result summaries associated with the manuscript on measuring rock-block size and conditional volume from UAV-derived digital orthophotos (DOMs) and registered photogrammetric point clouds.

The workflow combines physical-scale tiling, instance consolidation, 2D–3D geometric screening, mask-constrained 2.5D visible-volume estimation, and shape-conditioned volume correction with an external CT reference set.

<p align="center">
  <img src="docs/assets/workflow_overview.png" alt="Data support and six-stage regional rock-fragment measurement workflow" width="100%">
</p>
<p align="center">
  <em>Overview of the data architecture and six-stage physical-scale-driven rock-fragment measurement workflow (adapted from the associated manuscript).</em>
</p>

> **Release status.** This repository accompanies the manuscript and holds the curated code and compact result snapshots from the current result chain. Large raw imagery, point clouds, external UAV training data, CT meshes, and the YOLO checkpoint are intentionally not included until redistribution permissions and a repository/data-archive route are confirmed.

## Quick check

Run **python scripts/verify_current_results.py** from the repository root. No GPU, weights or mine data are required to verify the reported summary statistics. For **Figure 7**, use [native-window validation](src/validation/run_native_1024.py). For **Table 2**, see [calibration replay](scripts/replay_calibration.py). Input requirements are listed in the [reproduction guide](REPRODUCE.md).

## What is included

```text
uav-rock-fragment-volume/
├── README.md
├── REPRODUCE.md
├── DATA_AVAILABILITY.md
├── LICENSE_STATUS.md
├── requirements.txt
├── environment.yml
├── docs/
│   └── assets/
│       └── workflow_overview.png
├── configs/
│   └── current_experiment.yaml
├── scripts/
│   ├── verify_current_results.py
│   ├── build_plane_variants.py
│   └── replay_calibration.py
├── src/
│   ├── rockseg/
│   ├── volume_measurement/
│   └── validation/
├── results/
│   ├── site_volume_results.json
│   ├── multiscale_fusion_manifest.json
│   ├── ct_correction_metrics.json
│   ├── ct_test_predictions.csv
│   ├── calibration_sensitivity/
│   └── reference_annotation_evaluation/
└── models/
    └── segmentation_checkpoint.sha256
```

The source tree is a curated publication copy of the current implementation. It excludes Python caches, old exploratory result chains, local absolute paths, raw mine-site files, and historical manuscript material.

## Measurement results

The reported manuscript values are tied to the experiment recorded in `configs/current_experiment.yaml`. The main current outputs are:

| Quantity | Value |
|---|---:|
| Final 2D candidates | 113,082 |
| Objects entering volume-estimability assessment | 101,242 |
| Volume-estimable objects | 69,433 |
| Raw 2.5D visible volume | 1,512.12 m³ |
| Baseline conditional volume | 1,035.90 m³ |
| Perturbation-based conditional volume | 1,580.49 m³ |
| Maximum pairwise volume-weighted FED CDF gap | 0.438 percentage points |
| Reference matches, coarse / multiscale | 855 / 861 of 888 |
| Mean IoU on 841 common matches | 0.806 / 0.843 |
| External CT meshes | 465 |
| External CT split | 326 / 70 / 69 |
| Held-out LightGBM MAPE | 6.08% |
| Baseline, fully correlated geometry, expanded uncertainty, k = 2 | ±210.52 m³ |

The three-part reference-annotation evaluation is stored under `results/reference_annotation_evaluation/`. It contains the formal operating-point tables used by the manuscript. The evaluation code is included, but the three source validation crops are not present in this release candidate and must be restored or deposited before claiming one-click replay of that evaluation.

The same 69,433 fragments enter all three weighting schemes. The two CT calibrations differ by 52.57% in aggregate volume. The uncertainty budget applies to the baseline only.

See [the calibration tables](results/calibration_sensitivity/) and [replay instructions](REPRODUCE.md). The standard-library check below can run before installing dependencies.

## Installation

The recommended environment is Python 3.10. A CUDA-enabled PyTorch installation should be selected according to the local GPU and the official PyTorch installation matrix before installing the remaining packages.

```bash
conda env create -f environment.yml
conda activate rockseg-measurement
```

From the repository root, expose the source tree before running the scientific scripts:

```bash
# Linux/macOS
export PYTHONPATH="$PWD/src"

# Windows PowerShell
$env:PYTHONPATH = "$PWD\src"
```

Alternatively:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check the bundled result tables using only the Python standard library:

```bash
python scripts/verify_current_results.py
```

## Reproduction route

The complete route is documented in [`REPRODUCE.md`](REPRODUCE.md). In brief, it has four stages:

1. Run or restore the YOLO11m-seg checkpoint and the DOM tile predictions.
2. Apply within-scale consolidation and cross-scale deduplication with the code in `src/rockseg/`.
3. Associate the final masks with the registered point cloud and apply the local reference-plane, FED-gating, surface-quality and 2.5D-volume code in `src/volume_measurement/`.
4. Build the external CT feature set, train/evaluate the LightGBM correction model, and apply the saved model to the frozen mine-site inventory.

The current outputs are supplied as evidence snapshots so that the manuscript numbers can be checked without rerunning the full DOM and point-cloud workflow. A full rerun requires the restricted input data, the trained segmentation checkpoint, current command-line paths, and the dependencies listed above.

## Code-to-paper map

| Manuscript content | Main implementation |
|---|---|
| Physical-scale tiling and segmentation | `src/rockseg/tiling.py`, `segmentation.py`, `pipeline.py`, `models.py` |
| Within-scale consolidation and cross-scale deduplication | `src/rockseg/fusion.py` |
| Point-cloud association and local geometry | `src/rockseg/validation_3d.py`, `src/volume_measurement/run_geometry_gate.py` |
| 2.5D visible volume and shape descriptors | `src/volume_measurement/shape_features.py`, `simulate_2_5d.py`, `volume_estimators.py` |
| External CT reference dataset and correction model | `build_ct_dataset.py`, `train_volume_correction.py`, `apply_volume_correction.py` |
| Reference-annotation multiscale evaluation | `src/validation/run_native_1024.py` |

## Data and model access

The repository does not currently contain the full DOM, registered point clouds, external UAV training images/annotations, CT meshes, or `best.pt`. These files are either large, derived from restricted data, or require redistribution-permission checks. See [`DATA_AVAILABILITY.md`](DATA_AVAILABILITY.md) for the release decision and the exact files still needed for full replay.

The checkpoint hash recorded in `models/segmentation_checkpoint.sha256` is provided for integrity checking only; it is not a public download link.

## Limitations of this release candidate

- The current result files are reproducible as arithmetic evidence, but the repository is not yet a completely self-contained, one-command rerun package.
- Some original scripts retain historical defaults. The current experiment must use the paths and model/result files specified in `REPRODUCE.md` rather than relying on those defaults.
- External CT test performance is an external validation result; it is not a mine-site absolute-volume accuracy claim.
- The reported regional volume and uncertainty refer to the volume-estimable subset and the stated conditional uncertainty budget.

## Citation

The repository citation file will be added after the manuscript title, author list, repository owner, license, and DOI/identifier are confirmed. Please cite the associated paper once it is published.

## License

No open-source license is asserted in this release candidate. Redistribution is blocked until the authors confirm the rights for the code, model weights, external images, annotations, CT meshes, and derived result tables. See `LICENSE_STATUS.md`.
