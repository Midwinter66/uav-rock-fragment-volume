# Data and model availability

Download the [field observations](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-site-data) from GitHub Releases. The [analysis snapshot](https://github.com/Midwinter66/uav-rock-fragment-volume/tree/a68a979bfd2de8d9748d81ae2b14f1125bb25974) contains the study code and derived records.

## Included in the current repository

- Exact native-resolution evaluation: three 1024 × 1024 UAV crops and their 888 reference polygons, paired-instance table, FED-group and subarea results.
- CT calibration: derived plane-shift records for 465 closed meshes (six diagnostic shifts), the baseline LightGBM model, and held-out CT predictions.
- Site calibration replay: derived features for the 69,433 volume-estimable fragments, including the original FED, raw integral and baseline volumes; compressed losslessly.
- Full 113,082-row candidate inventory, mask arrays and per-candidate geometric measurements.
- Source code, current configuration, compact results and executable verification/replay scripts.

See [input details and checksums](repro_data/README.md) and [reproduction instructions](REPRODUCE.md).

## Full inputs and separate deposition

| Item | Access / current status |
|---|---|
| Study and validation orthophotos and registered study-area point cloud | [Release v1.0.0-site-data](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-site-data): Study_DOM.zip, Validation_DOM.zip, BlockB.laz, BlockY.laz and SHA256SUMS.txt. |
| Full 113,082-row candidate inventory, mask arrays and other derived geometry records | Included in [site_inventory](repro_data/site_inventory/README.md), with checksums; the 69,433-row final calibration subset is separate. |
| UAV training images, labels and segmentation checkpoint | Not bundled here. Confirm applicable third-party training-source and model distribution terms and archive separately. The checkpoint checksum is recorded. |
| External CT meshes (L01 and T01) | Original dataset: Čapek, D. (2025), [3D shape models of meteoroid and terrestrial rock fragments (OBJ format), v1.0](https://doi.org/10.5281/zenodo.14850374), Zenodo, CC BY 4.0. Download original files from the source repository; the derived records in this repository were reconstructed from the selected meshes with the paper's scaling and grid settings. |

Keep the two orthophotos in separate directories. Only the study area has a corresponding volume inventory. The validation area supplies the three annotated windows. Verify downloads against SHA256SUMS.txt. The four field data downloads are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [license notes](LICENSE_STATUS.md).
