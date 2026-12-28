# Data and model availability

Field-data links in older code snapshots are obsolete. Use the [local-coordinate field-data release](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-local-field-data) listed below.

The original-georeferenced field-data download has been withdrawn. The replacement [local-coordinate field dataset](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-local-field-data) is publicly available under CC BY 4.0. Verify the downloaded files against the [SHA-256 manifest](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/download/v1.0.0-local-field-data/SHA256SUMS.txt). The [analysis snapshot](https://github.com/Midwinter66/uav-rock-fragment-volume/tree/e8c58c91ed21e8bf3f27795e62a43050c569813f) contains the study code and derived records.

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
| Study and validation orthophotos and registered study-area point cloud | [Public field release](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-local-field-data). Study DOM and both LAZ blocks share one metre-based Cartesian frame; validation DOM uses a separate local frame. The release removes geographic CRS and original-location metadata while preserving relative registration and scale. |
| Full 113,082-row candidate inventory, mask arrays and other derived geometry records | Included in [site_inventory](repro_data/site_inventory/README.md), with checksums; the 69,433-row final calibration subset is separate. |
| UAV training images and labels; segmentation checkpoint | Training imagery and labels are not bundled. The exact YOLO11m-seg checkpoint is available under AGPL-3.0 from [GitHub Releases](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-segmentation-model). See [model notes](models/README.md). |
| External CT meshes (L01 and T01) | Original dataset: Čapek, D. (2025), [3D shape models of meteoroid and terrestrial rock fragments (OBJ format), v1.0](https://doi.org/10.5281/zenodo.14850374), Zenodo, CC BY 4.0. Download original files from the source repository; the derived records in this repository were reconstructed from the selected meshes with the paper's scaling and grid settings. |

Keep the two orthophotos in separate directories. Only the study area has a corresponding volume inventory. The validation area supplies the three annotated windows. The deposited derived records and calibration replay remain available. See [license notes](LICENSE_STATUS.md).
