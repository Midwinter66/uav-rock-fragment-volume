# Data and model availability

The study author confirmed that the study data may be shared on 2026-12-26. This repository is being aligned to the current manuscript; its existing private visibility is retained for author review. Public access, licensing and persistent archive identifiers will be documented when the release is finalized.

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
| Study-site DOM and registered point clouds | Author confirms study-data sharing; full raw inputs are large and will be archived separately. No public archive or DOI yet. |
| Full 113,082-row candidate inventory, mask arrays and other derived geometry records | Included in [site_inventory](repro_data/site_inventory/README.md), with checksums; the 69,433-row final calibration subset is separate. |
| UAV training images, labels and segmentation checkpoint | Not bundled here. Confirm applicable third-party training-source and model distribution terms and archive separately. The checkpoint checksum is recorded. |
| External CT meshes (L01 and T01) | Original dataset: Čapek, D. (2025), [3D shape models of meteoroid and terrestrial rock fragments (OBJ format), v1.0](https://doi.org/10.5281/zenodo.14850374), Zenodo, CC BY 4.0. Download original files from the source repository; the derived records in this repository were reconstructed from the selected meshes with the paper's scaling and grid settings. |

Study-data sharing authorization does not by itself select a code/data license, confer third-party redistribution rights, or establish that a public archive already exists. Do not cite this private repository as an anonymous reviewer link until the authors have set the intended access route.
