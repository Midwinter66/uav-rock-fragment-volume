# Reproduction inputs (current manuscript, 2026-12-26)

| File / directory | Content |
|---|---|
| `calibration/planes465.csv.gz` | Lossless original derived table: 465 CT meshes × six reference-plane shifts; rock-level train/validation/test split preserved. Values derive from Čapek (2025), [Zenodo 14850374](https://doi.org/10.5281/zenodo.14850374) (CC BY 4.0), with the study's mesh scaling, grid integration, descriptors and shifts. |
| `calibration/site_features.csv.gz` | Lossless original derived table for the 69,433 volume-estimable site fragments. |
| `calibration/lightgbm_4feat_model.txt` | Current four-feature baseline model, checked against the baseline predictions in the site feature table. |
| `reference_annotation/crops/` | Three original 1024 × 1024 UAV validation windows; PNGs retain the original measured pixels. |
| `reference_annotation/annotations/` | LabelMe reference polygons for the corresponding crops (284, 297, 307; 888 total). Labels are incomplete; they support reference-instance recall and common-match mask IoU, not full-scene precision. |

The calibration inputs can be passed directly to `scripts/analyze_calibration_sensitivity.py` as documented in [REPRODUCE.md](../REPRODUCE.md). Gzip files can be read directly by pandas. Original source inputs and the separately supplied segmentation checkpoint are needed for full inference. Verify shipped file integrity against `SHA256SUMS.txt`.

See [DATA_AVAILABILITY.md](../DATA_AVAILABILITY.md) and [LICENSE_STATUS.md](../LICENSE_STATUS.md) for intended release and applicable external-source terms.
