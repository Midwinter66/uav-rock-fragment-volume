# Full study-area fragment inventory (derived data)

113,082 unique consolidated candidate instances, from the frozen study-site inference and geometric measurement run used by the manuscript. These files are lossless source records or a column-selected export, not a new inference run.

- `rock_instances.json.gz`: instance IDs, bounding boxes and confidence, area, centroid and scale.
- `rock_bboxes.npz`, `rock_masks.npz`: numerical bounding boxes and binary-mask arrays keyed by the corresponding IDs.
- `fusion_manifest.json`: original fusion-run summary.
- `site_geometry.csv.gz`: per-candidate geometric screening, reference-plane diagnostics and raw 2.5D measurement fields, keyed by instance ID. The historical `correction_ratio` and `V_est_m3` columns were intentionally omitted: the manuscript uses the newer four-feature calibration, with current corrected volumes in `../calibration/site_features.csv.gz` and the calibration replay script. The source geometry table has 113,082 rows. The manuscript's final analytic subset is the 69,433 rows in the current calibration input; do not infer it merely by filtering a legacy status.

Download the [study orthophoto and registered point-cloud blocks](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-site-data) separately. The validation orthophoto is included in the same release.

`SHA256SUMS` records the exact deposited file checksums.
