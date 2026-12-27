# Result snapshots

The JSON and CSV files in this directory are compact snapshots of the result chain used by the current manuscript.

- `site_volume_results.json`: current full-DOM inventory, geometry-gate counts, volume totals and conditional uncertainty scenarios.
- `multiscale_fusion_manifest.json`: current multiscale fusion configuration and scale-level counts.
- `ct_correction_metrics.json`: held-out external CT correction-model metrics and split information.
- `ct_test_predictions.csv`: test-set predictions underlying the external CT metrics.
- `reference_annotation_evaluation/`: formal native 1024 × 1024 fixed-operating-point tables, including paired and per-subarea results.

The [study inventory](../repro_data/site_inventory/) contains 113,082 candidates. The [replacement local-coordinate field dataset](https://github.com/Midwinter66/uav-rock-fragment-volume/releases/tag/v1.0.0-local-field-data) is publicly available; see [data availability](../DATA_AVAILABILITY.md). Raw prediction folders are not included. The derived 69,433-row site features and CT replay inputs are included in [repro_data](../repro_data/).

See [calibration sensitivity](calibration_sensitivity/) for Table 2 and Tables S4–S7. The site JSON reports baseline uncertainty only.
