# Result snapshots

The JSON and CSV files in this directory are compact snapshots of the result chain used by the current manuscript.

- `site_volume_results.json`: current full-DOM inventory, geometry-gate counts, volume totals and conditional uncertainty scenarios.
- `multiscale_fusion_manifest.json`: current multiscale fusion configuration and scale-level counts.
- `ct_correction_metrics.json`: held-out external CT correction-model metrics and split information.
- `ct_test_predictions.csv`: test-set predictions underlying the external CT metrics.
- `reference_annotation_evaluation/`: formal fixed-operating-point tables for the reference-annotation evaluation.

The full 113,082-row instance table and raw prediction folders are not included in this GitHub candidate. They should be deposited separately if the authors decide that the derived site data can be released.

See [calibration sensitivity](calibration_sensitivity/) for Table 2 and Tables S4–S7. The site JSON reports baseline uncertainty only.
