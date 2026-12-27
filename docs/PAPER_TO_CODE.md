# Paper-to-code map

| Paper | Implementation | Evidence |
|---|---|---|
| Sections 2.2–2.3, 3.2 | [Tiling](../src/rockseg/tiling.py), [segmentation](../src/rockseg/segmentation.py), [fusion](../src/rockseg/fusion.py) | [Full DOM run](../results/multiscale_fusion_manifest.json) |
| Section 3.1, Figs. 7–8 | [Native-window validation](../src/validation/evaluate_segmentation.py) | [Paired evaluation](../results/reference_annotation_evaluation/experiment_report_formal.md) |
| Sections 2.4–2.5, 3.3 | [Geometry and integration](../src/volume_measurement/measure_fragments.py), [descriptors](../src/volume_measurement/shape_features.py) | [Site summary](../results/site_volume_results.json) |
| Sections 2.6, 3.4, Table 1 | [Build CT data](../src/volume_measurement/build_ct_dataset.py), [train baseline](../src/volume_measurement/train_volume_correction.py) | [CT predictions](../results/ct_test_predictions.csv) |
| Tables S4–S5 | [Generate plane shifts](../scripts/prepare_ct_plane_shifts.py), [compare models](../scripts/analyze_calibration_sensitivity.py) | [CT errors](../results/calibration_sensitivity/ct_sensitivity.csv), [feature coverage](../results/calibration_sensitivity/shift_coverage.csv) |
| Sections 2.7, 3.5, Tables 2 and S3 | [Regional statistics](../scripts/analyze_calibration_sensitivity.py), [uncertainty](../src/volume_measurement/measure_fragments.py) | [Volumes and quantiles](../results/calibration_sensitivity/site_scenarios.csv), [budget](../results/site_volume_results.json) |
| Tables S6–S7 | [Summary checks](../scripts/check_results.py) | [Size bins](../results/calibration_sensitivity/fed_bins.csv), [shared pixels](../results/calibration_sensitivity/overlap_summary.csv) |


For the archived input checks and executable commands, see [Reproduction guide](../REPRODUCE.md).
