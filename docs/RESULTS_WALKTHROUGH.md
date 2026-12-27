# Visual audit: from UAV observation to conditional volume

Current manuscript evidence, 2026-12-26. The images are reduced review copies of the actual paper figures, not newly simulated data. The compact result checker and clean-repository-derived calibration replay passed. Full scene network inference and raw geometry were not rerun.

![Recorded measurement count flow](assets/review/measurement_flow.svg)

## 01 · Inputs and physical-scale inference

The same model processes UAV orthophoto windows of 10.24, 5.12 and 2.56 m using a fixed 1024 × 1024 input. The point cloud is registered to the DOM; external CT meshes are separate reference data. Raw counts are repeated predictions, not unique physical fragments.

![Fig. 1: Workflow](assets/workflow_overview.png)

*Fig. 1. Workflow*

![Fig. 2: Segmentation and scale setup](assets/review/fig02.jpg)

*Fig. 2. Segmentation and scale setup*

| Scale | Raw predictions | Within-scale instances |
| --- | --- | --- |
| coarse | 54,831 | 33,932 |
| medium | 102,824 | 62,607 |
| fine | 179,286 | 108,908 |

**Audit check:** Raw predictions sum to 336,941; full network inference still requires the segmentation checkpoint.

[Tiling](../src/rockseg/tiling.py) | [Segmenter](../src/rockseg/segmentation.py) | [Configuration and recorded counts](../results/multiscale_fusion_manifest.json)

## 02 · Within-scale consolidation and cross-scale deduplication

Complete duplicates retain a selected observation; compatible truncated masks are merged. The two operations are separate and the result is one final candidate inventory.

![Fig. 3: Actual retained and merged mask examples](assets/review/fig03.jpg)

*Fig. 3. Actual retained and merged mask examples*

![Fig. 9: Study-area DOM and final fused inventory](assets/review/fig09.jpg)

*Fig. 9. Study-area DOM and final fused inventory*

| Stage | Count |
| --- | --- |
| Raw predictions | 336,941 |
| Within-scale consolidation | 205,447 |
| Cross-scale deduplication | 113,082 |

**Audit check:** 336,941 → 205,447 → 113,082. The counts track algorithmic detections through processing, not field truth.

[Fusion](../src/rockseg/fusion.py) | [Pipeline](../src/rockseg/pipeline.py) | [Cascade counts](../results/multiscale_fusion_manifest.json)

## 03 · Independent reference-annotation check

The 888 references in three native 1024 × 1024 windows are incomplete. One-to-one matching uses confidence 0.25 and mask IoU 0.50. Compare IoU on exactly the same common matched fragments, not all unmatched detections.

![Fig. 7: Three validation subareas](assets/review/fig07.jpg)

*Fig. 7. Three validation subareas*

![Fig. 8: Scale-specific responses and recall by FED](assets/review/fig08.jpg)

*Fig. 8. Scale-specific responses and recall by FED*

| Subarea | References | Common | Coarse IoU | Multiscale IoU |
| --- | --- | --- | --- | --- |
| 1 | 284 | 263 | 0.790 | 0.832 |
| 2 | 297 | 283 | 0.813 | 0.843 |
| 3 | 307 | 293 | 0.811 | 0.851 |

**Audit check:** 854 vs 860 matches; 839 common, 21 gained, 15 lost, 13 neither. Common IoU 0.805013 → 0.841979.

[Native-grid evaluation](../src/validation/evaluate_segmentation.py) | [Exact validation inputs](../repro_data/reference_annotation/) | [All paired rows](../results/reference_annotation_evaluation/paired_instance_analysis_formal_operating.csv) | [FED-group metrics](../results/reference_annotation_evaluation/fed_group_metrics_formal_operating.csv)

## 04 · 2D–3D association and physical integration

Associate the final mask with registered points, fit a robust local reference plane to exterior support cells, then integrate positive surface heights on a 10 mm grid. The underside remains unobserved.

![Fig. 4: Point association and fitted reference plane](assets/review/fig04.jpg)

*Fig. 4. Point association and fitted reference plane*

![Fig. 5: Surface representation and integration](assets/review/fig05.jpg)

*Fig. 5. Surface representation and integration*

| Measurement control | Recorded setting |
| --- | --- |
| Grid | 0.01 m |
| Exterior support | 0.05–0.50 m from mask |
| Reference support cells | 0.10 m, P10 elevation |
| Minimum coverage | 0.50 |

**Audit check:** The examples are actual manuscript panels. The full site point-cloud/mesh reconstruction is not rerun by this audit.

[Geometric screening and integration](../src/volume_measurement/measure_fragments.py) | [Shape descriptors](../src/volume_measurement/shape_features.py) | [Archived parameters and status](../results/site_volume_results.json)

## 05 · Geometric screening and volume quality

The ground-like screen rejects large candidates with insufficient relief; retained candidates still require a valid plane, support and positive volume. A candidate without volume remains part of the 2D inventory.

![Fig. 10: Outcomes by FED and first unmet quality criterion](assets/review/fig10.png)

*Fig. 10. Outcomes by FED and first unmet quality criterion*

| Subset | Count |
| --- | --- |
| Final 2D | 113,082 |
| Ground-like exclusions | 11,840 |
| Retained | 101,242 |
| Retained without volume | 31,809 |
| Volume estimable | 69,433 |

**Audit check:** 113,082 = 11,840 + 101,242; 101,242 = 31,809 + 69,433. Only the estimable subset enters individual-volume statistics.

[Per-status summary](../results/site_volume_results.json) | [Screening code](../src/volume_measurement/measure_fragments.py)

## 06 · External CT calibration and reference-plane sensitivity

Rock-level split: 326 training, 70 validation, 69 held-out meshes. The baseline model uses the lowest surface plane; a second model uses upward-shift training. At zero shift, raw, constant ratio and baseline LightGBM MAPE are 53.59%, 7.22% and 6.08%.

![Fig. 6: Effect of raising the CT reference plane](assets/review/fig06.jpg)

*Fig. 6. Effect of raising the CT reference plane*

![Fig. 11: Held-out volume calibration and shift sensitivity](assets/review/fig11.png)

*Fig. 11. Held-out volume calibration and shift sensitivity*

| Shift (%) | Baseline MAPE (%) | Shift-trained MAPE (%) |
| --- | --- | --- |
| 0 | 6.08 | 18.19 |
| 10 | 10.76 | 9.45 |
| 15 | 16.61 | 7.78 |
| 20 | 22.85 | 7.56 |
| 25 | 29.22 | 9.00 |
| 30 | 35.97 | 11.84 |

**Audit check:** Fresh replay selected 159 boosting iterations and matched every saved sensitivity column. CT errors do not establish absolute site-volume accuracy.

[CT test predictions](../results/ct_test_predictions.csv) | [Bundled shift records and model](../repro_data/calibration/) | [Calibration replay](../scripts/analyze_calibration_sensitivity.py) | [Full sensitivity table](../results/calibration_sensitivity/ct_sensitivity.csv)

## 07 · Regional volumes and size distributions

Use the same 69,433 fragments and their unchanged FEDs in all three volume-weighting schemes. Normalizing each cumulative sum by its own total explains why calibration can change totals substantially while relative size statistics remain close.

![Fig. 12: Count and volume weighted FED; changes by interval](assets/review/fig12.png)

*Fig. 12. Count and volume weighted FED; changes by interval*

| Scheme | Volume (m³) | P50 (m) | P80 (m) |
| --- | --- | --- | --- |
| raw | 1,512.12 | 0.9431 | 1.4916 |
| baseline | 1,035.90 | 0.9452 | 1.4916 |
| perturbed | 1,580.49 | 0.9468 | 1.4964 |

**Audit check:** Largest normalized CDF difference 0.438 pp; shift-trained total 52.57% above baseline. Baseline expanded uncertainty 152.97 or 210.52 m³ under the two specified geometric correlation scenarios; transfer bias is not included.

[Replay inputs](../repro_data/calibration/site_features.csv.gz) | [Scenario table](../results/calibration_sensitivity/site_scenarios.csv) | [CDF-gap table](../results/calibration_sensitivity/cdf_gaps.csv) | [Uncertainty budget](../results/site_volume_results.json)

## Run the checks

```bash
python scripts/check_results.py
python scripts/analyze_calibration_sensitivity.py --planes repro_data/calibration/planes465.csv.gz --site repro_data/calibration/site_features.csv.gz --baseline repro_data/calibration/lightgbm_4feat_model.txt --out outputs/check
python scripts/visualize_results.py --output outputs/result_audit.html
```

Open the generated HTML locally for the same audit in a browser. See [REPRODUCE.md](../REPRODUCE.md) for full raw rerun requirements.
