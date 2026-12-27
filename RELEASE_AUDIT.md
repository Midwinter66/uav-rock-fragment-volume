# Reproducibility checks

The repository contains the fixed result snapshot used in the manuscript, with the native-grid validation inputs, complete consolidated fragment inventory, geometric measurement records, and CT/site calibration inputs.

- Native annotation evaluation: 888 reference fragments, 854 single-scale matches, 860 multiscale matches, and 839 common matches. Mean mask IoU on the common subset is 0.805013 and 0.841979, respectively.
- The three regional volume estimates are 1,512.12, 1,035.90 and 1,580.49 m³; the largest cumulative FED-distribution difference is 0.438 percentage points.
- Dataset file checksums are in `repro_data/SHA256SUMS.txt` and `repro_data/site_inventory/SHA256SUMS`. The external CT dataset and field observation links are listed in [Data and model availability](DATA_AVAILABILITY.md).

Run `python scripts/verify_current_results.py` for the committed result and input checks. See [Reproduction guide](REPRODUCE.md) for the calibration replay and the full inference and geometry entry points.

The snapshot check and calibration replay do not repeat whole-scene neural network inference or reconstruct raw surfaces. Neither provides an independent field-volume reference.
