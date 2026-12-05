# Release candidate audit

Prepared from the current paper result chain on 2026-12-01.

## Included source groups

- `src/rockseg/`: current tiling, segmentation, fusion, point-cloud and volume modules.
- `src/volume_measurement/`: current CT feature, LightGBM, geometry-gate and correction modules selected for the manuscript chain.
- `src/validation/`: formal reference-annotation multiscale evaluation and replay helpers.
- `configs/current_experiment.yaml`: the current experiment record and source-of-truth pointers.

## Excluded deliberately

- current manuscript and supplementary Word files;
- historical exploratory scripts and old result chains;
- Python caches and local editor files;
- full DOM and registered point clouds;
- external UAV images and annotations;
- external CT meshes;
- the YOLO checkpoint itself;
- the full 113,082-row instance table;
- the three validation crop images still needed for a fresh 888-instance replay.

## Verification performed

- `scripts/verify_current_results.py` passed against the included snapshots.
- Python syntax compilation passed for the selected source files.
- Unused `Ridge_4feat` outputs and training branch removed to match Table 1 of the manuscript.
- Private GitHub repository `Midwinter66/uav-rock-fragment-volume` initialized for author and advisor review.

## Open decisions before publication

1. Confirm authorship, repository name and code/data licences.
2. Decide which large inputs can be public and which require reviewer-only access.
3. Restore the three 888-evaluation crops or document their access route.
4. Parameterize the remaining historical script defaults and run a clean-environment smoke test.
5. Add a final citation file and persistent release identifier.
