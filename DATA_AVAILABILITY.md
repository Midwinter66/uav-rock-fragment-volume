# Data and model availability

## Included in this release candidate

- current experiment metadata and result-chain configuration;
- compact current summary files;
- external CT test predictions and model metrics;
- formal 888-instance evaluation tables;
- source code for the segmentation, fusion, geometry, volume and correction steps.

- Tables 2 and S4–S7 summary data and scripts for the perturbation model.

## Not included yet

| Item | Reason | Required action |
|---|---|---|
| CT and site replay inputs | Derived records and trained weights held locally | Confirm access for site features, CT splits, sample tables and baseline model |
| Study-site DOM | Large project-derived raster and possible site restrictions | Deposit in an appropriate data repository or provide reviewer-only access |
| Registered point clouds | Large derived geospatial data | Confirm ownership and repository route |
| External UAV training images and labels | Third-party/data-rights status not yet confirmed | Confirm redistribution permission before release |
| External CT meshes | Large external/reference data | Confirm source licence and cite the source dataset |
| YOLO11m-seg checkpoint | Model redistribution and training-data rights not yet confirmed | Confirm licence, then publish or provide a stable archive |
| Three 888-evaluation crops | Needed for raw replay; verified locally, excluded from this release | Confirm permission for crops and labels |
| Full 113,082-row instance table | 40.9 MB output and potentially derived site data | Deposit separately or publish a documented compressed archive |

No repository identifier, DOI, licence, embargo or access condition is invented here. These fields must be completed before public release.

## Recommended final arrangement

Use GitHub for source code, compact metadata and small result summaries. Put large rasters, point clouds, CT meshes, training data and the full instance table in a suitable research data repository or an approved restricted-access archive, and connect the two records using a release tag and persistent identifier.
