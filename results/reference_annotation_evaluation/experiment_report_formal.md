# Reference annotation evaluation · Section 3.1

Three independent 1024 × 1024 px windows from a second DOM at the same mine, 10 mm/px. The 888 reference polygons are incomplete. Counts of unmatched predictions cannot establish false positives or precision. Evaluation uses one-to-one mask matching at IoU ≥ 0.50 on a 480 × 480 evaluation grid, after inference at 1024 px with confidence ≥ 0.25.

| Configuration | Candidates | Matched references | Recall | Mean IoU on common matches |
|---|---:|---:|---:|---:|
| Coarse | 1,472 | 855 | 0.963 | 0.806 |
| Three scales | 4,427 | 861 | 0.970 | 0.843 |

Both methods matched 841 references. Multiscale inference gained 20 and lost 14. Neither method matched the remaining 13. The smallest FED group contains only four references.
