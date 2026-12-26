# Reference annotation evaluation · Section 3.1

Three independent 1024 × 1024 px windows from a separate blast-muckpile DOM, 10 mm/px. The 888 reference polygons are incomplete. Counts of unmatched predictions cannot establish false positives or precision. Evaluation uses one-to-one mask matching at IoU ≥ 0.50 on the original 1024 × 1024 pixel grid, after inference at 1024 px with confidence ≥ 0.25.

| Configuration | Candidates | Matched references | Recall | Mean IoU on common matches |
|---|---:|---:|---:|---:|
| Coarse | 1,472 | 854 | 0.962 | 0.805 |
| Three scales | 4,427 | 860 | 0.968 | 0.842 |

Both methods matched 839 references. Multiscale inference gained 21 and lost 15. Neither method matched the remaining 13. The smallest FED group contains only four references.
