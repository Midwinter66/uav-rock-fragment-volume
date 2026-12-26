# Release candidate audit

Aligned to the current manuscript on 2026-12-26. The original December 15 release and earlier evaluation remain in Git history.

- The reference annotation evaluation uses the native 1024 × 1024 grid: 888 references, 854/860 matches, 839 common matches, 21 gains and 15 losses, common-mask mean IoU 0.805013 → 0.841979.
- Per-instance rows, FED-group table and three subarea results match the archived native-grid result; Figures 7–8 and the current manuscript use this evaluation.
- The original derived calibration records, current baseline model and site-feature table are included, together with the three native validation crops and reference annotations.
- The workflow illustration is the current approved Figure 1. Full original manuscript DOCX, author materials, credentials, old exploratory results, full raw scene and external training/model files are deliberately excluded.

Verification: run `python scripts/verify_current_results.py` and the bundled-input calibration replay in [REPRODUCE.md](REPRODUCE.md). These are compact result checks and derived-data replay, not fresh full-scene inference or independent field-volume validation.

The study author confirmed data sharing; code/data reuse terms, separate full-scene deposit, final persistent identifier and public/reviewer access still need to be set. Existing repository visibility is retained.
