# Group 12 — C4 PatchCore and SPADE Results

## Final package version
V2 — Official SubspaceAD AUPRO evaluator

## This package supersedes the old ZIP
All old summaries containing the previous PRO implementation were removed.
The official SubspaceAD AUPRO protocol is used for every final PRO value:
- FPR limit: 0.3
- 300 FPR-spaced thresholds
- 8-connectivity
- boundary interpolation at FPR = 0.3
- normalized trapezoidal area

## Final Table 1 file
`experiment_audit_seed42/23_final_table1_patchcore_spade_seed42_official_aupro_vs_cvpr.csv`

This is the only final 12-row Table 1 result file:
- 2 methods: PatchCore and SPADE
- 2 datasets: MVTec AD and VisA
- 3 shots: 1 / 2 / 4
- four metrics: I-AUROC, I-AUPR, P-AUROC, PRO

## Kept evidence
- All 162 SPADE category-level metrics.json files, updated with official PRO.
- All original SPADE per-image score CSV files.
- Six PatchCore official-AUPRO result CSV files.
- Shared seed42 reference CSV files.
- Qualitative PatchCore vs SPADE heatmap.
- Original Notebook and latest modified source code.

## Experiment caveat
The CVPR paper reports multi-seed averages. This work reports one fixed,
group-shared SubspaceAD seed42 reference set. Reference images were verified
against Member 1's official lists.
