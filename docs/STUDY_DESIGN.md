# Pre-Registered Study Design & Falsifiable Hypotheses

## Overview

This repository audits statistical, confounding, and data-leakage traps in clinical survival modeling and multi-omics integration on open-access **TCGA-BRCA** data from the **UCSC Xena Pan-Cancer Atlas & TCGA-BRCA Hubs** (Chapters 13 and 14 of Volume 2).

All claims are evaluated against honest baselines, leakage-free validation, permutation nulls, and 4-tier non-overstated verdicts (`ROBUST`, `CONTEXT_OR_PROXY_DEPENDENT`, `FRAGILE`, `ARTIFACT_OR_CONFOUNDED`).

## Pre-Registered Hypotheses (H1-H4)

| ID | Hypothesis | Primary Test & Baseline | Failure / Null Check |
|---|---|---|---|
| **H1** | **Cutpoint & Data-Leakage Optimism:** Naive in-sample optimal cutpoint search and pre-split high-dimensional Cox screening inflate apparent `C-index` and log-rank significance. | Compare in-sample `min-p` cutpoint vs. stratified 5-fold `OOF`, and leaky vs. nested `CoxnetSurvivalAnalysis`. | Survival-label permutation nulls (`200` cutpoint perms; `25` high-dim perms) verifying nested validation stays calibrated near `C-index = 0.50`. |
| **H2** | **Proportional Hazards Violations & Rescue:** Standard Cox PH models on ER status and molecular subtype exhibit `Schoenfeld` residual PH violations (`p < 0.05`). | Fit `CoxPHFitter` with rank-transformed `Schoenfeld` tests, then evaluate ER-stratified and 5-year landmark time-split Cox models. | Verify whether ER PH violations replicate across `OS`, `PFI`, and the `3-omics` RPPA subset; report residual `age_z` PH violation and late-window event power. |
| **H3** | **Multi-Omics Co-Expression & MOFA+ Integration:** Joint latent-factor integration (`MOFA+` across `mRNA HiSeqV2`, `RPPA_RBN`, and `GISTIC2 CNA`) plus signed `WGCNA` modules separates biological prognostic axes from `TSS` confounders and is benchmarked against a 4-level clinical baseline. | Repeated `5x5` stratified OOF benchmark vs. `Clinical (Age+4-Stage)` using inner-CV `Coxnet` `alpha` tuning, leak-free `Inductive PCA`, `Harrell's C-index`, `Uno's IPCW C-index`, and `5-year Brier Score`. | **Nadeau & Bengio (2003)** corrected resampled paired t-test accounting for overlapping CV splits; regress factors on `TSS` and microenvironment proxies. |
| **H4** | **Endpoint, Selection & Confounder Sensitivity:** Survival conclusions depend on endpoint choice (`OS` vs. `PFI` vs. `DSS`), RPPA selection bias, missingness, `TSS` stratification, and microenvironment adjustment. | Five perturbation families (`P1-P5`), including non-circular `LOMO` immune/stromal adjustment. | Assign 4-tier verdicts reserving `ROBUST` strictly for findings passing 100% of applicable checks. |

## Pipeline Architecture

1. `src/00_fetch_data.py` - Downloads 6 official UCSC Xena Pan-Cancer Atlas / TCGA-BRCA files and locks `SHA-256` checksums in `data/raw/manifest_sha256.json`.
2. `src/00b_stage0_5_env_and_inspect.py` - Records environment versions, RAM budget, and preflight schema/overlap audit (`results/audits/stage0_5_preflight.json`).
3. `src/01_metadata_forensics.py` - Deduplicates primary tumors, checks within-patient consistency, verifies sex (`XIST`/Y) and ER (`ESR1` + `RPPA ERALPHA`), audits `TSS`/RPPA bias, and writes `results/audits/metadata_forensics_report.json`.
4. `src/02_survival_ph_and_leakage_audit.py` - Evaluates `H1` (cutpoint & high-dim leakage + permutation nulls) and `H2` (`Schoenfeld` PH diagnostics + ER-stratified & 5-year landmark rescue).
5. `src/03_multiomics_wgcna_mofa.py` - Runs `MOFA+`, signed `WGCNA`, and upgraded `5x5` OOF benchmark (`Clinical (Age+4-Stage)`, inner-CV `alpha`, leak-free `Inductive PCA`, `IPCW`, `5-yr Brier`, `Nadeau-Bengio` test).
6. `src/04_hypothesis_audit.py` - Executes `P1-P5` counterfactual perturbations and writes `results/audits/hypothesis_audit_report.json`.
7. `src/05_build_report.py` - Emits `results/tables/key_metrics.json` and renders standalone DocOnce Tactile Black `results/report.html`.
8. `src/reconcile_numbers.py` - Reconciles metrics and verifies fail-closed `SHA-256` lock (`--verify-lock`).
