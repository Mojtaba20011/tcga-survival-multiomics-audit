# TCGA-BRCA Survival Modeling, Leakage, and Multi-Omics Integration Audit

[![CI](https://github.com/Mojtaba20011/tcga-survival-multiomics-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/Mojtaba20011/tcga-survival-multiomics-audit/actions/workflows/ci.yml)
[![Interactive Report](https://img.shields.io/badge/Live%20Report-GitHub%20Pages-0072B2)](https://mojtaba20011.github.io/tcga-survival-multiomics-audit/)

**[Read the Interactive HTML Report](https://mojtaba20011.github.io/tcga-survival-multiomics-audit/)**

![Survival leakage and proportional hazards audit](results/figures/fig2_survival_leakage_and_ph_audit.png)

Reproducible survival and three-modality integration audit (`mRNA HiSeqV2`, `RPPA_RBN` proteomics, and `GISTIC2 CNA`) on open-access TCGA breast cancer data from the UCSC Xena Pan-Cancer Atlas and TCGA-BRCA Hubs (Goldman et al. 2020, `PMID 32444850`; Hoadley et al. 2018, `PMID 29625048`; Liu et al. 2018, `PMID 29625055`).

## What This Workflow Delivers

- **Inputs:** Six public UCSC Xena files (`68.24 MiB` total, `SHA-256` locked in `data/raw/manifest_sha256.json`): TCGA-CDR survival table, PanCanAtlas subtypes, BRCA clinical matrix (`194` columns), `mRNA HiSeqV2` (`20,530` genes), `RPPA_RBN` proteomics (`131` antibodies), and `GISTIC2 CNA` (`24,776` genes).
- **QC Gates:** Patient-level deduplication (`1,236` rows to `1,097` primary `-01` tumors), within-patient consistency checks, transcriptomic sex verification (`AUROC = 1.0000`), dual-modality ER verification (`ESR1` mRNA `AUROC = 0.9586`, `RPPA ERALPHA` `AUROC = 0.9573`), `TSS` selection-bias audit, `Schoenfeld` proportional hazards diagnostics, and survival-label permutation nulls.
- **Deliverables:** Modular Python pipeline (`src/00_fetch_data.py` through `src/05_build_report.py`, shared helpers in `src/stats_utils.py`, `Peak RSS <= 0.4744 GiB`), pinned `requirements.txt`, `pytest` smoke tests (`7/7`), GitHub Actions CI with fail-closed `SHA-256` lock verification, 300-DPI PNG + vector SVG figures, `results/tables/key_metrics.json`, and a standalone HTML report (`results/report.html`).

## Biological & Statistical Pitfalls Caught

| Pitfall / Hypothesis | Evidence Observed | Verdict |
|---|---|---|
| RPPA subset selection bias | RPPA availability tracks `TSS` strongly (`Cramer's V = 0.514`, `p = 2.27e-50`) and subtype (`V = 0.168`, `p = 9.47e-06`), though marginal `OS` (`p = 0.699`) and `PFI` (`p = 0.878`) look flat | Audited (`P2`) |
| Naive cutpoint & screening leakage (`H1`) | `MKI67` permutation null FPR drops from `28.0%` to `11.0%` (`OS`) and `24.5%` to `15.5%` (`PFI`). Pre-split high-dimensional screening gives median null C-index `0.6339` (`OS`) and `0.6525` (`PFI`), versus `0.4967` and `0.4972` nested | `ROBUST` (`4/4`) |
| ER-negative PH violation (`H2`) | `Schoenfeld` test rejects PH for ER-negative status on `OS` (`p = 0.0215`) and `PFI` (`p = 0.0128`). Early (`0-5 yr`) vs. late (`>5 yr`) adjusted HR shifts `2.46` to `0.87` (`OS`) and `2.43` to `0.39` (`PFI`); `age_z` inverts on `PFI > 5 yr` (`HR = 0.49`, `p = 0.0104`) | `ROBUST` (`4/4`) |
| Multi-omics incremental gain (`H3`) | On upgraded `5x5` repeated OOF validation (`n = 662`, full 4-level stage baseline, inner-CV penalty, leak-free `Inductive PCA`), `PFI` point estimates rise (`0.6165` to `0.6621-0.6764`), but none clears `p < 0.05` under the Nadeau-Bengio (2003) corrected t-test (`NB p = 0.0619-0.121`) | `FRAGILE` (`0/2 NB p<0.05`) |
| Top WGCNA module (`ME2`, Luminal/ER) | `ME2` (`471` genes; `AGR3`, `ESR1`, `MLPH`) tracks subtype (`R2 = 0.85`), strengthens under `LOMO` immune/stromal adjustment (microenvironment suppression), and attenuates after ER IHC adjustment | `CONTEXT_OR_PROXY_DEPENDENT` (`11/11`) |
| Top MOFA+ factor (`MOFA_F9`) | Protective across `17/17` perturbations (`OS adj. HR = 0.7619`, `FDR = 0.0410`), with 95% CI crossing `1.0` on `PFI` after `LOMO` immune and stromal adjustment (`16/17` at `p < 0.05`) | `FRAGILE` (`17/17`) |

## Multi-Omics Integration & Upgraded 5x5 OOF Benchmark

![MOFA+, signed WGCNA, and upgraded repeated 5x5 OOF benchmark](results/figures/fig3_mofa_wgcna_multiomics_audit.png)

`MOFA+` converged to `9` active factors across `n = 717` aligned primary tumors with low `TSS` confounding (max `TSS R2 = 0.0627`). Signed WGCNA selected soft-threshold power `beta = 12` (scale-free `R2 = 0.9652`) and built `4` modules (`ME1 = 849`, `ME2 = 471`, `ME3 = 62`, `ME4 = 44`). Upgrading the benchmark from a binary stage baseline + naive Wilcoxon test to a 4-level stage baseline + inner-CV `alpha` + Nadeau-Bengio (2003) corrected paired t-test moved `PFI` significance from naive `p <= 7.50e-05` to corrected `NB p = 0.0619-0.1210`.

| Model (25 Repeated OOF Splits, `n = 662`) | `OS` C-index (`NB p`) | `OS` IPCW / Brier5y | `PFI` C-index (`NB p`) | `PFI` IPCW / Brier5y |
|---|---:|---:|---:|---:|
| `Clinical (Age+4-Stage)` | `0.7396` (`1.0000`) | `0.7166` / `0.1306` | `0.6165` (`1.0000`) | `0.6148` / `0.1570` |
| `Clinical + ER + PAM50` | `0.7336` (`0.7110`) | `0.7150` / `0.1327` | `0.6227` (`0.7070`) | `0.6171` / `0.1563` |
| `MOFA+ Only` | `0.5559` (`0.0003`) | `0.5364` / `0.1445` | `0.6078` (`0.8880`) | `0.5615` / `0.1625` |
| `Clinical + MOFA+` | `0.7195` (`0.2310`) | `0.7064` / `0.1335` | `0.6621` (`0.1210`) | `0.6377` / `0.1563` |
| `Clinical + WGCNA MEs` | `0.7334` (`0.7940`) | `0.7164` / `0.1315` | `0.6735` (`0.0619`) | `0.6546` / `0.1527` |
| `Clinical + Inductive PCA` | `0.7239` (`0.4240`) | `0.6975` / `0.1342` | `0.6764` (`0.1090`) | `0.6474` / `0.1564` |

## Limitations and Untested Space

- No raw FASTQ/BAM files are included to run SNP fingerprinting for same-sex swaps.
- DNA methylation (`HM450`) was excluded during Stage 0 due to upstream HTTP 429 rate limiting on UCSC Xena.
- Somatic mutation burden and `TP53` status were not included in the 3-omics `MOFA+` model.
- Adjuvant therapy regimens are incomplete in public metadata and may confound late (`>5 yr`) ER-positive hazard patterns (`21` `PFI` events past 5 years).
- No external breast cancer validation cohort (such as `METABRIC` or `SCAN-B`) is evaluated in this repository.
- In Stage 03, `MOFA+` and `WGCNA` were fitted unsupervised on `n = 717` before CV for biological interpretability; only the `Inductive PCA` control runs variance filtering, scaling, and PCA strictly inside each training fold.
- `MOFA_F9` was selected post-hoc by lowest `OS_adj_p` across `9` factors (`4.46%` summed variance, `PFI FDR = 0.0605`) and is strictly hypothesis-generating.

## Reproduce Locally

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe src/00_fetch_data.py
.venv/Scripts/python.exe src/00_fetch_data.py --verify-only
.venv/Scripts/python.exe src/00b_stage0_5_env_and_inspect.py
.venv/Scripts/python.exe src/01_metadata_forensics.py
.venv/Scripts/python.exe src/02_survival_ph_and_leakage_audit.py
.venv/Scripts/python.exe src/03_multiomics_wgcna_mofa.py
.venv/Scripts/python.exe src/04_hypothesis_audit.py
.venv/Scripts/python.exe src/05_build_report.py
.venv/Scripts/pytest.exe -q tests/test_smoke.py
.venv/Scripts/python.exe src/reconcile_numbers.py --verify-lock
```

## License

Code is released under the [MIT License](LICENSE). Underlying TCGA-BRCA Pan-Cancer Atlas data remain credited to the TCGA Research Network, Goldman et al. (*Nat Biotechnol* 2020), Hoadley et al. (*Cell* 2018), and Liu et al. (*Cell* 2018).
