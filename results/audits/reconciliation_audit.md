# Automated Anti-Hallucination & Reconciliation Audit (v3.1)

- **Project:** `C:\Users\xerkx\OneDrive\Desktop\bioinformatic\github_portfolio\tcga-survival-multiomics-audit`
- **Severity Summary:** `BLOCKER=0` | `MAJOR=1` | `MINOR=0`
- **Tracked files locked (SHA-256):** `37`
- **Discovered upstream audits:** `{"stage1_forensics": ["results/audits/metadata_forensics_report.json"], "stage2_hypothesis": ["results/audits/hypothesis_audit_report.json"], "critic_reports": ["results/audits/reviewer2_critic_report.md"]}`

## Flagged Findings
- **[MAJOR]** `requirements.txt` (MISSING_DEPENDENCY_IN_MANIFEST): Module `sksurv` (imported by ['02_survival_ph_and_leakage_audit.py', '03_multiomics_wgcna_mofa.py']) is not declared in requirements.txt/environment.yml/pyproject.toml.

## Figure Format Audit (PNG + Vector)
- `fig1_metadata_forensics`: PNG=774.5 KB | SVG=True | PDF=False
- `fig2_survival_leakage_and_ph_audit`: PNG=387.1 KB | SVG=True | PDF=False
- `fig3_mofa_wgcna_multiomics_audit`: PNG=563.3 KB | SVG=True | PDF=False
- `fig4_perturbation_and_verdict_audit`: PNG=297.2 KB | SVG=True | PDF=False
