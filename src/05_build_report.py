"""Stage 05: Emit key_metrics.json (Single Source of Truth) and render DocOnce Tactile Black report.html.

Reads canonical audit JSONs:
  - data/raw/manifest_sha256.json
  - results/audits/stage0_5_preflight.json
  - results/audits/metadata_forensics_report.json
  - results/audits/stage02_survival_audit.json
  - results/audits/stage03_multiomics_audit.json
  - results/audits/hypothesis_audit_report.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
TABLES_DIR = REPO_ROOT / "results" / "tables"
AUDITS_DIR = REPO_ROOT / "results" / "audits"
REPORT_HTML = REPO_ROOT / "results" / "report.html"
KEY_METRICS_JSON = TABLES_DIR / "key_metrics.json"


def fmt_p(val: float, underflow: str = "&lt; 1e-300") -> str:
    """Never print exact zero in statistical significance cells."""
    if pd.isna(val):
        return "NA"
    v = float(val)
    if v <= 0.0 or v < 1e-300:
        return underflow
    if v < 0.001:
        return f"{v:.2e}"
    return f"{v:.4f}"


def fmt_opt(val: float | None, digits: int = 4) -> str:
    if val is None or pd.isna(val):
        return "NA"
    return f"{float(val):.{digits}f}"


def verdict_badge(v: str) -> str:
    vu = str(v).upper()
    if vu == "ROBUST":
        return '<span class="badge robust">ROBUST</span>'
    if "CONTEXT" in vu:
        return '<span class="badge context">CONTEXT DEPENDENT</span>'
    if "FRAGILE" in vu:
        return '<span class="badge fragile">FRAGILE</span>'
    return '<span class="badge artifact">ARTIFACT / CONFOUNDED</span>'


def main() -> int:
    manifest = json.loads((RAW_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    s05 = json.loads((AUDITS_DIR / "stage0_5_preflight.json").read_text(encoding="utf-8"))
    s1 = json.loads((AUDITS_DIR / "metadata_forensics_report.json").read_text(encoding="utf-8"))
    s2 = json.loads((AUDITS_DIR / "stage02_survival_audit.json").read_text(encoding="utf-8"))
    s3 = json.loads((AUDITS_DIR / "stage03_multiomics_audit.json").read_text(encoding="utf-8"))
    hyp = json.loads((AUDITS_DIR / "hypothesis_audit_report.json").read_text(encoding="utf-8"))

    cut_df = pd.read_csv(TABLES_DIR / "stage02_h1_cutpoint_audit.csv")
    ph_df = pd.read_csv(TABLES_DIR / "stage02_h2_schoenfeld_and_rescue.csv")
    mofa_df = pd.read_csv(TABLES_DIR / "stage03_mofa_variance_and_confounders.csv")
    wgcna_df = pd.read_csv(TABLES_DIR / "stage03_wgcna_modules.csv")
    verdicts_df = pd.read_csv(TABLES_DIR / "stage04_entity_verdicts.csv")

    cs = s1["cohort_summary"]
    ic = s1["identity_checks"]
    rb = s1["rppa_selection_bias"]
    tc = s1["tss_confounding"]
    h1a_os = s2["h1a_cutpoint_permutation_null"]["OS"]
    h1a_pfi = s2["h1a_cutpoint_permutation_null"]["PFI"]
    h1b_os = s2["h1b_highdim_screening_leakage"]["OS"]
    h1b_pfi = s2["h1b_highdim_screening_leakage"]["PFI"]
    h2_os = s2["h2_schoenfeld_and_rescue"]["OS"]
    h2_pfi = s2["h2_schoenfeld_and_rescue"]["PFI"]
    wi = s3["wgcna_summary"]
    b_os = s3["oof_benchmark_5x5"]["OS"]
    b_pfi = s3["oof_benchmark_5x5"]["PFI"]
    b_os_map = {r["model"]: r for r in b_os}
    b_pfi_map = {r["model"]: r for r in b_pfi}
    me2_sup = hyp["top_entities_tested"]["me2_lomo_suppression"]
    age_cr = hyp["top_entities_tested"]["age_competing_risks"]

    total_raw_bytes = sum(int(m["bytes"]) for m in manifest["files"].values())
    max_peak_ram = max(
        s05["raw_data"]["peak_rss_gb"],
        s1["peak_rss_gb"],
        s2["peak_rss_gb"],
        s3["peak_rss_gb"],
        hyp["peak_rss_gb"],
    )
    max_mofa_tss_r2 = float(mofa_df["R2_tss_grouped"].max())
    f1_row = mofa_df[mofa_df["factor"] == "MOFA_F1"].iloc[0]
    f2_row = mofa_df[mofa_df["factor"] == "MOFA_F2"].iloc[0]
    f7_row = mofa_df[mofa_df["factor"] == "MOFA_F7"].iloc[0]
    f8_row = mofa_df[mofa_df["factor"] == "MOFA_F8"].iloc[0]
    f9_row = mofa_df[mofa_df["factor"] == "MOFA_F9"].iloc[0]
    me2_row = wgcna_df[wgcna_df["module"] == "ME2"].iloc[0]
    me3_row = wgcna_df[wgcna_df["module"] == "ME3"].iloc[0]

    # ── Single Source of Truth: key_metrics.json ──────────────────────────────
    key_metrics = {
        "schema_version": "3.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "TCGA-BRCA (UCSC Xena Pan-Cancer Atlas & TCGA-BRCA Hubs)",
            "pmids": ["32444850", "29625048", "29625055"],
            "n_locked_files": len(manifest["files"]),
            "total_raw_bytes": total_raw_bytes,
            "total_raw_mib": round(total_raw_bytes / (1024**2), 2),
        },
        "cohort": {
            "all_brca_cdr_rows": cs["all_brca_cdr_rows"],
            "primary_01_patients": cs["primary_01_n"],
            "solid_normal_11_separated": cs["solid_normal_11_excluded_from_survival"],
            "metastatic_06_separated": cs["metastatic_06_excluded_from_survival"],
            "clean_os_eligible": cs["clean_os_eligible"],
            "clean_os_events": cs["clean_os_events"],
            "clean_pfi_eligible": cs["clean_pfi_eligible"],
            "clean_pfi_events": cs["clean_pfi_events"],
            "aligned_3omics_n": s3["aligned_3omics_n"],
            "aligned_3omics_os_events": s3["aligned_3omics_os_events"],
            "aligned_3omics_pfi_events": s3["aligned_3omics_pfi_events"],
            "benchmark_complete_case_n": s3["benchmark_complete_case_n"],
            "sex_auroc": ic["sex_auroc"],
            "sex_discordant_n": ic["sex_discordant_n"],
            "esr1_er_ihc_auroc": ic["esr1_er_ihc_auroc"],
            "rppa_eralpha_er_ihc_auroc": ic.get("rppa_eralpha_er_ihc_auroc"),
            "er_discordant_n": ic["er_discordant_n"],
            "rppa_tss_cramers_v": rb["tss_grouped_chi2"]["cramers_v"],
            "rppa_tss_p": rb["tss_grouped_chi2"]["p_value"],
            "tss_er_cramers_v": tc["er_status_clean"]["cramers_v"],
            "tss_os_cramers_v": tc["OS"]["cramers_v"],
        },
        "peak_ram_gb": {
            "stage0_5_preflight": s05["raw_data"]["peak_rss_gb"],
            "stage01_forensics": s1["peak_rss_gb"],
            "stage02_survival": s2["peak_rss_gb"],
            "stage03_multiomics": s3["peak_rss_gb"],
            "stage04_hypothesis": hyp["peak_rss_gb"],
            "max_peak_rss_gb": round(float(max_peak_ram), 4),
            "budget_limit_gb": 10.0,
        },
        "h1_leakage": {
            "cutpoint_os_naive_fpr": h1a_os["naive_fpr_p_lt_0_05"],
            "cutpoint_os_oof_fpr": h1a_os["oof_fpr_p_lt_0_05"],
            "cutpoint_pfi_naive_fpr": h1a_pfi["naive_fpr_p_lt_0_05"],
            "cutpoint_pfi_oof_fpr": h1a_pfi["oof_fpr_p_lt_0_05"],
            "hd_os_real_leaky_c": h1b_os["real_leaky_c_index"],
            "hd_os_real_nested_c": h1b_os["real_nested_c_index"],
            "hd_os_perm_leaky_med_c": h1b_os["perm_leaky_median_c"],
            "hd_os_perm_nested_med_c": h1b_os["perm_nested_median_c"],
            "hd_pfi_real_leaky_c": h1b_pfi["real_leaky_c_index"],
            "hd_pfi_real_nested_c": h1b_pfi["real_nested_c_index"],
            "hd_pfi_perm_leaky_med_c": h1b_pfi["perm_leaky_median_c"],
            "hd_pfi_perm_nested_med_c": h1b_pfi["perm_nested_median_c"],
        },
        "h2_schoenfeld": {
            "os_er_schoenfeld_p": h2_os["er_schoenfeld_p"]["er_negative"],
            "os_er_hr_full": h2_os["er_hr_full"],
            "os_er_hr_early_0_5yr": h2_os["er_hr_early_0_5yr"],
            "os_er_hr_late_gt_5yr": h2_os["er_hr_late_gt_5yr"],
            "os_late_n": h2_os["late_n_obs"],
            "os_late_events": h2_os["late_n_events"],
            "pfi_er_schoenfeld_p": h2_pfi["er_schoenfeld_p"]["er_negative"],
            "pfi_er_hr_full": h2_pfi["er_hr_full"],
            "pfi_er_hr_early_0_5yr": h2_pfi["er_hr_early_0_5yr"],
            "pfi_er_hr_late_gt_5yr": h2_pfi["er_hr_late_gt_5yr"],
            "pfi_late_n": h2_pfi["late_n_obs"],
            "pfi_late_events": h2_pfi["late_n_events"],
            "pfi_late_age_hr": age_cr["pfi_late_gt_5yr_hr"],
            "pfi_late_age_p": age_cr["pfi_late_gt_5yr_p"],
        },
        "h3_multiomics": {
            "mofa_active_factors": s3["mofa_n_active_factors"],
            "mofa_max_tss_r2": round(max_mofa_tss_r2, 4),
            "wgcna_chosen_beta": wi["chosen_beta"],
            "wgcna_scale_free_r2": wi["chosen_beta_r2"],
            "wgcna_n_modules": wi["n_modules"],
            "os_clinical_c": b_os_map["Clinical (Age+4-Stage)"]["mean_c_index"],
            "os_clinical_ipcw": b_os_map["Clinical (Age+4-Stage)"]["mean_ipcw_c_index"],
            "os_clinical_brier5y": b_os_map["Clinical (Age+4-Stage)"]["mean_brier_5y"],
            "os_mofa_c": b_os_map["Clinical + MOFA+"]["mean_c_index"],
            "os_mofa_delta_c": b_os_map["Clinical + MOFA+"]["mean_delta_vs_clinical"],
            "os_mofa_nb_p": b_os_map["Clinical + MOFA+"]["nb_p_value"],
            "os_wgcna_c": b_os_map["Clinical + WGCNA MEs"]["mean_c_index"],
            "os_indpca_c": b_os_map["Clinical + Inductive PCA"]["mean_c_index"],
            "pfi_clinical_c": b_pfi_map["Clinical (Age+4-Stage)"]["mean_c_index"],
            "pfi_clinical_ipcw": b_pfi_map["Clinical (Age+4-Stage)"]["mean_ipcw_c_index"],
            "pfi_clinical_brier5y": b_pfi_map["Clinical (Age+4-Stage)"]["mean_brier_5y"],
            "pfi_mofa_c": b_pfi_map["Clinical + MOFA+"]["mean_c_index"],
            "pfi_mofa_delta_c": b_pfi_map["Clinical + MOFA+"]["mean_delta_vs_clinical"],
            "pfi_mofa_nb_p": b_pfi_map["Clinical + MOFA+"]["nb_p_value"],
            "pfi_wgcna_c": b_pfi_map["Clinical + WGCNA MEs"]["mean_c_index"],
            "pfi_wgcna_delta_c": b_pfi_map["Clinical + WGCNA MEs"]["mean_delta_vs_clinical"],
            "pfi_wgcna_nb_p": b_pfi_map["Clinical + WGCNA MEs"]["nb_p_value"],
            "pfi_indpca_c": b_pfi_map["Clinical + Inductive PCA"]["mean_c_index"],
            "pfi_indpca_delta_c": b_pfi_map["Clinical + Inductive PCA"]["mean_delta_vs_clinical"],
            "pfi_indpca_nb_p": b_pfi_map["Clinical + Inductive PCA"]["nb_p_value"],
            "pfi_wgcna_ipcw": b_pfi_map["Clinical + WGCNA MEs"]["mean_ipcw_c_index"],
            "pfi_wgcna_brier5y": b_pfi_map["Clinical + WGCNA MEs"]["mean_brier_5y"],
        },
        "verdict_counts": hyp["handoff_items"]["verdict_counts"],
    }
    KEY_METRICS_JSON.write_text(json.dumps(key_metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {KEY_METRICS_JSON.relative_to(REPO_ROOT)}")

    # ── Build HTML Tables ─────────────────────────────────────────────────────
    h1_tbl = pd.DataFrame(
        [
            {
                "Audit Test": "MKI67 Cutpoint Null (200 perms)",
                "Endpoint": "OS",
                "Naive / Leaky": f"{h1a_os['naive_fpr_p_lt_0_05']*100:.1f}% FPR (med C={h1a_os['naive_median_c_index']:.4f})",
                "Strict OOF / Nested": f"{h1a_os['oof_fpr_p_lt_0_05']*100:.1f}% FPR (med C={h1a_os['oof_median_c_index']:.4f})",
            },
            {
                "Audit Test": "MKI67 Cutpoint Null (200 perms)",
                "Endpoint": "PFI",
                "Naive / Leaky": f"{h1a_pfi['naive_fpr_p_lt_0_05']*100:.1f}% FPR (med C={h1a_pfi['naive_median_c_index']:.4f})",
                "Strict OOF / Nested": f"{h1a_pfi['oof_fpr_p_lt_0_05']*100:.1f}% FPR (med C={h1a_pfi['oof_median_c_index']:.4f})",
            },
            {
                "Audit Test": "High-Dim Screening, Real Cohort",
                "Endpoint": "OS",
                "Naive / Leaky": f"C = {h1b_os['real_leaky_c_index']:.4f}",
                "Strict OOF / Nested": f"C = {h1b_os['real_nested_c_index']:.4f} (gap {h1b_os['real_leakage_gap']:+.4f})",
            },
            {
                "Audit Test": "High-Dim Screening, Real Cohort",
                "Endpoint": "PFI",
                "Naive / Leaky": f"C = {h1b_pfi['real_leaky_c_index']:.4f}",
                "Strict OOF / Nested": f"C = {h1b_pfi['real_nested_c_index']:.4f} (gap {h1b_pfi['real_leakage_gap']:+.4f})",
            },
            {
                "Audit Test": "High-Dim Screening, Null (25 perms)",
                "Endpoint": "OS",
                "Naive / Leaky": f"med C = {h1b_os['perm_leaky_median_c']:.4f}",
                "Strict OOF / Nested": f"med C = {h1b_os['perm_nested_median_c']:.4f}",
            },
            {
                "Audit Test": "High-Dim Screening, Null (25 perms)",
                "Endpoint": "PFI",
                "Naive / Leaky": f"med C = {h1b_pfi['perm_leaky_median_c']:.4f}",
                "Strict OOF / Nested": f"med C = {h1b_pfi['perm_nested_median_c']:.4f}",
            },
        ]
    ).to_html(index=False, border=0, escape=False)

    cut_top = cut_df[cut_df["endpoint"] == "OS"].copy()
    cut_tbl = pd.DataFrame(
        {
            "Gene (OS)": cut_top["gene"],
            "Naive min-p": cut_top["naive_min_p"].map(fmt_p),
            "Naive C": cut_top["naive_c_index"].map(lambda x: f"{x:.3f}"),
            "OOF p": cut_top["oof_p"].map(fmt_p),
            "OOF C": cut_top["oof_c_index"].map(lambda x: f"{x:.3f}"),
            "Optimism": cut_top["c_index_optimism"].map(lambda x: f"{x:+.3f}"),
        }
    ).to_html(index=False, border=0, escape=False)

    er_ph_rows = ph_df[ph_df["covariate"] == "er_negative"].copy()
    h2_tbl = pd.DataFrame(
        {
            "Model Window": er_ph_rows["model"],
            "Endpoint": er_ph_rows["endpoint"],
            "n (events)": er_ph_rows.apply(lambda r: f"{int(r['n_obs'])} ({int(r['n_events'])})", axis=1),
            "ER- HR (95% CI)": er_ph_rows.apply(lambda r: f"{r['hr']:.2f} ({r['ci_lower']:.2f}&ndash;{r['ci_upper']:.2f})", axis=1),
            "Wald p": er_ph_rows["p_value"].map(fmt_p),
            "Schoenfeld p": er_ph_rows["schoenfeld_p"].map(fmt_p),
        }
    ).to_html(index=False, border=0, escape=False)

    mofa_tbl = pd.DataFrame(
        {
            "Factor": mofa_df["factor"],
            "mRNA / RPPA / CNA (%)": mofa_df.apply(lambda r: f"{r['r2_mRNA_pct']:.1f} / {r['r2_RPPA_pct']:.1f} / {r['r2_CNA_pct']:.1f}", axis=1),
            "Subtype R&sup2;": mofa_df["R2_subtype_clean"].map(lambda x: f"{x:.2f}"),
            "Immune R&sup2;": mofa_df["R2_immune_score"].map(lambda x: f"{x:.2f}"),
            "TSS R&sup2;": mofa_df["R2_tss_grouped"].map(lambda x: f"{x:.2f}"),
            "OS HR (FDR)": mofa_df.apply(lambda r: f"{r['OS_adj_hr']:.2f} ({fmt_p(r['OS_adj_fdr'])})", axis=1),
            "PFI HR (FDR)": mofa_df.apply(lambda r: f"{r['PFI_adj_hr']:.2f} ({fmt_p(r['PFI_adj_fdr'])})", axis=1),
        }
    ).to_html(index=False, border=0, escape=False)

    wgcna_tbl = pd.DataFrame(
        {
            "Module": wgcna_df["module"],
            "Genes": wgcna_df["n_genes"].astype(int),
            "Top Hub Genes (kME)": wgcna_df["top5_hub_genes"],
            "Subtype R&sup2;": wgcna_df["R2_subtype"].map(lambda x: f"{x:.2f}"),
            "Immune / Stromal R&sup2;": wgcna_df.apply(lambda r: f"{r['R2_immune']:.2f} / {r['R2_stromal']:.2f}", axis=1),
            "OS HR (p)": wgcna_df.apply(lambda r: f"{r['OS_adj_hr']:.2f} ({fmt_p(r['OS_adj_p'])})", axis=1),
            "PFI HR (p)": wgcna_df.apply(lambda r: f"{r['PFI_adj_hr']:.2f} ({fmt_p(r['PFI_adj_p'])})", axis=1),
        }
    ).to_html(index=False, border=0, escape=False)

    bench_rows_html = []
    for m_name in [r["model"] for r in b_os]:
        ro, rp = b_os_map[m_name], b_pfi_map[m_name]
        bench_rows_html.append(
            {
                "Model (25 OOF Splits, inner-CV &alpha;)": m_name,
                "OS C-index (NB p)": f"{ro['mean_c_index']:.4f} ({fmt_p(ro['nb_p_value'])})",
                "OS IPCW / Brier5y": f"{fmt_opt(ro['mean_ipcw_c_index'])} / {fmt_opt(ro['mean_brier_5y'])}",
                "PFI C-index (NB p)": f"{rp['mean_c_index']:.4f} ({fmt_p(rp['nb_p_value'])})",
                "PFI IPCW / Brier5y": f"{fmt_opt(rp['mean_ipcw_c_index'])} / {fmt_opt(rp['mean_brier_5y'])}",
            }
        )
    bench_tbl = pd.DataFrame(bench_rows_html).to_html(index=False, border=0, escape=False)

    verdict_tbl = pd.DataFrame(
        {
            "Claim / Entity": verdicts_df["label"],
            "Checks": verdicts_df["checks_passed"],
            "Verdict": verdicts_df["verdict"].map(verdict_badge),
            "Evidence Summary": verdicts_df["evidence_note"],
        }
    ).to_html(index=False, border=0, escape=False)

    combined_lims = list(
        dict.fromkeys(
            list(s1["handoff_items"]["blind_spots"])
            + [
                u for u in hyp["handoff_items"]["untested_space"]
                if "HM450" not in u and "adjuvant" not in u.lower() and "treatment" not in u.lower()
            ]
            + [
                "Transductive unsupervised caveat (Stage 03): MOFA+ and WGCNA were fitted on n = 717 before CV for interpretability; only the Inductive PCA control runs variance filtering, scaling, and PCA strictly inside each training fold.",
                "Post-hoc factor selection (Stage 03/04): MOFA_F9 was selected by minimum OS_adj_p across active factors, explains small summed variance, misses PFI FDR significance, and requires external validation (METABRIC or SCAN-B) before any translational claim.",
                "Residual cutpoint FPR (Stage 02): pooled OOF log-rank testing lowered MKI67 null FPR substantially and centered median C-index near 0.50, but stayed above nominal 5% due to fold-wise cutpoint variability.",
            ]
        )
    )
    lim_li = "\n".join(f"  <li>{item}</li>" for item in combined_lims)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>TCGA-BRCA Survival Modeling, Leakage, and Multi-Omics Integration Audit</title>
<style>
  *, *::before, *::after {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 16px;
    line-height: 1.58;
    color: #4f4f4f;
    background: #e7e7e7;
    text-shadow: 0 1px 0 rgba(255, 255, 255, 0.8);
    margin: 0 auto;
    padding: 44px 22px 56px;
    max-width: 760px;
  }}
  a {{ color: #d5000d; text-decoration: none; }}
  a:hover {{ color: #c5000c; text-decoration: underline; }}
  h1, h2, h3 {{ color: #303030; font-weight: bold; line-height: 1.25; }}
  h1 {{ font-size: 29px; margin: 0 0 12px; }}
  h2 {{ font-size: 21px; margin: 34px 0 10px; scroll-margin-top: 18px; }}
  h3 {{ font-size: 17px; margin: 22px 0 8px; }}
  p {{ margin: 10px 0 16px; text-align: justify; text-justify: inter-word; }}
  ul {{ margin: 8px 0 16px; padding-left: 22px; }}
  li {{ margin: 5px 0; }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, "Courier New", monospace;
    font-size: 0.92em;
    color: #222;
    background: transparent;
    border: none;
    padding: 0;
    text-shadow: none;
  }}
  .doc-title-block {{ text-align: center; margin-bottom: 26px; }}
  .doc-title-block h1 {{ text-align: center; margin-bottom: 12px; }}
  .doc-author {{ font-size: 15px; color: #303030; margin: 4px 0; }}
  .doc-affiliation {{ font-size: 14px; color: #555; margin: 2px 0; }}
  .doc-date {{ font-size: 14px; color: #555; margin: 12px 0 0; }}
  .print-link {{
    margin-left: 10px; cursor: pointer; background: none; border: none; padding: 0;
    font: inherit; color: #d5000d; text-shadow: none;
  }}
  .print-link:hover {{ text-decoration: underline; }}
  .toc {{ margin: 18px 0 26px; line-height: 1.75; }}
  .alert {{
    background: #f8f8f8;
    border: 1px solid #bababa;
    border-radius: 4px;
    padding: 12px 16px;
    margin: 18px 0;
    text-shadow: none;
  }}
  .alert strong {{ color: #222; }}
  .table-wrap {{ overflow-x: auto; margin: 16px 0 22px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    border: 2px solid #d4d4d4;
    background: #f8f8f8;
    font-size: 12.6px;
    font-variant-numeric: tabular-nums;
    text-shadow: none;
  }}
  th, td {{ padding: 7px 8px; border-bottom: 1px solid #d4d4d4; text-align: left; vertical-align: top; }}
  th {{ background: #efefef; color: #222; font-weight: bold; }}
  tr:last-child td {{ border-bottom: none; }}
  figure {{ margin: 20px 0 24px; text-align: center; }}
  figure img {{
    width: 100%; height: auto; border: 1px solid #c6c6c6; border-radius: 3px;
    background: #fff; cursor: zoom-in;
  }}
  figcaption {{ font-size: 13px; color: #555; margin-top: 8px; text-align: left; line-height: 1.45; }}
  .badge {{
    display: inline-block; padding: 2px 7px; border-radius: 3px; font-size: 10.5px;
    font-weight: bold; letter-spacing: 0.02em; text-shadow: none; white-space: nowrap;
  }}
  .badge.robust {{ background: #e1f4ec; color: #0a6345; border: 1px solid #9fd7bf; }}
  .badge.context {{ background: #e3f2fa; color: #0b5d85; border: 1px solid #9ecae1; }}
  .badge.fragile {{ background: #fdf3dc; color: #8a5a00; border: 1px solid #e6c67c; }}
  .badge.artifact {{ background: #fce6e1; color: #8c2312; border: 1px solid #e0a599; }}
  .lightbox {{
    display: none; position: fixed; inset: 0; background: rgba(0, 0, 0, 0.85);
    z-index: 9999; align-items: center; justify-content: center; padding: 24px;
    cursor: zoom-out; text-shadow: none;
  }}
  .lightbox.open {{ display: flex; }}
  .lightbox img {{ max-width: 96vw; max-height: 94vh; background: #fff; border-radius: 4px; }}
  .doc-footer {{ margin-top: 40px; padding-top: 14px; border-top: 1px solid #bababa; font-size: 13px; color: #555; }}
  @media print {{
    body {{ background: #fff; color: #111; text-shadow: none; max-width: 100%; padding: 0; }}
    .print-link, .lightbox {{ display: none !important; }}
    figure img {{ break-inside: avoid; }}
    table {{ break-inside: avoid; font-size: 11px; }}
  }}
</style>
</head>
<body>

<div class="doc-title-block">
  <h1>TCGA-BRCA Survival Modeling, Leakage, and Multi-Omics Integration Audit</h1>
  <p class="doc-author"><b>Mojtaba Rahmati</b> (<a href="mailto:mojtaba.rahmati.2001@gmail.com">mojtaba.rahmati.2001@gmail.com</a>)</p>
  <p class="doc-affiliation">Sources: UCSC Xena Pan-Cancer Atlas &amp; TCGA-BRCA Hubs (<code>{len(manifest['files'])}</code> checksum-locked files, <code>{total_raw_bytes / (1024**2):.2f}</code> MiB)</p>
  <p class="doc-affiliation">PMID <code>32444850</code> (Xena) &middot; PMID <code>29625048</code> (PanCanAtlas) &middot; PMID <code>29625055</code> (TCGA-CDR)</p>
  <p class="doc-date">Reproducible Survival &amp; Multi-Omics Audit &middot; <code>{cs['primary_01_n']:,}</code> primary tumors &middot; <code>{s3['aligned_3omics_n']}</code> 3-omics patients
    <button type="button" class="print-link" onclick="window.print()">Print / Save PDF</button>
  </p>
</div>

<p><strong>Summary.</strong> We audited survival modeling and three-modality integration (<code>mRNA HiSeqV2</code>, <code>RPPA_RBN</code> proteomics, and <code>GISTIC2 CNA</code>) in open-access TCGA breast cancer data from UCSC Xena. Pre-modeling forensics separated <code>{cs['solid_normal_11_excluded_from_survival']}</code> solid tissue normal (<code>-11</code>) and <code>{cs['metastatic_06_excluded_from_survival']}</code> metastatic (<code>-06</code>) rows from <code>{cs['primary_01_n']:,}</code> unique primary tumors (<code>-01</code>), verified zero within-patient contradictions, confirmed transcriptomic sex concordance (<code>AUROC = {ic['sex_auroc']:.4f}</code>, <code>{ic['sex_discordant_n']}</code> swaps), confirmed ER concordance across both mRNA (<code>ESR1 AUROC = {ic['esr1_er_ihc_auroc']:.4f}</code>) and proteomics (<code>RPPA ERALPHA AUROC = {fmt_opt(ic.get('rppa_eralpha_er_ihc_auroc'))}</code>), and flagged strong Tissue Source Site (<code>TSS</code>) selection bias in RPPA availability (<code>Cramer's V = {rb['tss_grouped_chi2']['cramers_v']:.3f}</code>, <code>p = {fmt_p(rb['tss_grouped_chi2']['p_value'])}</code>). Under permutation nulls, naive in-sample cutpoint search inflated false-positive rates to <code>{h1a_os['naive_fpr_p_lt_0_05']*100:.1f}%</code> (<code>OS</code>) and <code>{h1a_pfi['naive_fpr_p_lt_0_05']*100:.1f}%</code> (<code>PFI</code>), while pre-split high-dimensional screening produced median null C-indices of <code>{h1b_os['perm_leaky_median_c']:.4f}</code> (<code>OS</code>) and <code>{h1b_pfi['perm_leaky_median_c']:.4f}</code> (<code>PFI</code>) compared with <code>{h1b_os['perm_nested_median_c']:.4f}</code> and <code>{h1b_pfi['perm_nested_median_c']:.4f}</code> under nested cross-validation. Standard Cox regression violated proportional hazards for ER-negative status on both <code>OS</code> (<code>Schoenfeld p = {fmt_p(h2_os['er_schoenfeld_p']['er_negative'])}</code>) and <code>PFI</code> (<code>p = {fmt_p(h2_pfi['er_schoenfeld_p']['er_negative'])}</code>), with hazard ratios attenuating after 5 years (<code>OS: {h2_os['er_hr_early_0_5yr']:.2f} to {h2_os['er_hr_late_gt_5yr']:.2f}</code>; <code>PFI: {h2_pfi['er_hr_early_0_5yr']:.2f} to {h2_pfi['er_hr_late_gt_5yr']:.2f}</code>). In upgraded <code>5&times;5</code> out-of-fold benchmarking (<code>n = {s3['benchmark_complete_case_n']}</code>, 4-level AJCC stage baseline, inner-CV penalty tuning, leak-free <code>Inductive PCA</code>), multi-omics point estimates improved <code>PFI</code> (<code>{b_pfi_map['Clinical (Age+4-Stage)']['mean_c_index']:.4f}</code> to <code>{b_pfi_map['Clinical + MOFA+']['mean_c_index']:.4f}&ndash;{b_pfi_map['Clinical + Inductive PCA']['mean_c_index']:.4f}</code>; <code>Brier5y {b_pfi_map['Clinical (Age+4-Stage)']['mean_brier_5y']:.4f} to {b_pfi_map['Clinical + WGCNA MEs']['mean_brier_5y']:.4f}</code>) but none cleared <code>p &lt; 0.05</code> under the Nadeau&ndash;Bengio (2003) corrected resampled t-test (<code>NB p = {fmt_p(b_pfi_map['Clinical + WGCNA MEs']['nb_p_value'])}&ndash;{fmt_p(b_pfi_map['Clinical + MOFA+']['nb_p_value'])}</code>), and <code>OS</code> showed no gain over <code>Age + 4-Stage</code> (<code>{b_os_map['Clinical (Age+4-Stage)']['mean_c_index']:.4f}</code>).</p>

<div class="toc">
  <strong>Table of contents:</strong>
  <a href="#sec1">1. Provenance &amp; Metadata Forensics</a> &middot;
  <a href="#sec2">2. Leakage &amp; Proportional Hazards Audit (H1&ndash;H2)</a> &middot;
  <a href="#sec3">3. Multi-Omics Integration: MOFA+ &amp; WGCNA (H3)</a> &middot;
  <a href="#sec4">4. Perturbation Audit &amp; 4-Tier Verdicts (H4)</a> &middot;
  <a href="#sec5">5. Limitations and Untested Space</a>
</div>

<h2 id="sec1">1. Provenance &amp; Metadata Forensics</h2>
<p>Six public files were downloaded from the UCSC Xena Pan-Cancer Atlas and TCGA-BRCA Hubs and verified by exact byte size and SHA-256 digest in <code>data/raw/manifest_sha256.json</code> (total <code>{total_raw_bytes:,}</code> bytes). Peak host memory remained at or below <code>{max_peak_ram:.4f} GiB</code> across every stage, well inside the <code>10.0 GiB</code> budget.</p>

<div class="alert">
  <strong>Key Pre-Modeling Findings:</strong>
  <ul>
    <li><strong>Unit of independence:</strong> <code>{cs['all_brca_cdr_rows']:,}</code> TCGA-CDR BRCA rows map to <code>{cs['primary_01_n']:,}</code> unique primary tumors (<code>-01</code>), <code>{cs['solid_normal_11_excluded_from_survival']}</code> solid tissue normals (<code>-11</code>), and <code>{cs['metastatic_06_excluded_from_survival']}</code> metastatic samples (<code>-06</code>).</li>
    <li><strong>Orthogonal identity checks:</strong> Zero within-patient contradictions across <code>{s1['within_patient_consistency']['n_multi_sample_patients']}</code> multi-sample patients. Transcriptomic sex verification achieved <code>AUROC = {ic['sex_auroc']:.4f}</code> (<code>{ic['sex_discordant_n']}</code> swaps). Clinical ER IHC matched both <code>ESR1</code> mRNA (<code>AUROC = {ic['esr1_er_ihc_auroc']:.4f}</code>) and <code>RPPA</code> <code>{ic.get('rppa_er_antibody')}</code> protein (<code>AUROC = {fmt_opt(ic.get('rppa_eralpha_er_ihc_auroc'))}</code>); <code>{ic['er_discordant_n']}</code> discordant records were flagged explicitly.</li>
    <li><strong>Selection bias and confounding:</strong> RPPA availability strongly depended on <code>TSS</code> (<code>Cramer's V = {rb['tss_grouped_chi2']['cramers_v']:.3f}</code>, <code>p = {fmt_p(rb['tss_grouped_chi2']['p_value'])}</code>) and subtype (<code>V = {rb['subtype_clean_chi2']['cramers_v']:.3f}</code>, <code>p = {fmt_p(rb['subtype_clean_chi2']['p_value'])}</code>), although marginal survival differences were flat (<code>OS p = {fmt_p(rb['OS_logrank']['p_value'])}</code>; <code>PFI p = {fmt_p(rb['PFI_logrank']['p_value'])}</code>).</li>
  </ul>
</div>

<figure>
  <img src="figures/fig1_metadata_forensics.png" alt="Stage 01 metadata forensics, sex check, mRNA PCA, and TSS confounding">
  <figcaption><strong>Figure 1.</strong> Pre-modeling forensics across <code>n = {cs['primary_01_n']:,}</code> TCGA-BRCA primary tumors. <strong>A.</strong> Sample deduplication and modality overlap. <strong>B.</strong> Transcriptomic sex check (<code>AUROC = {ic['sex_auroc']:.4f}</code>, <code>{ic['sex_discordant_n']}</code> swaps), <code>ESR1</code> mRNA, and <code>RPPA ERALPHA</code> concordance with ER IHC. <strong>C.</strong> PCA of top <code>2,000</code> variable mRNA genes colored by PAM50 subtype (<code>PC1 R&sup2; = {s1['pca_audit']['mrna_pc_drivers']['subtype_clean']['PC1_R2']:.2f}</code>). <strong>D.</strong> <code>Cramer's V</code> effect sizes for <code>TSS</code> confounding and RPPA selection bias.</figcaption>
</figure>

<h2 id="sec2">2. Leakage &amp; Proportional Hazards Audit (H1&ndash;H2)</h2>
<p>On the clean primary cohort (<code>n = {cs['clean_os_eligible']:,}</code> eligible for <code>OS</code> with <code>{cs['clean_os_events']}</code> events and <code>PFI</code> with <code>{cs['clean_pfi_events']}</code> events), we quantified optimism from in-sample cutpoint search and pre-split high-dimensional screening, then audited proportional hazards assumptions.</p>

<div class="table-wrap">{h1_tbl}</div>

<p>Table 2 lists the naive in-sample minimum-p cutpoint versus stratified 5-fold out-of-fold evaluation for 10 canonical breast cancer genes on <code>OS</code>.</p>
<div class="table-wrap">{cut_tbl}</div>

<p>Multivariable Cox regression adjusted for standardized age and stage (<code>Stage III/IV</code> vs. <code>I/II</code>, <code>n = {h2_os['n_er_model']:,}</code>) rejected proportional hazards for ER-negative status on both <code>OS</code> (<code>p = {fmt_p(h2_os['er_schoenfeld_p']['er_negative'])}</code>) and <code>PFI</code> (<code>p = {fmt_p(h2_pfi['er_schoenfeld_p']['er_negative'])}</code>). Stratifying by ER resolved <code>stage_high</code> (<code>OS p = {fmt_p(h2_os['er_stratified_schoenfeld_p']['stage_high'])}</code>, <code>PFI p = {fmt_p(h2_pfi['er_stratified_schoenfeld_p']['stage_high'])}</code>) but did not resolve <code>age_z</code> (<code>OS p = {fmt_p(h2_os['er_stratified_schoenfeld_p']['age_z'])}</code>, <code>PFI p = {fmt_p(h2_pfi['er_stratified_schoenfeld_p']['age_z'])}</code>). In the PAM50 model, <code>Basal</code> vs. <code>LumA</code> also violated PH (<code>OS p = {fmt_p(h2_os['pam50_schoenfeld_p']['sub_Basal'])}</code>, <code>PFI p = {fmt_p(h2_pfi['pam50_schoenfeld_p']['sub_Basal'])}</code>). Past the 5-year landmark (<code>{h2_pfi['late_n_events']}</code> <code>PFI</code> events, <code>{h2_os['late_n_events']}</code> <code>OS</code> events), age exhibited an inverted association on <code>PFI</code> (<code>HR = {age_cr['pfi_late_gt_5yr_hr']:.2f}</code>, <code>p = {fmt_p(age_cr['pfi_late_gt_5yr_p'])}</code>) in contrast to strong positive mortality risk on <code>OS</code>, reflecting competing non-cancer mortality.</p>

<div class="table-wrap">{h2_tbl}</div>

<figure>
  <img src="figures/fig2_survival_leakage_and_ph_audit.png" alt="Stage 02 cutpoint permutation null, high-dimensional screening leakage, KM curve, and time-split ER hazard ratios">
  <figcaption><strong>Figure 2.</strong> Survival leakage and proportional hazards audit. <strong>A.</strong> False-positive rates across <code>{h1a_os['n_permutations']}</code> survival-label permutations of <code>MKI67</code>. <strong>B.</strong> High-dimensional <code>CoxnetSurvivalAnalysis</code> C-index under leaky pre-split screening versus nested screening across real data and <code>{h1b_os['n_permutations']}</code> null permutations. <strong>C.</strong> Kaplan-Meier <code>PFI</code> curves by ER IHC status with the 5-year landmark. <strong>D.</strong> Early (<code>0&ndash;5 yr</code>) versus late (<code>&gt;5 yr</code>) adjusted ER-negative hazard ratios.</figcaption>
</figure>

<h2 id="sec3">3. Multi-Omics Integration: MOFA+ &amp; WGCNA (H3)</h2>
<p>Aligning all three modalities on clean primary tumors yielded <code>n = {s3['aligned_3omics_n']}</code> patients (<code>{s3['aligned_3omics_os_events']}</code> <code>OS</code> events, <code>{s3['aligned_3omics_pfi_events']}</code> <code>PFI</code> events). <code>MOFA+</code> converged to <code>{s3['mofa_n_active_factors']}</code> active factors with low <code>TSS</code> confounding (maximum <code>TSS R&sup2; = {max_mofa_tss_r2:.4f}</code>). <code>MOFA_F1</code> and <code>MOFA_F2</code> captured copy-number variance (<code>{f1_row['r2_CNA_pct']:.1f}%</code> and <code>{f2_row['r2_CNA_pct']:.1f}%</code> CNA variance explained), <code>MOFA_F7</code> captured the luminal/ER axis (<code>Subtype R&sup2; = {f7_row['R2_subtype_clean']:.2f}</code>), <code>MOFA_F8</code> captured immune infiltration (<code>Immune R&sup2; = {f8_row['R2_immune_score']:.2f}</code>), and post-hoc factor <code>MOFA_F9</code> explained <code>{f9_row['r2_sum_pct']:.2f}%</code> summed variance (<code>OS adj. HR = {f9_row['OS_adj_hr']:.2f}</code>, <code>FDR = {fmt_p(f9_row['OS_adj_fdr'])}</code>; <code>PFI FDR = {fmt_p(f9_row['PFI_adj_fdr'])}</code>).</p>

<div class="table-wrap">{mofa_tbl}</div>

<p>Signed WGCNA selected soft-threshold power <code>&beta; = {wi['chosen_beta']}</code> (scale-free fit <code>R&sup2; = {wi['chosen_beta_r2']:.4f}</code>) and assigned <code>{wi['assigned_genes']:,}</code> genes into <code>{wi['n_modules']}</code> modules (<code>{wi['unassigned_me0_genes']}</code> in <code>ME0</code>). <code>ME2</code> (<code>{int(me2_row['n_genes'])}</code> genes; hub genes <code>{me2_row['top5_hub_genes']}</code>) tracked subtype (<code>R&sup2; = {me2_row['R2_subtype']:.2f}</code>) and showed stronger protective association after non-circular <code>LOMO</code> immune and stromal adjustment (<code>OS HR = {me2_sup['os_hr']:.2f}</code>, <code>p = {fmt_p(me2_sup['os_p'])}</code>; <code>PFI HR = {me2_sup['pfi_hr']:.2f}</code>, <code>p = {fmt_p(me2_sup['pfi_p'])}</code>), consistent with microenvironment suppression, yet attenuated after ER IHC adjustment. <code>ME3</code> (<code>{int(me3_row['n_genes'])}</code> genes) tracked stromal infiltration (<code>R&sup2; = {me3_row['R2_stromal']:.2f}</code>).</p>

<div class="table-wrap">{wgcna_tbl}</div>

<p>To prevent optimistic benchmarking, we upgraded the <code>5&times;5</code> repeated stratified CV (<code>n = {s3['benchmark_complete_case_n']}</code>) to use (1) a full 4-level AJCC clinical stage baseline (<code>Clinical (Age+4-Stage)</code>), (2) 3-fold inner-CV <code>alpha</code> tuning for <code>CoxnetSurvivalAnalysis</code>, (3) fully leak-free <code>Inductive PCA</code> (variance filtering, scaling, and PCA fitted strictly inside each training fold on full <code>20,530</code> mRNA and <code>24,776</code> CNA features), (4) <code>Uno's IPCW C-index</code> and <code>5-year Brier Score</code>, and (5) the Nadeau&ndash;Bengio (2003) corrected resampled paired t-test. Although multi-omics point estimates improved <code>PFI</code> discrimination and calibration modestly, none cleared <code>p &lt; 0.05</code> after correcting for split overlap.</p>

<div class="table-wrap">{bench_tbl}</div>

<figure>
  <img src="figures/fig3_mofa_wgcna_multiomics_audit.png" alt="Stage 03 MOFA+ variance explained, factor drivers, WGCNA forest plot, and upgraded 5x5 OOF survival benchmark">
  <figcaption><strong>Figure 3.</strong> Multi-omics integration and upgraded survival benchmarking. <strong>A.</strong> Per-view variance explained (<code>R&sup2;%</code>) by <code>{s3['mofa_n_active_factors']}</code> active <code>MOFA+</code> factors. <strong>B.</strong> Factor variance explained by biology versus <code>TSS</code>. <strong>C.</strong> Age- and stage-adjusted hazard ratios for WGCNA module eigengenes and top <code>MOFA+</code> factors. <strong>D.</strong> Repeated <code>5&times;5</code> OOF Harrell's C-index with inner-CV <code>&alpha;</code> tuning against the <code>Clinical (Age+4-Stage)</code> baseline.</figcaption>
</figure>

<h2 id="sec4">4. Perturbation Audit &amp; 4-Tier Verdicts (H4)</h2>
<p>We evaluated five perturbation families (<code>P1&ndash;P5</code>) across endpoints (<code>OS</code>, <code>PFI</code>, <code>DSS</code>), RPPA subset selection, <code>TSS</code> stratification and leave-one-largest-site-out (<code>TSS={hyp['top_entities_tested']['largest_tss_left_out']}</code>), QC/missingness choices, and non-circular <code>LOMO</code> immune/stromal adjustment. Only claims passing 100% of applicable checks with consistent direction and significance received <code>ROBUST</code>.</p>

<div class="table-wrap">{verdict_tbl}</div>

<figure>
  <img src="figures/fig4_perturbation_and_verdict_audit.png" alt="Stage 04 counterfactual perturbation forest plot and 4-tier verdict summary">
  <figcaption><strong>Figure 4.</strong> Counterfactual stability and final verdicts. <strong>A.</strong> Adjusted hazard ratios for <code>{hyp['top_entities_tested']['top_mofa_factor']}</code> across <code>P1&ndash;P5</code> perturbations; the only interval crossing <code>1.0</code> occurred on <code>PFI</code> after <code>LOMO</code> immune and stromal adjustment. <strong>B.</strong> Programmatic 4-tier verdict summary across <code>H1&ndash;H4</code> and key clinical/multi-omics predictors.</figcaption>
</figure>

<h2 id="sec5">5. Limitations and Untested Space</h2>
<p>These findings remain scoped to retrospective public TCGA-BRCA matrices and do not establish causal mechanisms or clinical utility without external validation:</p>
<ul>
{lim_li}
</ul>

<div class="doc-footer">
  Generated deterministically from <code>src/05_build_report.py</code> and <code>results/tables/key_metrics.json</code>
  (schema <code>{key_metrics['schema_version']}</code>, timestamp <code>{key_metrics['generated_at_utc']}</code>).
  Figures are stored as 300-DPI PNG and vector SVG under <code>results/figures/</code>.
  Peak RSS across Stages 0.5&ndash;04 remained at <code>&le; {max_peak_ram:.4f} GiB</code> (budget <code>&le; 10.0 GiB</code>).
</div>

<div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
  <img id="lightbox-img" src="" alt="Expanded figure view">
</div>
<script>
  document.querySelectorAll('figure img').forEach(function (img) {{
    img.addEventListener('click', function () {{
      document.getElementById('lightbox-img').src = img.src;
      document.getElementById('lightbox').classList.add('open');
    }});
  }});
  document.addEventListener('keydown', function (e) {{
    if (e.key === 'Escape') document.getElementById('lightbox').classList.remove('open');
  }});
</script>
</body>
</html>
"""
    REPORT_HTML.write_text(html, encoding="utf-8")
    print(f"[OK] Wrote {REPORT_HTML.relative_to(REPO_ROOT)} ({len(html):,} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
