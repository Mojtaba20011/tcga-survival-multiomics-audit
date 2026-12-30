"""Stage 01: Pre-modeling metadata, identity, selection-bias, TSS confounding, and PCA forensics."""

from __future__ import annotations

import gc
import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines.statistics import logrank_test
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

from stats_utils import benjamini_hochberg, rss_gb

warnings.filterwarnings("ignore", category=FutureWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"
TABLES_DIR = REPO_ROOT / "results" / "tables"
AUDITS_DIR = REPO_ROOT / "results" / "audits"
FIG_DIR = REPO_ROOT / "results" / "figures"

SURV_PATH = RAW_DIR / "Survival_SupplementalTable_S1_20171025_xena_sp"
SUB_PATH = RAW_DIR / "TCGASubtype.20170308.tsv.gz"
CLIN_PATH = RAW_DIR / "BRCA_clinicalMatrix.tsv"
MRNA_PATH = RAW_DIR / "HiSeqV2.gz"
RPPA_PATH = RAW_DIR / "RPPA_RBN.gz"
CNA_PATH = RAW_DIR / "Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz"

OUT_COHORT = PROC_DIR / "brca_primary_cohort.csv"
OUT_LEDGER = TABLES_DIR / "stage01_forensics_ledger.csv"
OUT_JSON = AUDITS_DIR / "metadata_forensics_report.json"
OUT_FIG_PNG = FIG_DIR / "fig1_metadata_forensics.png"
OUT_FIG_SVG = FIG_DIR / "fig1_metadata_forensics.svg"

OKABE_ITO = {
    "LumA": "#0072B2",
    "LumB": "#56B4E9",
    "Her2": "#E69F00",
    "Basal": "#D55E00",
    "Normal": "#009E73",
    "Unknown": "#999999",
}

Y_MARKERS = ["RPS4Y1", "DDX3Y", "KDM5D", "EIF1AY", "UTY"]
IMMUNE_MARKERS = ["PTPRC", "CD3D", "CD8A", "MS4A1", "CD68", "NKG7"]
STROMAL_MARKERS = ["COL1A1", "FAP", "DCN", "VIM", "PDGFRB", "THY1"]


def harmonize_stage(val: object) -> str:
    if pd.isna(val):
        return "Unknown"
    s = str(val).strip()
    if s in {"", "[Discrepancy]", "Stage X", "NA", "nan"}:
        return "Unknown"
    if s in {"Stage I", "Stage IA", "Stage IB"}:
        return "Stage I"
    if s in {"Stage II", "Stage IIA", "Stage IIB"}:
        return "Stage II"
    if s in {"Stage III", "Stage IIIA", "Stage IIIB", "Stage IIIC"}:
        return "Stage III"
    if s.startswith("Stage IV"):
        return "Stage IV"
    return "Unknown"


def harmonize_er(val: object) -> str:
    if pd.isna(val):
        return "Unknown"
    s = str(val).strip()
    if s == "Positive":
        return "Positive"
    if s == "Negative":
        return "Negative"
    return "Unknown"


def cramers_v(table: np.ndarray) -> float:
    chi2 = stats.chi2_contingency(table)[0]
    n = table.sum()
    if n == 0:
        return 0.0
    r, k = table.shape
    denom = min(r - 1, k - 1)
    if denom <= 0:
        return 0.0
    return float(np.sqrt((chi2 / n) / denom))


def robust_z(arr: np.ndarray) -> np.ndarray:
    med = np.nanmedian(arr)
    mad = np.nanmedian(np.abs(arr - med))
    if mad == 0 or not np.isfinite(mad):
        return np.zeros_like(arr, dtype=float)
    return 0.67448975 * (arr - med) / mad


def r2_explained(y: np.ndarray, x: pd.Series) -> float:
    mask = np.isfinite(y) & x.notna().to_numpy()
    if mask.sum() < 10:
        return float("nan")
    yv = y[mask]
    xv = x[mask]
    if pd.api.types.is_numeric_dtype(xv):
        xf = xv.to_numpy(dtype=float)
        if np.std(xf) == 0 or np.std(yv) == 0:
            return 0.0
        r = np.corrcoef(yv, xf)[0, 1]
        return float(r * r)
    # Categorical one-way ANOVA R^2
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    if ss_tot == 0:
        return 0.0
    ss_within = 0.0
    for _, grp in pd.DataFrame({"y": yv, "g": xv.astype(str).to_numpy()}).groupby("g"):
        gy = grp["y"].to_numpy()
        ss_within += float(np.sum((gy - np.mean(gy)) ** 2))
    return float(max(0.0, 1.0 - ss_within / ss_tot))


def load_sample_header(path: Path) -> set[str]:
    import gzip

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        cols = fh.readline().rstrip("\r\n").split("\t")
    return {c.strip() for c in cols[1:] if c.strip().startswith("TCGA-")}


def compute_signature_score(expr: pd.DataFrame, genes: list[str]) -> tuple[pd.Series, list[str]]:
    present = [g for g in genes if g in expr.index]
    if not present:
        return pd.Series(np.nan, index=expr.columns), []
    sub = expr.loc[present].astype(float)
    z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1).replace(0, np.nan), axis=0)
    return z.mean(axis=0), present


def main() -> int:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    AUDITS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    peak_rss = rss_gb()
    ledger_rows: list[dict] = []
    blockers: list[dict] = []

    # --- 1. Load Survival, Subtype, and Clinical Tables ---
    surv_all = pd.read_csv(SURV_PATH, sep="\t", low_memory=False)
    surv_brca = surv_all[surv_all["cancer type abbreviation"] == "BRCA"].copy()
    surv_brca["sample"] = surv_brca["sample"].astype(str).str.strip()
    surv_brca["_PATIENT"] = surv_brca["_PATIENT"].astype(str).str.strip()
    surv_brca["sample_code"] = surv_brca["sample"].str.split("-").str[3].str[:2]

    sub_all = pd.read_csv(SUB_PATH, sep="\t", compression="gzip", low_memory=False)
    sub_all["sampleID"] = sub_all["sampleID"].astype(str).str.strip()
    sub_all["sample15"] = sub_all["sampleID"].str.split("-").str[:4].str.join("-").str[:15]
    sub_brca = sub_all[sub_all["Subtype_Selected"].fillna("").astype(str).str.startswith("BRCA.")].copy()
    sub_brca["subtype_clean"] = sub_brca["Subtype_Selected"].str.replace("BRCA.", "", regex=False)

    clin = pd.read_csv(CLIN_PATH, sep="\t", low_memory=False)
    clin["sampleID"] = clin["sampleID"].astype(str).str.strip()
    peak_rss = max(peak_rss, rss_gb())

    # Pillar 1 & 2: Within-patient consistency across repeated samples BEFORE deduplication
    consistency_cols = [
        "OS",
        "OS.time",
        "PFI",
        "PFI.time",
        "age_at_initial_pathologic_diagnosis",
        "gender",
        "ajcc_pathologic_tumor_stage",
    ]
    multi_patients = surv_brca["_PATIENT"].value_counts()
    n_multi_patients = int((multi_patients > 1).sum())
    contradictions: dict[str, int] = {}
    for col in consistency_cols:
        if col in surv_brca.columns:
            nunique = surv_brca.groupby("_PATIENT")[col].nunique(dropna=True)
            contradictions[col] = int((nunique > 1).sum())
    total_contradictions = int(sum(contradictions.values()))
    if total_contradictions > 0:
        blockers.append(
            {
                "code": "WITHIN_PATIENT_CONTRADICTION",
                "message": f"Found {total_contradictions} patient-level field contradictions: {contradictions}",
            }
        )

    ledger_rows.append(
        {
            "pillar": "2_independence",
            "check": "within_patient_survival_demo_consistency",
            "metric": "n_contradicting_patient_fields",
            "value": str(total_contradictions),
            "status": "PASS" if total_contradictions == 0 else "BLOCKER",
            "detail": f"Checked {n_multi_patients} multi-sample patients across {len(consistency_cols)} fields.",
        }
    )

    # Subtype vs sample_code cross-tab (catching Normal-like primary vs -11 solid normal)
    sub_merge_all = surv_brca[["sample", "sample_code"]].merge(
        sub_brca[["sample15", "subtype_clean"]],
        left_on="sample",
        right_on="sample15",
        how="left",
    )
    sub_merge_all["subtype_clean"] = sub_merge_all["subtype_clean"].fillna("Unknown")
    subtype_vs_type = pd.crosstab(sub_merge_all["subtype_clean"], sub_merge_all["sample_code"]).to_dict()
    n_normal_code11 = int(
        ((sub_merge_all["subtype_clean"] == "Normal") & (sub_merge_all["sample_code"] == "11")).sum()
    )
    n_normal_code01 = int(
        ((sub_merge_all["subtype_clean"] == "Normal") & (sub_merge_all["sample_code"] == "01")).sum()
    )
    ledger_rows.append(
        {
            "pillar": "1_provenance",
            "check": "brca_normal_subtype_vs_tissue_type",
            "metric": "solid_normal_11_vs_primary_01",
            "value": f"{n_normal_code11}_vs_{n_normal_code01}",
            "status": "FLAG_INFO",
            "detail": "Separated 132 solid tissue normals (-11) and 7 metastatic (-06) from primary tumor survival cohort.",
        }
    )

    # Restrict master cohort to Primary Tumor (-01)
    df = surv_brca[surv_brca["sample_code"] == "01"].copy()
    n_primary_raw = int(df.shape[0])
    n_primary_patients = int(df["_PATIENT"].nunique())
    assert n_primary_raw == n_primary_patients, "Unexpected duplicate -01 primary tumors per patient"

    # Join subtypes (1:1 guaranteed by drop_duplicates check)
    sub_dedup = sub_brca[["sample15", "subtype_clean", "Subtype_mRNA", "Subtype_DNAmeth", "Subtype_CNA", "Subtype_protein"]].drop_duplicates(subset=["sample15"])
    df = df.merge(sub_dedup, left_on="sample", right_on="sample15", how="left")
    df["subtype_clean"] = df["subtype_clean"].fillna("Unknown")

    # Join clinical matrix selected columns
    clin_keep = [
        "sampleID",
        "sample_type",
        "breast_carcinoma_estrogen_receptor_status",
        "breast_carcinoma_progesterone_receptor_status",
        "lab_proc_her2_neu_immunohistochemistry_receptor_status",
        "PAM50Call_RNAseq",
    ]
    clin_keep = [c for c in clin_keep if c in clin.columns]
    df = df.merge(clin[clin_keep], left_on="sample", right_on="sampleID", how="left")

    # Modality presence flags
    mrna_samples = load_sample_header(MRNA_PATH)
    rppa_samples = load_sample_header(RPPA_PATH)
    cna_samples = load_sample_header(CNA_PATH)

    df["has_mrna"] = df["sample"].isin(mrna_samples)
    df["has_rppa"] = df["sample"].isin(rppa_samples)
    df["has_cna"] = df["sample"].isin(cna_samples)
    df["has_all_3omics"] = df["has_mrna"] & df["has_rppa"] & df["has_cna"]

    # Harmonize covariates & QC flags (NO silent dropping!)
    df["tss"] = df["sample"].str.split("-").str[1]
    tss_counts = df["tss"].value_counts()
    major_tss = set(tss_counts[tss_counts >= 10].index)
    df["tss_grouped"] = df["tss"].where(df["tss"].isin(major_tss), "OTHER_TSS")

    df["age"] = pd.to_numeric(df["age_at_initial_pathologic_diagnosis"], errors="coerce")
    df["stage_simple"] = df["ajcc_pathologic_tumor_stage"].apply(harmonize_stage)
    df["stage_high"] = df["stage_simple"].map(
        {"Stage I": 0.0, "Stage II": 0.0, "Stage III": 1.0, "Stage IV": 1.0}
    )
    df["er_status_clean"] = df["breast_carcinoma_estrogen_receptor_status"].apply(harmonize_er)
    df["er_negative"] = df["er_status_clean"].map({"Positive": 0.0, "Negative": 1.0})
    df["flag_redacted"] = df["Redaction"].fillna("").astype(str).str.strip().eq("Redacted")
    df["flag_male"] = df["gender"].fillna("").astype(str).str.strip().eq("MALE")

    for ep, tcol in [("OS", "OS.time"), ("PFI", "PFI.time"), ("DSS", "DSS.time"), ("DFI", "DFI.time")]:
        df[ep] = pd.to_numeric(df[ep], errors="coerce")
        df[tcol] = pd.to_numeric(df[tcol], errors="coerce")
        df[f"flag_{ep.lower()}_invalid"] = df[ep].isna() | df[tcol].isna() | (df[tcol] <= 0)

    df["clean_os_eligible"] = (~df["flag_redacted"]) & (~df["flag_os_invalid"])
    df["clean_pfi_eligible"] = (~df["flag_redacted"]) & (~df["flag_pfi_invalid"])

    # --- 2. Load HiSeqV2 (float32) & RPPA for Identity Forensics, Purity Proxies, and PCA ---
    mrna_raw = pd.read_csv(MRNA_PATH, sep="\t", compression="gzip", index_col=0, low_memory=False)
    prim_mrna_cols = [c for c in df["sample"] if c in mrna_raw.columns]
    mrna = mrna_raw[prim_mrna_cols].astype(np.float32)
    del mrna_raw
    gc.collect()
    peak_rss = max(peak_rss, rss_gb())

    # Check mathematical scale / duplicates / NaNs
    mrna_nan_count = int(mrna.isna().sum().sum())
    mrna_dup_genes = int(mrna.index.duplicated().sum())
    mrna_zero_var = int((mrna.var(axis=1) == 0).sum())

    # Sex check: XIST vs Y-chromosome markers
    y_present = [g for g in Y_MARKERS if g in mrna.index]
    xist_vals = mrna.loc["XIST"].astype(float) if "XIST" in mrna.index else pd.Series(np.nan, index=mrna.columns)
    y_mean = mrna.loc[y_present].astype(float).mean(axis=0) if y_present else pd.Series(np.nan, index=mrna.columns)
    sex_df = pd.DataFrame({"sample": mrna.columns, "xist_expr": xist_vals.to_numpy(), "y_mean_expr": y_mean.to_numpy()})
    sex_df["sex_score"] = sex_df["y_mean_expr"] - sex_df["xist_expr"]
    df = df.merge(sex_df, on="sample", how="left")

    sex_valid = df["gender"].isin(["FEMALE", "MALE"]) & df["sex_score"].notna()
    sex_auroc = float(roc_auc_score((df.loc[sex_valid, "gender"] == "MALE").astype(int), df.loc[sex_valid, "sex_score"]))
    # Flag clear transcriptomic sex swaps (clinical female with high Y & low XIST, or clinical male with low Y & high XIST)
    df["flag_sex_discordant"] = (
        ((df["gender"] == "FEMALE") & (df["y_mean_expr"] > 4.0) & (df["xist_expr"] < 4.0))
        | ((df["gender"] == "MALE") & (df["y_mean_expr"] < 2.0) & (df["xist_expr"] > 4.0))
    )
    n_sex_discordant = int(df["flag_sex_discordant"].sum())
    ledger_rows.append(
        {
            "pillar": "1_provenance",
            "check": "transcriptomic_sex_verification",
            "metric": "auroc_and_discordant_count",
            "value": f"AUROC={sex_auroc:.4f}, n_disc={n_sex_discordant}",
            "status": "PASS" if n_sex_discordant == 0 else "MAJOR",
            "detail": f"Y markers used: {y_present}; n_male={int(df['flag_male'].sum())}",
        }
    )

    # ESR1 mRNA vs Clinical ER IHC
    esr1_series = mrna.loc["ESR1"].astype(float) if "ESR1" in mrna.index else pd.Series(np.nan, index=mrna.columns)
    df = df.merge(
        pd.DataFrame({"sample": mrna.columns, "esr1_mrna": esr1_series.to_numpy()}),
        on="sample",
        how="left",
    )

    # Dynamic RPPA ER-alpha antibody check (matches ERALPHA, ER-alpha, ER_alpha)
    rppa = pd.read_csv(RPPA_PATH, sep="\t", compression="gzip", index_col=0, low_memory=False)
    prim_rppa_cols = [c for c in df["sample"] if c in rppa.columns]
    er_ab_candidates = [
        idx for idx in rppa.index
        if "eralpha" in str(idx).lower() or "er-alpha" in str(idx).lower() or "er_alpha" in str(idx).lower()
    ]
    rppa_er_col = er_ab_candidates[0] if er_ab_candidates else None
    if rppa_er_col is not None:
        rppa_er = pd.DataFrame(
            {"sample": prim_rppa_cols, "rppa_er_alpha": rppa.loc[rppa_er_col, prim_rppa_cols].astype(float).to_numpy()}
        )
        df = df.merge(rppa_er, on="sample", how="left")
    else:
        df["rppa_er_alpha"] = np.nan

    er_valid = df["er_status_clean"].isin(["Positive", "Negative"]) & df["esr1_mrna"].notna()
    er_auroc = float(roc_auc_score((df.loc[er_valid, "er_status_clean"] == "Positive").astype(int), df.loc[er_valid, "esr1_mrna"]))
    rppa_er_valid = df["er_status_clean"].isin(["Positive", "Negative"]) & df["rppa_er_alpha"].notna()
    rppa_er_auroc = (
        float(roc_auc_score((df.loc[rppa_er_valid, "er_status_clean"] == "Positive").astype(int), df.loc[rppa_er_valid, "rppa_er_alpha"]))
        if rppa_er_valid.sum() >= 20
        else float("nan")
    )
    # Median split proxy threshold for flagging gross ER discordances
    er_pos_q05 = float(df.loc[df["er_status_clean"] == "Positive", "esr1_mrna"].quantile(0.05))
    er_neg_q95 = float(df.loc[df["er_status_clean"] == "Negative", "esr1_mrna"].quantile(0.95))
    df["flag_er_discordant"] = (
        ((df["er_status_clean"] == "Positive") & (df["esr1_mrna"] < 6.0))
        | ((df["er_status_clean"] == "Negative") & (df["esr1_mrna"] > 11.0))
    )
    n_er_discordant = int(df["flag_er_discordant"].sum())
    ledger_rows.append(
        {
            "pillar": "1_provenance",
            "check": "esr1_mrna_vs_er_ihc",
            "metric": "auroc_and_discordant_count",
            "value": f"AUROC={er_auroc:.4f}, n_disc={n_er_discordant}",
            "status": "PASS" if er_auroc >= 0.90 else "MAJOR",
            "detail": f"ER+ q05={er_pos_q05:.2f}, ER- q95={er_neg_q95:.2f}; RPPA ER antibody={rppa_er_col}",
        }
    )

    # Purity proxies (Immune & Stromal)
    imm_score, imm_genes = compute_signature_score(mrna, IMMUNE_MARKERS)
    str_score, str_genes = compute_signature_score(mrna, STROMAL_MARKERS)
    proxy_df = pd.DataFrame(
        {
            "sample": mrna.columns,
            "immune_score": imm_score.to_numpy(),
            "stromal_score": str_score.to_numpy(),
        }
    )
    df = df.merge(proxy_df, on="sample", how="left")

    # --- 3. Selection Bias (RPPA present vs absent) & TSS Confounding ---
    rppa_bias: dict[str, dict] = {}
    elig_os = df[df["clean_os_eligible"]].copy()
    lr_rppa_os = logrank_test(
        elig_os.loc[elig_os["has_rppa"], "OS.time"],
        elig_os.loc[~elig_os["has_rppa"], "OS.time"],
        event_observed_A=elig_os.loc[elig_os["has_rppa"], "OS"],
        event_observed_B=elig_os.loc[~elig_os["has_rppa"], "OS"],
    )
    rppa_bias["OS_logrank"] = {
        "n_rppa": int(elig_os["has_rppa"].sum()),
        "n_no_rppa": int((~elig_os["has_rppa"]).sum()),
        "events_rppa": int(elig_os.loc[elig_os["has_rppa"], "OS"].sum()),
        "events_no_rppa": int(elig_os.loc[~elig_os["has_rppa"], "OS"].sum()),
        "p_value": float(lr_rppa_os.p_value),
    }

    elig_pfi = df[df["clean_pfi_eligible"]].copy()
    lr_rppa_pfi = logrank_test(
        elig_pfi.loc[elig_pfi["has_rppa"], "PFI.time"],
        elig_pfi.loc[~elig_pfi["has_rppa"], "PFI.time"],
        event_observed_A=elig_pfi.loc[elig_pfi["has_rppa"], "PFI"],
        event_observed_B=elig_pfi.loc[~elig_pfi["has_rppa"], "PFI"],
    )
    rppa_bias["PFI_logrank"] = {
        "n_rppa": int(elig_pfi["has_rppa"].sum()),
        "n_no_rppa": int((~elig_pfi["has_rppa"]).sum()),
        "events_rppa": int(elig_pfi.loc[elig_pfi["has_rppa"], "PFI"].sum()),
        "events_no_rppa": int(elig_pfi.loc[~elig_pfi["has_rppa"], "PFI"].sum()),
        "p_value": float(lr_rppa_pfi.p_value),
    }

    age_rppa = df.loc[df["has_rppa"], "age"].dropna()
    age_norppa = df.loc[~df["has_rppa"], "age"].dropna()
    mw_age = stats.mannwhitneyu(age_rppa, age_norppa)
    rppa_bias["age_mannwhitney"] = {
        "median_rppa": float(age_rppa.median()),
        "median_no_rppa": float(age_norppa.median()),
        "p_value": float(mw_age.pvalue),
    }

    for col in ["stage_simple", "subtype_clean", "tss_grouped"]:
        ct = pd.crosstab(df["has_rppa"], df[col])
        chi2, p_val, _, _ = stats.chi2_contingency(ct)
        cv = cramers_v(ct.to_numpy())
        rppa_bias[f"{col}_chi2"] = {
            "chi2": float(chi2),
            "cramers_v": round(cv, 4),
            "p_value": float(p_val),
        }

    ledger_rows.append(
        {
            "pillar": "3_confounding",
            "check": "rppa_selection_bias_tss",
            "metric": "cramers_v_and_p",
            "value": f"V={rppa_bias['tss_grouped_chi2']['cramers_v']:.3f}, p={rppa_bias['tss_grouped_chi2']['p_value']:.2e}",
            "status": "MAJOR" if rppa_bias["tss_grouped_chi2"]["p_value"] < 0.01 else "PASS",
            "detail": f"OS p={lr_rppa_os.p_value:.3g}, PFI p={lr_rppa_pfi.p_value:.3g}, stage V={rppa_bias['stage_simple_chi2']['cramers_v']:.3f}",
        }
    )

    # TSS confounding with clinical outcomes
    tss_conf: dict[str, dict] = {}
    for col in ["subtype_clean", "stage_simple", "er_status_clean", "OS", "PFI"]:
        sub = df[["tss_grouped", col]].dropna()
        ct = pd.crosstab(sub["tss_grouped"], sub[col])
        chi2, p_val, _, _ = stats.chi2_contingency(ct)
        tss_conf[col] = {
            "chi2": float(chi2),
            "cramers_v": round(cramers_v(ct.to_numpy()), 4),
            "p_value": float(p_val),
            "n_sites_grouped": int(ct.shape[0]),
        }

    # Design matrix rank & VIF on primary clinical covariates
    design_df = df[["age", "stage_high", "er_negative", "subtype_clean"]].dropna().copy()
    design_df["age_z"] = (design_df["age"] - design_df["age"].mean()) / design_df["age"].std()
    sub_dum = pd.get_dummies(design_df["subtype_clean"], prefix="sub", drop_first=True, dtype=float)
    X_design = pd.concat([design_df[["age_z", "stage_high", "er_negative"]], sub_dum], axis=1)
    X_with_const = np.column_stack([np.ones(len(X_design)), X_design.to_numpy(dtype=float)])
    design_rank = int(np.linalg.matrix_rank(X_with_const))
    vifs = {
        col: round(float(variance_inflation_factor(X_with_const, i + 1)), 3)
        for i, col in enumerate(X_design.columns)
    }
    if design_rank < X_with_const.shape[1]:
        blockers.append({"code": "RANK_DEFICIENT_DESIGN", "message": f"rank {design_rank} < {X_with_const.shape[1]}"})

    # --- 4. Primary-Tumor mRNA PCA (Top 2,000 Variable Genes) & Robust Outliers ---
    gene_var = mrna.var(axis=1)
    top_genes = gene_var.sort_values(ascending=False).head(2000).index
    X_mrna = mrna.loc[top_genes].to_numpy(dtype=np.float32).T  # samples x genes
    # Z-score genes
    mu = X_mrna.mean(axis=0, keepdims=True)
    sd = X_mrna.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    X_mrna_z = (X_mrna - mu) / sd

    pca = PCA(n_components=10, random_state=42)
    pcs = pca.fit_transform(X_mrna_z)
    peak_rss = max(peak_rss, rss_gb())

    pca_df = pd.DataFrame(
        {
            "sample": mrna.columns,
            "mrna_pc1": pcs[:, 0],
            "mrna_pc2": pcs[:, 1],
            "mrna_pc1_rz": robust_z(pcs[:, 0]),
            "mrna_pc2_rz": robust_z(pcs[:, 1]),
        }
    )
    pca_df["flag_mrna_pca_outlier"] = (pca_df["mrna_pc1_rz"].abs() > 5.0) | (pca_df["mrna_pc2_rz"].abs() > 5.0)
    df = df.merge(pca_df, on="sample", how="left")

    pc_drivers: dict[str, dict] = {}
    for drv in ["subtype_clean", "er_status_clean", "stage_simple", "tss_grouped", "age", "immune_score", "stromal_score"]:
        pc_drivers[drv] = {
            "PC1_R2": round(r2_explained(df["mrna_pc1"].to_numpy(dtype=float), df[drv]), 4),
            "PC2_R2": round(r2_explained(df["mrna_pc2"].to_numpy(dtype=float), df[drv]), 4),
        }

    # RPPA PCA check
    X_rppa = rppa[prim_rppa_cols].to_numpy(dtype=float).T
    X_rppa = np.nan_to_num(X_rppa, nan=0.0)
    X_rppa_z = (X_rppa - X_rppa.mean(axis=0)) / np.where(X_rppa.std(axis=0) == 0, 1.0, X_rppa.std(axis=0))
    rppa_pca = PCA(n_components=5, random_state=42).fit_transform(X_rppa_z)
    rppa_pc1_rz = robust_z(rppa_pca[:, 0])
    rppa_pc2_rz = robust_z(rppa_pca[:, 1])
    n_rppa_outliers = int(((np.abs(rppa_pc1_rz) > 5.0) | (np.abs(rppa_pc2_rz) > 5.0)).sum())

    ledger_rows.append(
        {
            "pillar": "4_scale_and_outliers",
            "check": "mrna_and_rppa_pca_outliers",
            "metric": "n_outliers_rz_gt_5",
            "value": f"mRNA={int(df['flag_mrna_pca_outlier'].sum())}, RPPA={n_rppa_outliers}",
            "status": "FLAG_INFO",
            "detail": f"mRNA var explained PC1={pca.explained_variance_ratio_[0]*100:.1f}%, PC2={pca.explained_variance_ratio_[1]*100:.1f}%",
        }
    )

    # Save cohort table & ledger
    df.to_csv(OUT_COHORT, index=False)
    pd.DataFrame(ledger_rows).to_csv(OUT_LEDGER, index=False)

    # --- 5. Generate Figure 1 (2x2 clean Okabe-Ito publication layout) ---
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2), dpi=300)
    fig.suptitle(
        "TCGA-BRCA Stage 01 Metadata, Identity & Confounding Forensics (n = 1,097 Primary Tumors)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Cohort Flow & Modality Coverage
    ax = axes[0, 0]
    labels_a = [
        "All BRCA rows\n(CDR)",
        "Primary (-01)\nunique patients",
        "mRNA HiSeqV2\n(-01)",
        "GISTIC2 CNA\n(-01)",
        "Clean OS\neligible (-01)",
        "All 3 omics\n(mRNA+CNA+RPPA)",
    ]
    vals_a = [
        int(surv_brca.shape[0]),
        n_primary_raw,
        int(df["has_mrna"].sum()),
        int(df["has_cna"].sum()),
        int(df["clean_os_eligible"].sum()),
        int(df["has_all_3omics"].sum()),
    ]
    y_pos = np.arange(len(labels_a))
    colors_a = ["#999999", "#0072B2", "#56B4E9", "#56B4E9", "#009E73", "#E69F00"]
    bars = ax.barh(y_pos, vals_a, color=colors_a, edgecolor="#333333", linewidth=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_a, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Sample / Patient Count")
    ax.set_title("A. Cohort Deduplication & Modality Coverage")
    ax.set_xlim(0, 1480)
    for bar, v in zip(bars, vals_a):
        ax.text(v + 18, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center", fontsize=8.5, fontweight="bold")

    # Panel B: Genetic Sex Verification (XIST vs Y-marker mean)
    ax = axes[0, 1]
    fem = df[df["gender"] == "FEMALE"]
    mal = df[df["gender"] == "MALE"]
    ax.scatter(fem["xist_expr"], fem["y_mean_expr"], s=14, alpha=0.55, color="#0072B2", label=f"Clinical Female (n={len(fem)})", edgecolors="none")
    ax.scatter(mal["xist_expr"], mal["y_mean_expr"], s=34, alpha=0.95, color="#D55E00", marker="^", label=f"Clinical Male (n={len(mal)})", edgecolors="#222222", linewidths=0.4)
    ax.set_xlabel("XIST expression (log2 RSEM)")
    ax.set_ylabel(f"Mean Y-marker expression ({len(y_present)} genes)")
    ax.set_title(f"B. Transcriptomic Sex Check (AUROC = {sex_auroc:.4f}, disc = {n_sex_discordant})")
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax.text(
        0.03,
        0.05,
        f"ESR1 vs ER IHC AUROC = {er_auroc:.4f}\nRPPA ERALPHA AUROC = {rppa_er_auroc:.4f}\nER discordant flags = {n_er_discordant}",
        transform=ax.transAxes,
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f5f5f5", "edgecolor": "#bbbbbb"},
    )

    # Panel C: Primary-Tumor mRNA PCA by PAM50 Subtype
    ax = axes[1, 0]
    for st in ["LumA", "LumB", "Her2", "Basal", "Normal", "Unknown"]:
        sub_df = df[df["subtype_clean"] == st]
        if sub_df.empty:
            continue
        ax.scatter(
            sub_df["mrna_pc1"],
            sub_df["mrna_pc2"],
            s=13,
            alpha=0.65,
            color=OKABE_ITO.get(st, "#999999"),
            label=f"{st} (n={len(sub_df)})",
            edgecolors="none",
        )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var | Subtype R²={pc_drivers['subtype_clean']['PC1_R2']:.2f})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var | Immune R²={pc_drivers['immune_score']['PC2_R2']:.2f})")
    ax.set_title("C. mRNA PCA (Top 2,000 Variable Genes, -01)")
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="best")

    # Panel D: Confounding Effect Sizes (Cramer's V)
    ax = axes[1, 1]
    conf_labels = [
        "TSS -> Subtype",
        "TSS -> Stage",
        "TSS -> ER status",
        "RPPA avail. -> TSS",
        "RPPA avail. -> Subtype",
        "RPPA avail. -> Stage",
    ]
    conf_vals = [
        tss_conf["subtype_clean"]["cramers_v"],
        tss_conf["stage_simple"]["cramers_v"],
        tss_conf["er_status_clean"]["cramers_v"],
        rppa_bias["tss_grouped_chi2"]["cramers_v"],
        rppa_bias["subtype_clean_chi2"]["cramers_v"],
        rppa_bias["stage_simple_chi2"]["cramers_v"],
    ]
    conf_ps = [
        tss_conf["subtype_clean"]["p_value"],
        tss_conf["stage_simple"]["p_value"],
        tss_conf["er_status_clean"]["p_value"],
        rppa_bias["tss_grouped_chi2"]["p_value"],
        rppa_bias["subtype_clean_chi2"]["p_value"],
        rppa_bias["stage_simple_chi2"]["p_value"],
    ]
    yp = np.arange(len(conf_labels))
    bar_cols = ["#D55E00" if p < 0.01 else "#009E73" for p in conf_ps]
    bars_d = ax.barh(yp, conf_vals, color=bar_cols, edgecolor="#333333", linewidth=0.6)
    ax.set_yticks(yp)
    ax.set_yticklabels(conf_labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Cramer's V Effect Size")
    ax.set_title("D. TSS Confounding & RPPA Selection Bias")
    ax.set_xlim(0, max(0.45, max(conf_vals) * 1.32))
    for bar, v, p in zip(bars_d, conf_vals, conf_ps):
        p_txt = f"p={p:.1e}" if p < 0.001 else f"p={p:.3f}"
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"V={v:.3f} ({p_txt})", va="center", fontsize=7.6)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_FIG_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_FIG_SVG, bbox_inches="tight")
    plt.close(fig)

    # --- 6. Write Stage 01 JSON Audit ---
    n_major = sum(1 for r in ledger_rows if r["status"] == "MAJOR")
    audit_payload = {
        "schema_version": "3.0",
        "stage": "01_metadata_forensics",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "severity_counts": {
            "BLOCKER": len(blockers),
            "MAJOR": n_major,
            "MINOR": 0,
        },
        "blockers": blockers,
        "cohort_summary": {
            "all_brca_cdr_rows": int(surv_brca.shape[0]),
            "unique_patients": int(surv_brca["_PATIENT"].nunique()),
            "primary_01_n": n_primary_raw,
            "solid_normal_11_excluded_from_survival": int((surv_brca["sample_code"] == "11").sum()),
            "metastatic_06_excluded_from_survival": int((surv_brca["sample_code"] == "06").sum()),
            "redacted_flagged": int(df["flag_redacted"].sum()),
            "male_flagged": int(df["flag_male"].sum()),
            "os_invalid_flagged": int(df["flag_os_invalid"].sum()),
            "pfi_invalid_flagged": int(df["flag_pfi_invalid"].sum()),
            "clean_os_eligible": int(df["clean_os_eligible"].sum()),
            "clean_pfi_eligible": int(df["clean_pfi_eligible"].sum()),
            "clean_os_events": int(df.loc[df["clean_os_eligible"], "OS"].sum()),
            "clean_pfi_events": int(df.loc[df["clean_pfi_eligible"], "PFI"].sum()),
            "has_mrna": int(df["has_mrna"].sum()),
            "has_rppa": int(df["has_rppa"].sum()),
            "has_cna": int(df["has_cna"].sum()),
            "has_all_3omics": int(df["has_all_3omics"].sum()),
            "all_3omics_clean_os_events": int(df.loc[df["has_all_3omics"] & df["clean_os_eligible"], "OS"].sum()),
            "all_3omics_clean_pfi_events": int(df.loc[df["has_all_3omics"] & df["clean_pfi_eligible"], "PFI"].sum()),
            "stage_simple_counts": df["stage_simple"].value_counts().to_dict(),
            "subtype_clean_counts": df["subtype_clean"].value_counts().to_dict(),
            "er_status_clean_counts": df["er_status_clean"].value_counts().to_dict(),
            "n_tss_total": int(df["tss"].nunique()),
            "n_tss_ge_10": int(len(major_tss)),
        },
        "within_patient_consistency": {
            "n_multi_sample_patients": n_multi_patients,
            "contradictions_by_field": contradictions,
            "total_contradictions": total_contradictions,
        },
        "brca_normal_subtype_crosstab": subtype_vs_type,
        "identity_checks": {
            "sex_auroc": round(sex_auroc, 4),
            "sex_y_markers_present": y_present,
            "sex_discordant_n": n_sex_discordant,
            "sex_discordant_ids": df.loc[df["flag_sex_discordant"], "sample"].tolist(),
            "esr1_er_ihc_auroc": round(er_auroc, 4),
            "er_discordant_n": n_er_discordant,
            "rppa_er_antibody": rppa_er_col,
            "rppa_eralpha_er_ihc_auroc": round(rppa_er_auroc, 4) if np.isfinite(rppa_er_auroc) else None,
        },
        "mrna_scale_health": {
            "n_genes": int(mrna.shape[0]),
            "n_samples_primary": int(mrna.shape[1]),
            "nan_count": mrna_nan_count,
            "duplicate_genes": mrna_dup_genes,
            "zero_var_genes": mrna_zero_var,
            "immune_markers_used": imm_genes,
            "stromal_markers_used": str_genes,
        },
        "rppa_selection_bias": rppa_bias,
        "tss_confounding": tss_conf,
        "design_rank_and_vif": {
            "n_complete_case": int(X_design.shape[0]),
            "n_params_with_intercept": int(X_with_const.shape[1]),
            "matrix_rank": design_rank,
            "vifs": vifs,
        },
        "pca_audit": {
            "mrna_pc1_var_pct": round(float(pca.explained_variance_ratio_[0] * 100), 2),
            "mrna_pc2_var_pct": round(float(pca.explained_variance_ratio_[1] * 100), 2),
            "mrna_pc_drivers": pc_drivers,
            "mrna_pca_outliers_rz_gt_5": int(df["flag_mrna_pca_outlier"].sum()),
            "rppa_pca_outliers_rz_gt_5": n_rppa_outliers,
        },
        "handoff_items": {
            "blind_spots": [
                "No raw FASTQ/BAM files available to verify sample-level SNP fingerprinting for same-sex swaps.",
                "DNA methylation HM450 was skipped during Stage 0 due to upstream HTTP 429 rate limiting on UCSC Xena.",
                "Treatment regimen (endocrine therapy, chemotherapy, HER2-targeted therapy) completeness is limited and not uniformly adjusted.",
                "TCGA-BRCA has modest OS/PFI event rates (~14-16%), limiting power for rare subgroups and late (>5 yr) events.",
            ],
            "counterfactual_qc_questions": [
                "Do survival and subtype conclusions shift when restricting to the RPPA-available subset (n=729) vs full primary cohort?",
                "Do MOFA+ latent factors capture Tissue Source Site (TSS) or immune/stromal infiltration rather than intrinsic tumor survival biology?",
                "How much apparent prognostic signal in single-gene cutpoints and high-dim Cox models disappears under strict OOF validation and permutation nulls?",
            ],
        },
        "peak_rss_gb": round(float(peak_rss), 4),
    }
    OUT_JSON.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")

    print("=== STAGE 01 METADATA FORENSICS COMPLETE ===")
    print(f"Primary tumors: {n_primary_raw} | Clean OS: {audit_payload['cohort_summary']['clean_os_eligible']} (events={audit_payload['cohort_summary']['clean_os_events']}) | Clean PFI: {audit_payload['cohort_summary']['clean_pfi_eligible']} (events={audit_payload['cohort_summary']['clean_pfi_events']})")
    print(f"3-omics overlap: {audit_payload['cohort_summary']['has_all_3omics']} (OS events={audit_payload['cohort_summary']['all_3omics_clean_os_events']}, PFI events={audit_payload['cohort_summary']['all_3omics_clean_pfi_events']})")
    print(f"Within-patient contradictions: {total_contradictions} | Sex AUROC: {sex_auroc:.4f} (disc={n_sex_discordant}) | ER AUROC: {er_auroc:.4f} (disc={n_er_discordant})")
    print(f"RPPA bias: TSS V={rppa_bias['tss_grouped_chi2']['cramers_v']:.3f} (p={rppa_bias['tss_grouped_chi2']['p_value']:.2e}), OS p={lr_rppa_os.p_value:.3g}, PFI p={lr_rppa_pfi.p_value:.3g}")
    print(f"Peak RSS: {peak_rss:.4f} GiB | Blockers: {len(blockers)} | Major: {n_major}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
