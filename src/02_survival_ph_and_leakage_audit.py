"""Stage 02: Survival PH diagnostics (Schoenfeld), cutpoint optimism, and high-dim leakage audit (H1-H2)."""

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
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, proportional_hazard_test
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv

from stats_utils import (
    fit_cox_with_schoenfeld,
    harrell_c_index,
    naive_min_p_cutpoint,
    oof_cutpoint_evaluation,
    rss_gb,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"
TABLES_DIR = REPO_ROOT / "results" / "tables"
AUDITS_DIR = REPO_ROOT / "results" / "audits"
FIG_DIR = REPO_ROOT / "results" / "figures"

COHORT_PATH = PROC_DIR / "brca_primary_cohort.csv"
MRNA_PATH = RAW_DIR / "HiSeqV2.gz"

OUT_H1_CUT = TABLES_DIR / "stage02_h1_cutpoint_audit.csv"
OUT_H1_HD = TABLES_DIR / "stage02_h1_highdim_leakage.csv"
OUT_H2_PH = TABLES_DIR / "stage02_h2_schoenfeld_and_rescue.csv"
OUT_JSON = AUDITS_DIR / "stage02_survival_audit.json"
OUT_FIG_PNG = FIG_DIR / "fig2_survival_leakage_and_ph_audit.png"
OUT_FIG_SVG = FIG_DIR / "fig2_survival_leakage_and_ph_audit.svg"

CANONICAL_GENES = ["MKI67", "ESR1", "ERBB2", "TP53", "PTEN", "BRCA1", "AURKA", "FOXM1", "BCL2", "CD8A"]
LANDMARK_5Y_DAYS = 1826.25
N_CUT_PERM = 200
N_HD_PERM = 25
TOP_VAR_GENES = 2000
TOP_SCREEN_GENES = 50
SEED = 42


def fast_cox_score_abs_z(X: np.ndarray, times: np.ndarray, events: np.ndarray) -> np.ndarray:
    """Vectorized univariate Cox score statistic |z| across p columns (handles sorted risk sets)."""
    n, _ = X.shape
    order = np.argsort(-times, kind="mergesort")  # descending time => prefix is risk set
    Xs = np.asarray(X[order], dtype=np.float64)
    es = np.asarray(events[order], dtype=bool)
    risk_n = np.arange(1, n + 1, dtype=np.float64)[:, None]

    # Cumulative sums over risk sets
    s1 = np.cumsum(Xs, axis=0)
    s2 = np.cumsum(Xs * Xs, axis=0)
    mean_r = s1 / risk_n
    var_r = np.maximum(0.0, s2 / risk_n - mean_r * mean_r)

    U = np.sum(Xs[es] - mean_r[es], axis=0)
    I = np.sum(var_r[es], axis=0)
    z = np.zeros(X.shape[1], dtype=np.float64)
    valid = I > 1e-12
    z[valid] = np.abs(U[valid]) / np.sqrt(I[valid])
    return z


def eval_leaky_vs_nested_coxnet(
    X: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    n_splits: int = 5,
    top_k: int = TOP_SCREEN_GENES,
    seed: int = SEED,
) -> tuple[float, float]:
    """Compare leaky pre-split screening vs leakage-free nested screening with Ridge/ElasticNet Cox."""
    y_all = Surv.from_arrays(event=events.astype(bool), time=times.astype(float))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    # 1. Leaky pipeline: scale + screen top_k genes on the ENTIRE cohort BEFORE CV split
    X_sc_full = StandardScaler().fit_transform(X)
    z_full = fast_cox_score_abs_z(X_sc_full, times, events)
    top_full = np.argsort(-z_full)[:top_k]
    oof_leaky = np.zeros(X.shape[0], dtype=float)

    # 2. Leakage-free nested pipeline: scale + screen strictly INSIDE each train fold
    oof_nested = np.zeros(X.shape[0], dtype=float)

    for tr_idx, va_idx in skf.split(X, events):
        y_tr = y_all[tr_idx]

        # Leaky fold fit
        m_leaky = CoxnetSurvivalAnalysis(l1_ratio=0.1, alpha_min_ratio=0.05, n_alphas=12, max_iter=5000)
        m_leaky.fit(X_sc_full[tr_idx][:, top_full], y_tr)
        oof_leaky[va_idx] = m_leaky.predict(X_sc_full[va_idx][:, top_full])

        # Nested fold fit
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X[tr_idx])
        X_va_sc = scaler.transform(X[va_idx])
        z_tr = fast_cox_score_abs_z(X_tr_sc, times[tr_idx], events[tr_idx])
        top_tr = np.argsort(-z_tr)[:top_k]
        m_nested = CoxnetSurvivalAnalysis(l1_ratio=0.1, alpha_min_ratio=0.05, n_alphas=12, max_iter=5000)
        m_nested.fit(X_tr_sc[:, top_tr], y_tr)
        oof_nested[va_idx] = m_nested.predict(X_va_sc[:, top_tr])

    c_leaky = harrell_c_index(times, events, oof_leaky)
    c_nested = harrell_c_index(times, events, oof_nested)
    return c_leaky, c_nested


def extract_cox_row(model_name: str, endpoint: str, cov: str, cph: CoxPHFitter, ph_map: dict[str, float]) -> dict:
    s = cph.summary.loc[cov]
    return {
        "model": model_name,
        "endpoint": endpoint,
        "covariate": cov,
        "n_obs": int(cph._n_examples),
        "n_events": int(cph.event_observed.sum()),
        "hr": round(float(s["exp(coef)"]), 4),
        "ci_lower": round(float(s["exp(coef) lower 95%"]), 4),
        "ci_upper": round(float(s["exp(coef) upper 95%"]), 4),
        "p_value": float(s["p"]),
        "schoenfeld_p": float(ph_map.get(cov, float("nan"))),
        "c_index": round(float(cph.concordance_index_), 4),
    }


def main() -> int:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    AUDITS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    peak_rss = rss_gb()
    cohort = pd.read_csv(COHORT_PATH)

    # Load HiSeqV2 (float32) restricted to cohort primary tumors
    mrna_raw = pd.read_csv(MRNA_PATH, sep="\t", compression="gzip", index_col=0, low_memory=False)
    valid_samples = [s for s in cohort["sample"] if s in mrna_raw.columns]
    mrna = mrna_raw[valid_samples].astype(np.float32)
    del mrna_raw
    gc.collect()
    peak_rss = max(peak_rss, rss_gb())

    # Align cohort index with mrna columns for H1
    mrna_cohort = cohort[cohort["sample"].isin(mrna.columns)].copy().set_index("sample")
    mrna_cohort = mrna_cohort.loc[valid_samples].reset_index()

    # =========================================================================
    # H1A: Single-gene cutpoint optimism (Naive min-p vs Stratified 5-Fold OOF)
    # =========================================================================
    cut_rows: list[dict] = []
    for ep, tcol, elig_col in [("OS", "OS.time", "clean_os_eligible"), ("PFI", "PFI.time", "clean_pfi_eligible")]:
        elig = mrna_cohort[mrna_cohort[elig_col]].copy()
        t = elig[tcol].to_numpy(dtype=float)
        e = elig[ep].to_numpy(dtype=int)
        s_ids = elig["sample"].tolist()
        for g in CANONICAL_GENES:
            if g not in mrna.index:
                continue
            v = mrna.loc[g, s_ids].to_numpy(dtype=float)
            naive = naive_min_p_cutpoint(v, t, e, min_group_frac=0.2, n_grid=25)
            oof = oof_cutpoint_evaluation(v, t, e, n_splits=5, seed=SEED, min_group_frac=0.2, n_grid=25)
            cut_rows.append(
                {
                    "endpoint": ep,
                    "gene": g,
                    "n_obs": int(len(v)),
                    "n_events": int(e.sum()),
                    "naive_cutpoint": round(naive["cutpoint"], 4),
                    "naive_min_p": naive["min_logrank_p"],
                    "naive_c_index": round(naive["apparent_c_index"], 4),
                    "oof_p": oof["oof_logrank_p"],
                    "oof_c_index": round(oof["oof_c_index"], 4),
                    "c_index_optimism": round(naive["apparent_c_index"] - oof["oof_c_index"], 4),
                }
            )
    cut_df = pd.DataFrame(cut_rows)
    cut_df.to_csv(OUT_H1_CUT, index=False)

    # 200 survival-label permutations on MKI67 for OS and PFI
    rng = np.random.default_rng(SEED)
    cut_perm_summary: dict[str, dict] = {}
    cut_perm_plot_data: dict[str, dict] = {}
    for ep, tcol, elig_col in [("OS", "OS.time", "clean_os_eligible"), ("PFI", "PFI.time", "clean_pfi_eligible")]:
        elig = mrna_cohort[mrna_cohort[elig_col]].copy()
        t_orig = elig[tcol].to_numpy(dtype=float)
        e_orig = elig[ep].to_numpy(dtype=int)
        v_feat = mrna.loc["MKI67", elig["sample"].tolist()].to_numpy(dtype=float)

        naive_ps, naive_cs, oof_ps, oof_cs = [], [], [], []
        for _ in range(N_CUT_PERM):
            perm = rng.permutation(len(t_orig))
            tp, ep_arr = t_orig[perm], e_orig[perm]
            nv = naive_min_p_cutpoint(v_feat, tp, ep_arr, min_group_frac=0.2, n_grid=25)
            of = oof_cutpoint_evaluation(v_feat, tp, ep_arr, n_splits=5, seed=SEED, min_group_frac=0.2, n_grid=25)
            naive_ps.append(nv["min_logrank_p"])
            naive_cs.append(nv["apparent_c_index"])
            oof_ps.append(of["oof_logrank_p"])
            oof_cs.append(of["oof_c_index"])

        naive_ps_a, naive_cs_a = np.array(naive_ps), np.array(naive_cs)
        oof_ps_a, oof_cs_a = np.array(oof_ps), np.array(oof_cs)
        cut_perm_summary[ep] = {
            "n_permutations": N_CUT_PERM,
            "feature": "MKI67",
            "naive_fpr_p_lt_0_05": round(float(np.mean(naive_ps_a < 0.05)), 4),
            "oof_fpr_p_lt_0_05": round(float(np.mean(oof_ps_a < 0.05)), 4),
            "naive_median_c_index": round(float(np.median(naive_cs_a)), 4),
            "oof_median_c_index": round(float(np.median(oof_cs_a)), 4),
            "median_optimism": round(float(np.median(naive_cs_a - oof_cs_a)), 4),
        }
        cut_perm_plot_data[ep] = {
            "naive_c": naive_cs_a,
            "oof_c": oof_cs_a,
            "naive_fpr": float(np.mean(naive_ps_a < 0.05)),
            "oof_fpr": float(np.mean(oof_ps_a < 0.05)),
        }

    # =========================================================================
    # H1B: High-Dimensional Pre-Split Screening Leakage vs Nested OOF CoxNet
    # =========================================================================
    gene_var = mrna.var(axis=1)
    top_var_idx = gene_var.sort_values(ascending=False).head(TOP_VAR_GENES).index
    X_top_all = mrna.loc[top_var_idx].to_numpy(dtype=np.float32).T
    sample_to_row = {s: i for i, s in enumerate(valid_samples)}

    hd_rows: list[dict] = []
    hd_summary: dict[str, dict] = {}
    for ep, tcol, elig_col in [("OS", "OS.time", "clean_os_eligible"), ("PFI", "PFI.time", "clean_pfi_eligible")]:
        elig = mrna_cohort[mrna_cohort[elig_col]].copy()
        row_idx = [sample_to_row[s] for s in elig["sample"]]
        X_ep = X_top_all[row_idx].astype(np.float64)
        t_ep = elig[tcol].to_numpy(dtype=float)
        e_ep = elig[ep].to_numpy(dtype=int)

        real_leaky, real_nested = eval_leaky_vs_nested_coxnet(X_ep, t_ep, e_ep, seed=SEED)
        hd_rows.append(
            {
                "endpoint": ep,
                "run_type": "real",
                "seed": SEED,
                "leaky_c_index": round(real_leaky, 4),
                "nested_c_index": round(real_nested, 4),
                "leakage_gap": round(real_leaky - real_nested, 4),
            }
        )

        perm_leaky, perm_nested = [], []
        for p_i in range(N_HD_PERM):
            p_seed = SEED + p_i
            p_rng = np.random.default_rng(p_seed)
            perm = p_rng.permutation(len(t_ep))
            cl, cn = eval_leaky_vs_nested_coxnet(X_ep, t_ep[perm], e_ep[perm], seed=SEED)
            perm_leaky.append(cl)
            perm_nested.append(cn)
            hd_rows.append(
                {
                    "endpoint": ep,
                    "run_type": "permuted_null",
                    "seed": p_seed,
                    "leaky_c_index": round(cl, 4),
                    "nested_c_index": round(cn, 4),
                    "leakage_gap": round(cl - cn, 4),
                }
            )

        hd_summary[ep] = {
            "n_obs": int(len(t_ep)),
            "n_events": int(e_ep.sum()),
            "top_var_genes": TOP_VAR_GENES,
            "top_screen_genes": TOP_SCREEN_GENES,
            "n_permutations": N_HD_PERM,
            "real_leaky_c_index": round(real_leaky, 4),
            "real_nested_c_index": round(real_nested, 4),
            "real_leakage_gap": round(real_leaky - real_nested, 4),
            "perm_leaky_median_c": round(float(np.median(perm_leaky)), 4),
            "perm_leaky_iqr_c": [round(float(np.quantile(perm_leaky, 0.25)), 4), round(float(np.quantile(perm_leaky, 0.75)), 4)],
            "perm_nested_median_c": round(float(np.median(perm_nested)), 4),
            "perm_nested_iqr_c": [round(float(np.quantile(perm_nested, 0.25)), 4), round(float(np.quantile(perm_nested, 0.75)), 4)],
            "perm_leaky_values": [round(float(x), 4) for x in perm_leaky],
            "perm_nested_values": [round(float(x), 4) for x in perm_nested],
        }
    pd.DataFrame(hd_rows).to_csv(OUT_H1_HD, index=False)
    peak_rss = max(peak_rss, rss_gb())

    # =========================================================================
    # H2: Proportional Hazards (Schoenfeld) Diagnostics & Stratified/Time-Split Rescue
    # =========================================================================
    ph_rows: list[dict] = []
    h2_summary: dict[str, dict] = {}

    for ep, tcol, elig_col in [("OS", "OS.time", "clean_os_eligible"), ("PFI", "PFI.time", "clean_pfi_eligible")]:
        elig = cohort[cohort[elig_col]].copy()
        mod_df = elig[[tcol, ep, "age", "stage_high", "er_negative", "subtype_clean"]].dropna(subset=[tcol, ep, "age", "stage_high", "er_negative"]).copy()
        mod_df["age_z"] = (mod_df["age"] - mod_df["age"].mean()) / mod_df["age"].std()

        # Model 1: Standard ER + Stage + Age Cox PH
        er_fit_df = mod_df[[tcol, ep, "age_z", "stage_high", "er_negative"]].copy()
        er_res = fit_cox_with_schoenfeld(er_fit_df, duration_col=tcol, event_col=ep)
        for cov in ["age_z", "stage_high", "er_negative"]:
            ph_rows.append(extract_cox_row("cox_er_clinical", ep, cov, er_res["model"], er_res["schoenfeld_p_by_covariate"]))

        # Rescue A: Stratified by er_negative
        strat_cph = CoxPHFitter().fit(er_fit_df, duration_col=tcol, event_col=ep, strata=["er_negative"])
        strat_ph = proportional_hazard_test(strat_cph, er_fit_df, time_transform="rank")
        strat_ph_map = {str(idx): float(row["p"]) for idx, row in strat_ph.summary.iterrows()}
        for cov in ["age_z", "stage_high"]:
            ph_rows.append(extract_cox_row("cox_stratified_er", ep, cov, strat_cph, strat_ph_map))

        # Rescue B: Early (0-5 yr) vs Late (>5 yr landmark) Cox
        early_df = er_fit_df.copy()
        early_df["event_early"] = np.where(early_df[tcol] <= LANDMARK_5Y_DAYS, early_df[ep], 0)
        early_df["time_early"] = np.minimum(early_df[tcol], LANDMARK_5Y_DAYS)
        cph_early = CoxPHFitter().fit(early_df[["time_early", "event_early", "age_z", "stage_high", "er_negative"]], duration_col="time_early", event_col="event_early")
        ph_early = proportional_hazard_test(cph_early, early_df[["time_early", "event_early", "age_z", "stage_high", "er_negative"]], time_transform="rank")
        ph_early_map = {str(idx): float(row["p"]) for idx, row in ph_early.summary.iterrows()}
        for cov in ["age_z", "stage_high", "er_negative"]:
            ph_rows.append(extract_cox_row("cox_early_0_5yr", ep, cov, cph_early, ph_early_map))

        late_df = er_fit_df[er_fit_df[tcol] > LANDMARK_5Y_DAYS].copy()
        late_df["time_late"] = late_df[tcol] - LANDMARK_5Y_DAYS
        cph_late = CoxPHFitter().fit(late_df[["time_late", ep, "age_z", "stage_high", "er_negative"]], duration_col="time_late", event_col=ep)
        ph_late = proportional_hazard_test(cph_late, late_df[["time_late", ep, "age_z", "stage_high", "er_negative"]], time_transform="rank")
        ph_late_map = {str(idx): float(row["p"]) for idx, row in ph_late.summary.iterrows()}
        for cov in ["age_z", "stage_high", "er_negative"]:
            ph_rows.append(extract_cox_row("cox_late_gt_5yr", ep, cov, cph_late, ph_late_map))

        # Model 2: PAM50 Subtype (LumA reference) + Stage + Age
        sub_df = mod_df[mod_df["subtype_clean"].isin(["LumA", "LumB", "Her2", "Basal"])].copy()
        for st in ["LumB", "Her2", "Basal"]:
            sub_df[f"sub_{st}"] = (sub_df["subtype_clean"] == st).astype(float)
        sub_fit_df = sub_df[[tcol, ep, "age_z", "stage_high", "sub_LumB", "sub_Her2", "sub_Basal"]].copy()
        sub_res = fit_cox_with_schoenfeld(sub_fit_df, duration_col=tcol, event_col=ep)
        for cov in ["age_z", "stage_high", "sub_LumB", "sub_Her2", "sub_Basal"]:
            ph_rows.append(extract_cox_row("cox_pam50_clinical", ep, cov, sub_res["model"], sub_res["schoenfeld_p_by_covariate"]))

        h2_summary[ep] = {
            "n_er_model": int(len(er_fit_df)),
            "events_er_model": int(er_fit_df[ep].sum()),
            "er_c_index": round(er_res["concordance_index"], 4),
            "er_schoenfeld_p": {k: float(v) for k, v in er_res["schoenfeld_p_by_covariate"].items()},
            "er_stratified_schoenfeld_p": strat_ph_map,
            "er_hr_full": round(float(er_res["model"].summary.loc["er_negative", "exp(coef)"]), 4),
            "er_hr_early_0_5yr": round(float(cph_early.summary.loc["er_negative", "exp(coef)"]), 4),
            "er_p_early_0_5yr": float(cph_early.summary.loc["er_negative", "p"]),
            "er_hr_late_gt_5yr": round(float(cph_late.summary.loc["er_negative", "exp(coef)"]), 4),
            "er_p_late_gt_5yr": float(cph_late.summary.loc["er_negative", "p"]),
            "age_hr_early_0_5yr": round(float(cph_early.summary.loc["age_z", "exp(coef)"]), 4),
            "age_p_early_0_5yr": float(cph_early.summary.loc["age_z", "p"]),
            "age_hr_late_gt_5yr": round(float(cph_late.summary.loc["age_z", "exp(coef)"]), 4),
            "age_p_late_gt_5yr": float(cph_late.summary.loc["age_z", "p"]),
            "late_n_obs": int(len(late_df)),
            "late_n_events": int(late_df[ep].sum()),
            "pam50_basal_hr": round(float(sub_res["model"].summary.loc["sub_Basal", "exp(coef)"]), 4),
            "pam50_schoenfeld_p": {k: float(v) for k, v in sub_res["schoenfeld_p_by_covariate"].items()},
            "pam50_c_index": round(sub_res["concordance_index"], 4),
        }

    ph_df = pd.DataFrame(ph_rows)
    ph_df.to_csv(OUT_H2_PH, index=False)

    # =========================================================================
    # Generate Figure 2 (2x2 clean Okabe-Ito publication layout)
    # =========================================================================
    plt.rcParams.update(
        {
            "font.size": 9.3,
            "axes.titlesize": 10.3,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.2), dpi=300)
    fig.suptitle(
        "TCGA-BRCA Stage 02 Survival Audit: Leakage Optimism, Permutation Nulls & PH Diagnostics",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Single-gene cutpoint permutation null (MKI67, 200 permutations)
    ax = axes[0, 0]
    cats = ["OS\nNaive min-p", "OS\n5-fold OOF", "PFI\nNaive min-p", "PFI\n5-fold OOF"]
    fprs = [
        cut_perm_summary["OS"]["naive_fpr_p_lt_0_05"] * 100,
        cut_perm_summary["OS"]["oof_fpr_p_lt_0_05"] * 100,
        cut_perm_summary["PFI"]["naive_fpr_p_lt_0_05"] * 100,
        cut_perm_summary["PFI"]["oof_fpr_p_lt_0_05"] * 100,
    ]
    cols_a = ["#D55E00", "#0072B2", "#D55E00", "#0072B2"]
    bars_a = ax.bar(np.arange(4), fprs, color=cols_a, width=0.58, edgecolor="#333333", linewidth=0.6)
    ax.axhline(5.0, color="#333333", linestyle="--", linewidth=1.0, label="Nominal 5% FPR")
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("False Positive Rate (p < 0.05, %)")
    ax.set_ylim(0, max(55.0, max(fprs) * 1.25))
    ax.set_title(f"A. Cutpoint Permutation Null (MKI67, {N_CUT_PERM} perms)")
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    for b, val in zip(bars_a, fprs):
        ax.text(b.get_x() + b.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    # Panel B: High-Dim Pre-Split Screening Leakage vs Nested OOF CoxNet
    ax = axes[0, 1]
    positions = [0, 0.85, 2.0, 2.85]
    data_b = [
        hd_summary["OS"]["perm_leaky_values"],
        hd_summary["OS"]["perm_nested_values"],
        hd_summary["PFI"]["perm_leaky_values"],
        hd_summary["PFI"]["perm_nested_values"],
    ]
    bp = ax.boxplot(data_b, positions=positions, widths=0.5, patch_artist=True, showfliers=False)
    box_cols = ["#D55E00", "#0072B2", "#D55E00", "#0072B2"]
    for patch, col in zip(bp["boxes"], box_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)
    # Overlay real cohort points
    reals = [
        hd_summary["OS"]["real_leaky_c_index"],
        hd_summary["OS"]["real_nested_c_index"],
        hd_summary["PFI"]["real_leaky_c_index"],
        hd_summary["PFI"]["real_nested_c_index"],
    ]
    ax.scatter(positions, reals, s=60, color="#111111", marker="D", zorder=5, label="Real cohort")
    ax.axhline(0.50, color="#555555", linestyle="--", linewidth=1.0, label="Random null (C=0.50)")
    ax.set_xticks(positions)
    ax.set_xticklabels(["OS\nLeaky", "OS\nNested", "PFI\nLeaky", "PFI\nNested"], fontsize=8.5)
    ax.set_ylabel("Harrell's C-index (OOF)")
    ax.set_ylim(0.35, 0.90)
    ax.set_title(f"B. High-Dim Screening Leakage ({N_HD_PERM} null perms)")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")

    # Panel C: Kaplan-Meier PFI by ER Status with 5-year landmark line
    ax = axes[1, 0]
    pfi_plot = cohort[cohort["clean_pfi_eligible"] & cohort["er_negative"].notna()].copy()
    kmf = KaplanMeierFitter()
    for val, lbl, col in [(0.0, "ER Positive", "#0072B2"), (1.0, "ER Negative", "#D55E00")]:
        sub = pfi_plot[pfi_plot["er_negative"] == val]
        kmf.fit(sub["PFI.time"] / 365.25, event_observed=sub["PFI"], label=f"{lbl} (n={len(sub)}, ev={int(sub['PFI'].sum())})")
        kmf.plot_survival_function(ax=ax, ci_show=True, color=col, linewidth=2.0)
    ax.axvline(5.0, color="#333333", linestyle="--", linewidth=1.1, label="5-yr landmark")
    ax.set_xlim(0, 12)
    ax.set_ylim(0.35, 1.02)
    ax.set_xlabel("Time (Years)")
    ax.set_ylabel("Progression-Free Interval Probability")
    er_pfi_ph = h2_summary["PFI"]["er_schoenfeld_p"].get("er_negative", float("nan"))
    ax.set_title(f"C. PFI by ER Status (Schoenfeld p = {er_pfi_ph:.2e})")
    ax.legend(frameon=False, fontsize=7.8, loc="lower left")

    # Panel D: Time-Split Hazard Ratios (ER-negative vs ER-positive, Early 0-5y vs Late >5y)
    ax = axes[1, 1]
    labels_d = ["OS: Full", "OS: 0–5 yr", "OS: >5 yr", "PFI: Full", "PFI: 0–5 yr", "PFI: >5 yr"]
    y_d = np.arange(len(labels_d))
    df_er_only = ph_df[ph_df["covariate"] == "er_negative"]
    key_pairs = [
        ("cox_er_clinical", "OS"),
        ("cox_early_0_5yr", "OS"),
        ("cox_late_gt_5yr", "OS"),
        ("cox_er_clinical", "PFI"),
        ("cox_early_0_5yr", "PFI"),
        ("cox_late_gt_5yr", "PFI"),
    ]
    hrs, los, his = [], [], []
    for m_name, ep_name in key_pairs:
        row = df_er_only[(df_er_only["model"] == m_name) & (df_er_only["endpoint"] == ep_name)].iloc[0]
        hrs.append(row["hr"])
        los.append(row["hr"] - row["ci_lower"])
        his.append(row["ci_upper"] - row["hr"])
    ax.errorbar(hrs, y_d, xerr=[los, his], fmt="o", color="#0072B2", ecolor="#333333", elinewidth=1.4, capsize=3.5, markersize=6.5)
    ax.axvline(1.0, color="#D55E00", linestyle="--", linewidth=1.1, label="HR = 1.0 (Null)")
    ax.set_yticks(y_d)
    ax.set_yticklabels(labels_d, fontsize=8.6)
    ax.set_ylim(len(labels_d) - 0.35, -0.75)
    ax.set_xscale("log")
    ax.set_xlabel("Hazard Ratio (ER- vs ER+, adjusted for Age & Stage)")
    ax.set_title("D. Time-Varying ER Effect (Early vs >5-yr Landmark)")
    ax.legend(frameon=False, fontsize=8.0, loc="lower right")
    for y_pos, hr_v in zip(y_d, hrs):
        ax.text(hr_v, y_pos - 0.22, f"HR={hr_v:.2f}", ha="center", va="bottom", fontsize=7.8, color="#222222")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_FIG_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_FIG_SVG, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Write Stage 02 Audit JSON
    # =========================================================================
    payload = {
        "schema_version": "3.0",
        "stage": "02_survival_ph_and_leakage_audit",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "h1a_cutpoint_permutation_null": cut_perm_summary,
        "h1b_highdim_screening_leakage": hd_summary,
        "h2_schoenfeld_and_rescue": h2_summary,
        "peak_rss_gb": round(float(peak_rss), 4),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== STAGE 02 SURVIVAL PH & LEAKAGE AUDIT COMPLETE ===")
    print("H1A Cutpoint Perm Null:", json.dumps(cut_perm_summary, indent=2))
    for ep in ["OS", "PFI"]:
        s = hd_summary[ep]
        print(f"H1B {ep}: real leaky={s['real_leaky_c_index']} vs nested={s['real_nested_c_index']} | perm leaky med={s['perm_leaky_median_c']} vs nested med={s['perm_nested_median_c']}")
        h = h2_summary[ep]
        print(f"H2 {ep}: ER Schoenfeld p={h['er_schoenfeld_p'].get('er_negative'):.3e} | Full HR={h['er_hr_full']} | 0-5y HR={h['er_hr_early_0_5yr']} | >5y HR={h['er_hr_late_gt_5yr']} (n={h['late_n_obs']}, ev={h['late_n_events']})")
    print(f"Peak RSS: {peak_rss:.4f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
