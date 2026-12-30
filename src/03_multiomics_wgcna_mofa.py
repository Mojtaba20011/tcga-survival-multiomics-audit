"""Stage 03: MOFA+ multi-omics integration, signed WGCNA-style modules, and upgraded 5x5 OOF survival benchmark (H3).

Upgrades:
  - Honest 4-level AJCC clinical baseline: Clinical (Age+4-Stage)
  - 100% leak-free Inductive PCA (in-fold top-variance filtering on full mRNA/CNA matrices + in-fold scaling + PCA)
  - 3-fold inner Stratified CV alpha selection for CoxnetSurvivalAnalysis
  - Discrimination & calibration: Harrell's C-index, Uno's IPCW C-index, and 5-year Brier Score
  - Nadeau & Bengio (2003) corrected resampled paired t-test across 25 overlapping 5x5 CV splits
"""

from __future__ import annotations

import argparse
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
from lifelines import CoxPHFitter
from mofapy2.run.entry_point import entry_point
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import brier_score, concordance_index_ipcw
from sksurv.util import Surv

from stats_utils import (
    benjamini_hochberg,
    compute_signed_tom,
    harrell_c_index,
    nadeau_bengio_paired_ttest,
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
RPPA_PATH = RAW_DIR / "RPPA_RBN.gz"
CNA_PATH = RAW_DIR / "Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz"

OUT_FEATS = PROC_DIR / "stage03_mofa_and_wgcna_features.csv"
OUT_MOD_GENES = PROC_DIR / "stage03_wgcna_gene_modules.csv"
OUT_MOFA_TBL = TABLES_DIR / "stage03_mofa_variance_and_confounders.csv"
OUT_WGCNA_TBL = TABLES_DIR / "stage03_wgcna_modules.csv"
OUT_BENCH_TBL = TABLES_DIR / "stage03_survival_benchmark_oof.csv"
OUT_JSON = AUDITS_DIR / "stage03_multiomics_audit.json"
OUT_FIG_PNG = FIG_DIR / "fig3_mofa_wgcna_multiomics_audit.png"
OUT_FIG_SVG = FIG_DIR / "fig3_mofa_wgcna_multiomics_audit.svg"

TOP_MRNA_GENES = 2000
TOP_CNA_GENES = 1500
MOFA_FACTORS = 10
HORIZON_5Y_DAYS = 1826.25
SEED = 42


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
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    if ss_tot == 0:
        return 0.0
    ss_within = 0.0
    for _, grp in pd.DataFrame({"y": yv, "g": xv.astype(str).to_numpy()}).groupby("g"):
        gy = grp["y"].to_numpy()
        ss_within += float(np.sum((gy - np.mean(gy)) ** 2))
    return float(max(0.0, 1.0 - ss_within / ss_tot))


def scale_free_r2(adj: np.ndarray, n_bins: int = 10) -> float:
    k = adj.sum(axis=1)
    k = k[k > 0]
    if k.size < 20:
        return 0.0
    hist, edges = np.histogram(k, bins=n_bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    mask = (hist > 0) & (centers > 0)
    if mask.sum() < 3:
        return 0.0
    lx = np.log10(centers[mask])
    ly = np.log10(hist[mask] / float(k.size))
    slope, _, r_val, _, _ = stats.linregress(lx, ly)
    return float(r_val * r_val) if slope < 0 else float(-(r_val * r_val))


def build_signed_wgcna_modules(
    X_mrna_samples_x_genes: np.ndarray,
    gene_names: list[str],
    min_size: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    Xz = StandardScaler().fit_transform(X_mrna_samples_x_genes).astype(np.float32)
    n_samples = Xz.shape[0]
    R = np.clip((Xz.T @ Xz) / float(n_samples), -1.0, 1.0)
    S = 0.5 * (1.0 + R)
    np.fill_diagonal(S, 0.0)

    beta_grid = [4, 6, 8, 10, 12]
    beta_scores: dict[int, float] = {}
    for b in beta_grid:
        A_try = np.power(S, b, dtype=np.float32)
        np.fill_diagonal(A_try, 0.0)
        beta_scores[b] = round(scale_free_r2(A_try), 4)
        del A_try
    del R, S
    gc.collect()

    chosen_beta = max(beta_grid, key=lambda b: beta_scores[b])
    tom = compute_signed_tom(X_mrna_samples_x_genes, beta=chosen_beta)
    dist = np.clip(1.0 - tom, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    del tom
    gc.collect()

    Z_link = linkage(squareform(dist, checks=False), method="average")
    best_labels = None
    best_n_mod = -1
    best_cov = 0
    best_t = None
    for t in np.linspace(0.65, 0.995, 40):
        raw_labels = fcluster(Z_link, t=float(t), criterion="distance")
        vc = pd.Series(raw_labels).value_counts()
        valid_ids = vc[vc >= min_size].index.tolist()
        n_mod = len(valid_ids)
        cov = int(vc.loc[valid_ids].sum()) if valid_ids else 0
        if 4 <= n_mod <= 10:
            if cov > best_cov or (cov == best_cov and n_mod > best_n_mod):
                best_labels = raw_labels
                best_n_mod = n_mod
                best_cov = cov
                best_t = float(t)

    if best_labels is None:
        raw_labels = fcluster(Z_link, t=7, criterion="maxclust")
        vc = pd.Series(raw_labels).value_counts()
        valid_ids = vc[vc >= min_size].index.tolist()
        best_labels = raw_labels
        best_n_mod = len(valid_ids)
        best_cov = int(vc.loc[valid_ids].sum()) if valid_ids else 0
        best_t = -1.0

    vc = pd.Series(best_labels).value_counts()
    keep_ids = vc[vc >= min_size].sort_values(ascending=False).index.tolist()
    id_map = {old_id: f"ME{idx + 1}" for idx, old_id in enumerate(keep_ids)}
    mod_names = [id_map.get(int(lbl), "ME0") for lbl in best_labels]

    gene_mod_df = pd.DataFrame({"gene": gene_names, "module": mod_names})
    me_dict: dict[str, np.ndarray] = {}
    mod_meta_rows: list[dict] = []

    for mod_name in [f"ME{i + 1}" for i in range(len(keep_ids))]:
        g_idx = np.where(np.array(mod_names) == mod_name)[0]
        sub_X = Xz[:, g_idx].astype(np.float64)
        pc1 = PCA(n_components=1, random_state=SEED).fit_transform(sub_X)[:, 0]
        mean_prof = sub_X.mean(axis=1)
        if np.corrcoef(pc1, mean_prof)[0, 1] < 0:
            pc1 = -pc1
        pc1 = (pc1 - pc1.mean()) / (pc1.std() if pc1.std() > 0 else 1.0)
        me_dict[mod_name] = pc1

        corrs = np.array([np.corrcoef(sub_X[:, j], pc1)[0, 1] for j in range(sub_X.shape[1])])
        top_j = np.argsort(-corrs)[:5]
        hubs = [gene_names[g_idx[j]] for j in top_j]
        mod_meta_rows.append(
            {
                "module": mod_name,
                "n_genes": int(g_idx.size),
                "top5_hub_genes": ", ".join(hubs),
            }
        )

    me_df = pd.DataFrame(me_dict)
    wgcna_info = {
        "beta_grid_scale_free_r2": beta_scores,
        "chosen_beta": int(chosen_beta),
        "chosen_beta_r2": float(beta_scores[chosen_beta]),
        "cut_distance": round(best_t, 4),
        "n_modules": int(len(keep_ids)),
        "assigned_genes": int(best_cov),
        "unassigned_me0_genes": int(len(gene_names) - best_cov),
        "module_sizes": {r["module"]: r["n_genes"] for r in mod_meta_rows},
    }
    return me_df, pd.DataFrame(mod_meta_rows), wgcna_info, gene_mod_df


def fit_adj_cox_feature(df: pd.DataFrame, feat_col: str, duration_col: str, event_col: str) -> dict:
    cols = [duration_col, event_col, "age_z", "stage_high", feat_col]
    sub = df[cols].dropna().copy()
    sd = sub[feat_col].std()
    if sd == 0 or not np.isfinite(sd):
        return {"hr": np.nan, "ci_lower": np.nan, "ci_upper": np.nan, "p_value": np.nan}
    sub[feat_col] = (sub[feat_col] - sub[feat_col].mean()) / sd
    cph = CoxPHFitter(penalizer=0.01).fit(sub, duration_col=duration_col, event_col=event_col)
    row = cph.summary.loc[feat_col]
    return {
        "hr": float(row["exp(coef)"]),
        "ci_lower": float(row["exp(coef) lower 95%"]),
        "ci_upper": float(row["exp(coef) upper 95%"]),
        "p_value": float(row["p"]),
    }


def fit_coxnet_inner_cv(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    e_tr: np.ndarray,
    seed: int,
) -> tuple[CoxnetSurvivalAnalysis, float]:
    """Fit CoxnetSurvivalAnalysis selecting alpha via 3-fold inner Stratified CV (Harrell's C)."""
    path_mdl = CoxnetSurvivalAnalysis(
        l1_ratio=0.1,
        alpha_min_ratio=0.05,
        n_alphas=10,
        max_iter=5000,
    ).fit(F_tr, y_tr)
    alphas = path_mdl.alphas_

    if alphas.size == 1 or e_tr.sum() < 6:
        best_alpha = float(alphas[len(alphas) // 2])
    else:
        inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        alpha_scores = np.zeros(alphas.size, dtype=float)
        alpha_counts = np.zeros(alphas.size, dtype=int)
        for itr, iva in inner_skf.split(F_tr, e_tr):
            if e_tr[iva].sum() < 1:
                continue
            try:
                m_in = CoxnetSurvivalAnalysis(
                    l1_ratio=0.1,
                    alphas=alphas,
                    max_iter=5000,
                ).fit(F_tr[itr], y_tr[itr])
                for a_idx, a_val in enumerate(alphas):
                    pred_in = m_in.predict(F_tr[iva], alpha=float(a_val))
                    c_in = harrell_c_index(y_tr[iva]["time"], y_tr[iva]["event"], pred_in)
                    if np.isfinite(c_in):
                        alpha_scores[a_idx] += c_in
                        alpha_counts[a_idx] += 1
            except Exception:
                continue
        mean_scores = np.where(alpha_counts > 0, alpha_scores / np.maximum(alpha_counts, 1), -np.inf)
        best_idx = int(np.argmax(mean_scores)) if np.any(np.isfinite(mean_scores)) else len(alphas) // 2
        best_alpha = float(alphas[best_idx])

    final_mdl = CoxnetSurvivalAnalysis(
        l1_ratio=0.1,
        alphas=np.array([best_alpha]),
        fit_baseline_model=True,
        max_iter=5000,
    ).fit(F_tr, y_tr)
    return final_mdl, best_alpha


def safe_ipcw_and_brier(
    mdl: CoxnetSurvivalAnalysis,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    F_va: np.ndarray,
    pred_va: np.ndarray,
    tau: float,
) -> tuple[float, float]:
    """Compute Uno's IPCW C-index and 5-year Brier Score safely within observed follow-up."""
    max_tr = float(np.max(y_tr["time"]))
    max_va = float(np.max(y_va["time"]))
    tau_safe = min(tau, max_tr - 1.0, max_va - 1.0)
    if tau_safe <= 30.0:
        return float("nan"), float("nan")

    try:
        ipcw_c = float(concordance_index_ipcw(y_tr, y_va, pred_va, tau=tau_safe)[0])
    except Exception:
        ipcw_c = float("nan")

    try:
        surv_fns = mdl.predict_survival_function(F_va)
        s_probs = np.array([float(fn(tau_safe)) for fn in surv_fns], dtype=float)
        _, bs = brier_score(y_tr, y_va, s_probs, times=np.array([tau_safe]))
        brier_val = float(bs[0])
    except Exception:
        brier_val = float("nan")

    return ipcw_c, brier_val


def plot_fig3(
    mofa_df: pd.DataFrame,
    wgcna_df: pd.DataFrame,
    wgcna_info: dict,
    bench_summary: dict,
    n_aligned: int,
    n_bench: int,
    n_rppa_feats: int,
) -> None:
    factor_names = mofa_df["factor"].tolist()
    model_names = [r["model"] for r in bench_summary["OS"]]

    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), dpi=300)
    fig.suptitle(
        f"TCGA-BRCA Stage 03 Multi-Omics Integration: MOFA+, Signed WGCNA & 5x5 OOF Benchmark (n = {n_aligned})",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    ax = axes[0, 0]
    ve_mat = mofa_df[["r2_mRNA_pct", "r2_RPPA_pct", "r2_CNA_pct"]].to_numpy(dtype=float)
    im = ax.imshow(ve_mat, aspect="auto", cmap="Blues", vmin=0, vmax=max(10.0, float(ve_mat.max())))
    ax.set_yticks(np.arange(len(factor_names)))
    ax.set_yticklabels(factor_names, fontsize=8.3)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["mRNA\n(2,000)", f"RPPA\n({n_rppa_feats})", "CNA\n(1,500)"], fontsize=8.6)
    ax.set_title("A. MOFA+ Variance Explained (R² %)")
    for i in range(ve_mat.shape[0]):
        for j in range(ve_mat.shape[1]):
            val = ve_mat[i, j]
            txt_col = "white" if val > ve_mat.max() * 0.55 else "#111111"
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=8.0, color=txt_col, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="R² (%)")

    ax = axes[0, 1]
    drv_cols = ["R2_subtype_clean", "R2_er_status_clean", "R2_immune_score", "R2_stromal_score", "R2_stage_simple", "R2_age", "R2_tss_grouped"]
    drv_labels = ["Subtype", "ER IHC", "Immune", "Stromal", "Stage", "Age", "TSS"]
    drv_mat = mofa_df[drv_cols].to_numpy(dtype=float)
    im2 = ax.imshow(drv_mat, aspect="auto", cmap="Oranges", vmin=0, vmax=max(0.5, float(drv_mat.max())))
    ax.set_yticks(np.arange(len(factor_names)))
    ax.set_yticklabels(factor_names, fontsize=8.3)
    ax.set_xticks(np.arange(len(drv_labels)))
    ax.set_xticklabels(drv_labels, rotation=28, ha="right", fontsize=8.2)
    ax.set_title("B. Factor Drivers: Biology vs TSS (R²)")
    for i in range(drv_mat.shape[0]):
        for j in range(drv_mat.shape[1]):
            val = drv_mat[i, j]
            txt_col = "white" if val > drv_mat.max() * 0.55 else "#111111"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.0, color=txt_col)
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04, label="R²")

    ax = axes[1, 0]
    top_mofa_idx = mofa_df.sort_values("PFI_adj_p").head(3)["factor"].tolist()
    forest_items = []
    for _, r in wgcna_df.iterrows():
        forest_items.append((f"{r['module']} (n={int(r['n_genes'])})", r["OS_adj_hr"], r["OS_adj_ci_lo"], r["OS_adj_ci_hi"], r["PFI_adj_hr"], r["PFI_adj_ci_lo"], r["PFI_adj_ci_hi"]))
    for fn in top_mofa_idx:
        r = mofa_df[mofa_df["factor"] == fn].iloc[0]
        forest_items.append((f"{fn} (top MOFA)", r["OS_adj_hr"], r["OS_adj_ci_lo"], r["OS_adj_ci_hi"], r["PFI_adj_hr"], r["PFI_adj_ci_lo"], r["PFI_adj_ci_hi"]))

    y_f = np.arange(len(forest_items))
    os_hr = [x[1] for x in forest_items]
    os_lo = [max(0.0, x[1] - x[2]) for x in forest_items]
    os_hi = [max(0.0, x[3] - x[1]) for x in forest_items]
    pfi_hr = [x[4] for x in forest_items]
    pfi_lo = [max(0.0, x[4] - x[5]) for x in forest_items]
    pfi_hi = [max(0.0, x[6] - x[4]) for x in forest_items]

    ax.errorbar(os_hr, y_f - 0.14, xerr=[os_lo, os_hi], fmt="o", color="#0072B2", capsize=2.8, markersize=5.2, label="OS (adj. Age+Stage)")
    ax.errorbar(pfi_hr, y_f + 0.14, xerr=[pfi_lo, pfi_hi], fmt="s", color="#D55E00", capsize=2.8, markersize=5.0, label="PFI (adj. Age+Stage)")
    ax.axvline(1.0, color="#333333", linestyle="--", linewidth=1.0)
    ax.set_yticks(y_f)
    ax.set_yticklabels([x[0] for x in forest_items], fontsize=8.0)
    ax.set_ylim(len(forest_items) - 0.3, -0.7)
    ax.set_xlabel("Adjusted Hazard Ratio per 1 SD (95% CI)")
    ax.set_title(f"C. WGCNA (β={wgcna_info['chosen_beta']}) & Top MOFA Factors")
    ax.legend(frameon=False, fontsize=7.8, loc="lower right")

    ax = axes[1, 1]
    y_b = np.arange(len(model_names))
    os_map = {r["model"]: r for r in bench_summary["OS"]}
    pfi_map = {r["model"]: r for r in bench_summary["PFI"]}
    os_m = [os_map[m]["mean_c_index"] for m in model_names]
    os_sd = [os_map[m]["sd_c_index"] for m in model_names]
    pfi_m = [pfi_map[m]["mean_c_index"] for m in model_names]
    pfi_sd = [pfi_map[m]["sd_c_index"] for m in model_names]

    h_bar = 0.35
    ax.barh(y_b - h_bar / 2, os_m, height=h_bar, xerr=os_sd, color="#0072B2", alpha=0.88, capsize=2.5, label="OS (25 OOF splits)")
    ax.barh(y_b + h_bar / 2, pfi_m, height=h_bar, xerr=pfi_sd, color="#D55E00", alpha=0.88, capsize=2.5, label="PFI (25 OOF splits)")
    ax.axvline(os_map["Clinical (Age+4-Stage)"]["mean_c_index"], color="#0072B2", linestyle=":", linewidth=1.0)
    ax.axvline(pfi_map["Clinical (Age+4-Stage)"]["mean_c_index"], color="#D55E00", linestyle=":", linewidth=1.0)
    ax.set_yticks(y_b)
    ax.set_yticklabels(model_names, fontsize=8.0)
    ax.set_ylim(len(model_names) - 0.35, -1.08)
    ax.set_xlim(0.45, 0.92)
    ax.set_xlabel("Repeated 5x5 OOF Harrell's C-index (mean ± SD, inner-CV α)")
    ax.set_title(f"D. Upgraded 5x5 OOF Benchmark (n = {n_bench})")
    ax.legend(frameon=False, fontsize=7.8, loc="upper center", ncol=2)
    for idx_m in range(len(model_names)):
        ax.text(os_m[idx_m] + os_sd[idx_m] + 0.006, y_b[idx_m] - h_bar / 2, f"{os_m[idx_m]:.3f}", va="center", fontsize=6.9, color="#004C78")
        ax.text(pfi_m[idx_m] + pfi_sd[idx_m] + 0.006, y_b[idx_m] + h_bar / 2, f"{pfi_m[idx_m]:.3f}", va="center", fontsize=6.9, color="#8C3D00")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_FIG_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_FIG_SVG, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 03: MOFA+ multi-omics integration & upgraded 5x5 OOF benchmark.")
    parser.add_argument("--replot", action="store_true", help="Regenerate Figure 3 from existing CSV/JSON outputs without refitting.")
    args = parser.parse_args()

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    AUDITS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    if args.replot:
        s03 = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        mofa_df = pd.read_csv(OUT_MOFA_TBL)
        wgcna_df = pd.read_csv(OUT_WGCNA_TBL)
        plot_fig3(
            mofa_df=mofa_df,
            wgcna_df=wgcna_df,
            wgcna_info=s03["wgcna_summary"],
            bench_summary=s03["oof_benchmark_5x5"],
            n_aligned=int(s03["aligned_3omics_n"]),
            n_bench=int(s03["benchmark_complete_case_n"]),
            n_rppa_feats=131,
        )
        print(f"Replotted Figure 3: {OUT_FIG_PNG}")
        return 0

    peak_rss = rss_gb()
    cohort = pd.read_csv(COHORT_PATH)

    aligned = cohort[cohort["has_all_3omics"] & cohort["clean_os_eligible"] & cohort["clean_pfi_eligible"]].copy().reset_index(drop=True)
    sample_order = aligned["sample"].tolist()
    print(f"Aligned 3-omics clean primary cohort (OS & PFI eligible): n = {len(sample_order)} (OS ev={int(aligned['OS'].sum())}, PFI ev={int(aligned['PFI'].sum())})")

    # Load FULL primary-tumor matrices (float32) so Inductive PCA selects top-variance genes STRICTLY inside each fold
    mrna_raw = pd.read_csv(MRNA_PATH, sep="\t", compression="gzip", index_col=0, low_memory=False)
    mrna_sub = mrna_raw[sample_order].astype(np.float32)
    del mrna_raw
    mrna_all_vals = mrna_sub.to_numpy(dtype=np.float32).T  # n x 20530
    mrna_var = mrna_sub.var(axis=1)
    top_mrna_genes = mrna_var.sort_values(ascending=False).head(TOP_MRNA_GENES).index.tolist()
    X_mrna = mrna_sub.loc[top_mrna_genes].to_numpy(dtype=np.float32).T  # n x 2000 (for MOFA+/WGCNA)
    del mrna_sub

    rppa_raw = pd.read_csv(RPPA_PATH, sep="\t", compression="gzip", index_col=0, low_memory=False)
    rppa_sub = rppa_raw[sample_order].astype(np.float32)
    del rppa_raw
    rppa_var = rppa_sub.var(axis=1)
    rppa_feats = rppa_var[rppa_var > 0].index.tolist()
    X_rppa = rppa_sub.loc[rppa_feats].to_numpy(dtype=np.float32).T  # n x 131
    del rppa_sub

    cna_raw = pd.read_csv(CNA_PATH, sep="\t", compression="gzip", index_col=0, low_memory=False)
    cna_sub = cna_raw[sample_order].astype(np.float32)
    del cna_raw
    cna_all_vals = cna_sub.to_numpy(dtype=np.float32).T  # n x 24776
    cna_var = cna_sub.var(axis=1)
    top_cna_genes = cna_var.sort_values(ascending=False).head(TOP_CNA_GENES).index.tolist()
    X_cna = cna_sub.loc[top_cna_genes].to_numpy(dtype=np.float32).T  # n x 1500 (for MOFA+)
    del cna_sub
    gc.collect()
    peak_rss = max(peak_rss, rss_gb())

    print(f"Views: mRNA={X_mrna.shape} (full={mrna_all_vals.shape}), RPPA={X_rppa.shape}, CNA={X_cna.shape} (full={cna_all_vals.shape}) | RSS={peak_rss:.3f} GiB")

    # =========================================================================
    # 1. MOFA+ Integration (mofapy2)
    # =========================================================================
    ent = entry_point()
    ent.set_data_options(scale_views=True)
    ent.set_data_matrix(
        [[X_mrna.astype(np.float64)], [X_rppa.astype(np.float64)], [X_cna.astype(np.float64)]],
        likelihoods=["gaussian", "gaussian", "gaussian"],
        views_names=["mRNA", "RPPA", "CNA"],
        groups_names=["BRCA"],
        samples_names=[sample_order],
        features_names=[
            [f"mRNA::{g}" for g in top_mrna_genes],
            [f"RPPA::{g}" for g in rppa_feats],
            [f"CNA::{g}" for g in top_cna_genes],
        ],
    )
    ent.set_model_options(factors=MOFA_FACTORS, spikeslab_weights=True, ard_weights=True)
    ent.set_train_options(
        iter=400,
        convergence_mode="fast",
        dropR2=0.01,
        startELBO=1,
        freqELBO=5,
        seed=SEED,
        verbose=False,
    )
    ent.build()
    ent.run()
    peak_rss = max(peak_rss, rss_gb())

    Z = ent.model.getExpectations()["Z"]["E"]
    W_list = ent.model.getExpectations()["W"]
    n_k = Z.shape[1]
    factor_names = [f"MOFA_F{i + 1}" for i in range(n_k)]

    view_specs = [
        ("mRNA", StandardScaler().fit_transform(X_mrna), top_mrna_genes, W_list[0]["E"]),
        ("RPPA", StandardScaler().fit_transform(X_rppa), rppa_feats, W_list[1]["E"]),
        ("CNA", StandardScaler().fit_transform(X_cna), top_cna_genes, W_list[2]["E"]),
    ]

    mofa_rows: list[dict] = []
    for k_i, fname in enumerate(factor_names):
        zk = Z[:, k_i]
        row: dict = {"factor": fname}
        tot_r2 = 0.0
        for v_name, Y_v, f_names, W_v in view_specs:
            recon = np.outer(zk, W_v[:, k_i])
            ss_res = float(np.sum((Y_v - recon) ** 2))
            ss_tot = float(np.sum(Y_v ** 2))
            r2_pct = max(0.0, (1.0 - ss_res / ss_tot) * 100.0)
            row[f"r2_{v_name}_pct"] = round(r2_pct, 2)
            tot_r2 += r2_pct
            top_idx = np.argsort(-np.abs(W_v[:, k_i]))[:4]
            row[f"top_{v_name}_features"] = ", ".join([f_names[j] for j in top_idx])
        row["r2_sum_pct"] = round(tot_r2, 2)
        for drv in ["subtype_clean", "er_status_clean", "immune_score", "stromal_score", "stage_simple", "age", "tss_grouped"]:
            row[f"R2_{drv}"] = round(r2_explained(zk, aligned[drv]), 4)
        mofa_rows.append(row)

    mofa_df = pd.DataFrame(mofa_rows)
    Z_df = pd.DataFrame(Z, columns=factor_names)
    Z_df["sample"] = sample_order

    # =========================================================================
    # 2. Signed WGCNA-Style Co-Expression Modules (mRNA Top 2,000)
    # =========================================================================
    me_df, mod_meta_df, wgcna_info, gene_mod_df = build_signed_wgcna_modules(X_mrna, top_mrna_genes, min_size=30)
    me_cols = list(me_df.columns)
    me_df["sample"] = sample_order
    gene_mod_df.to_csv(OUT_MOD_GENES, index=False)

    feat_df = aligned.merge(Z_df, on="sample", how="left").merge(me_df, on="sample", how="left")
    feat_df["age_z"] = (feat_df["age"] - feat_df["age"].mean()) / feat_df["age"].std()
    feat_df.to_csv(OUT_FEATS, index=False)

    for ep, tcol in [("OS", "OS.time"), ("PFI", "PFI.time")]:
        hrs, los, his, ps = [], [], [], []
        for fname in factor_names:
            res = fit_adj_cox_feature(feat_df, fname, tcol, ep)
            hrs.append(round(res["hr"], 4))
            los.append(round(res["ci_lower"], 4))
            his.append(round(res["ci_upper"], 4))
            ps.append(res["p_value"])
        mofa_df[f"{ep}_adj_hr"] = hrs
        mofa_df[f"{ep}_adj_ci_lo"] = los
        mofa_df[f"{ep}_adj_ci_hi"] = his
        mofa_df[f"{ep}_adj_p"] = ps
        mofa_df[f"{ep}_adj_fdr"] = benjamini_hochberg(ps)
    mofa_df.to_csv(OUT_MOFA_TBL, index=False)

    wgcna_rows: list[dict] = []
    for _, mr in mod_meta_df.iterrows():
        mname = mr["module"]
        row = {
            "module": mname,
            "n_genes": int(mr["n_genes"]),
            "top5_hub_genes": mr["top5_hub_genes"],
            "R2_subtype": round(r2_explained(feat_df[mname].to_numpy(dtype=float), feat_df["subtype_clean"]), 4),
            "R2_immune": round(r2_explained(feat_df[mname].to_numpy(dtype=float), feat_df["immune_score"]), 4),
            "R2_stromal": round(r2_explained(feat_df[mname].to_numpy(dtype=float), feat_df["stromal_score"]), 4),
            "R2_tss": round(r2_explained(feat_df[mname].to_numpy(dtype=float), feat_df["tss_grouped"]), 4),
        }
        for ep, tcol in [("OS", "OS.time"), ("PFI", "PFI.time")]:
            res = fit_adj_cox_feature(feat_df, mname, tcol, ep)
            row[f"{ep}_adj_hr"] = round(res["hr"], 4)
            row[f"{ep}_adj_ci_lo"] = round(res["ci_lower"], 4)
            row[f"{ep}_adj_ci_hi"] = round(res["ci_upper"], 4)
            row[f"{ep}_adj_p"] = res["p_value"]
        wgcna_rows.append(row)
    wgcna_df = pd.DataFrame(wgcna_rows)
    for ep in ["OS", "PFI"]:
        wgcna_df[f"{ep}_adj_fdr"] = benjamini_hochberg(wgcna_df[f"{ep}_adj_p"].to_numpy())
    wgcna_df.to_csv(OUT_WGCNA_TBL, index=False)

    # Free pre-filtered matrices after MOFA+/WGCNA
    del X_mrna, X_cna
    gc.collect()

    # =========================================================================
    # 3. Upgraded 5x5 Repeated Stratified OOF Survival Benchmark (OS & PFI)
    # =========================================================================
    bench_base = feat_df.dropna(subset=["age", "stage_high", "er_negative"]).copy().reset_index(drop=True)
    sample_idx_map = {s: i for i, s in enumerate(sample_order)}
    b_idx = [sample_idx_map[s] for s in bench_base["sample"]]

    Xm_full_b = mrna_all_vals[b_idx]  # n x 20530 float32
    Xr_full_b = X_rppa[b_idx]         # n x 131 float32
    Xc_full_b = cna_all_vals[b_idx]   # n x 24776 float32

    # Honest 4-level AJCC clinical stage baseline (Stage II, III, IV vs Stage I ref)
    stage_dum = pd.DataFrame(
        {
            "stage_II": (bench_base["stage_simple"] == "Stage II").astype(float),
            "stage_III": (bench_base["stage_simple"] == "Stage III").astype(float),
            "stage_IV": (bench_base["stage_simple"] == "Stage IV").astype(float),
        }
    )
    pam_dum = pd.get_dummies(bench_base["subtype_clean"], prefix="sub", drop_first=True, dtype=float)
    X_clin = np.hstack([bench_base[["age"]].to_numpy(dtype=np.float64), stage_dum.to_numpy(dtype=np.float64)])
    X_clin_er_pam = np.hstack([X_clin, bench_base[["er_negative"]].to_numpy(dtype=np.float64), pam_dum.to_numpy(dtype=np.float64)])
    X_mofa_mat = bench_base[factor_names].to_numpy(dtype=np.float64)
    X_wgcna_mat = bench_base[me_cols].to_numpy(dtype=np.float64)

    model_names = [
        "Clinical (Age+4-Stage)",
        "Clinical + ER + PAM50",
        "MOFA+ Only",
        "Clinical + MOFA+",
        "Clinical + WGCNA MEs",
        "Clinical + Inductive PCA",
    ]
    bench_rows: list[dict] = []
    bench_summary: dict[str, list[dict]] = {}

    for ep, tcol in [("OS", "OS.time"), ("PFI", "PFI.time")]:
        t = bench_base[tcol].to_numpy(dtype=np.float64)
        e = bench_base[ep].to_numpy(dtype=int)
        y_surv = Surv.from_arrays(event=e.astype(bool), time=t)
        rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)

        c_scores: dict[str, list[float]] = {m: [] for m in model_names}
        ipcw_scores: dict[str, list[float]] = {m: [] for m in model_names}
        brier_scores: dict[str, list[float]] = {m: [] for m in model_names}
        n_tr_ref = 0
        n_va_ref = 0

        for split_i, (tr, va) in enumerate(rskf.split(X_clin, e)):
            y_tr, y_va = y_surv[tr], y_surv[va]
            e_tr, t_va, e_va = e[tr], t[va], e[va]
            if e_va.sum() == 0:
                continue
            n_tr_ref, n_va_ref = int(len(tr)), int(len(va))

            # 100% leak-free Inductive PCA: variance filter + scaling + PCA strictly INSIDE train fold
            var_m = np.var(Xm_full_b[tr], axis=0)
            idx_m = np.argpartition(-var_m, TOP_MRNA_GENES)[:TOP_MRNA_GENES]
            var_c = np.var(Xc_full_b[tr], axis=0)
            idx_c = np.argpartition(-var_c, TOP_CNA_GENES)[:TOP_CNA_GENES]

            sm = StandardScaler().fit(Xm_full_b[tr][:, idx_m].astype(np.float64))
            sr = StandardScaler().fit(Xr_full_b[tr].astype(np.float64))
            sc = StandardScaler().fit(Xc_full_b[tr][:, idx_c].astype(np.float64))
            pca_m = PCA(n_components=4, random_state=SEED).fit(sm.transform(Xm_full_b[tr][:, idx_m].astype(np.float64)))
            pca_r = PCA(n_components=3, random_state=SEED).fit(sr.transform(Xr_full_b[tr].astype(np.float64)))
            pca_c = PCA(n_components=3, random_state=SEED).fit(sc.transform(Xc_full_b[tr][:, idx_c].astype(np.float64)))

            X_ind_tr = np.hstack([
                pca_m.transform(sm.transform(Xm_full_b[tr][:, idx_m].astype(np.float64))),
                pca_r.transform(sr.transform(Xr_full_b[tr].astype(np.float64))),
                pca_c.transform(sc.transform(Xc_full_b[tr][:, idx_c].astype(np.float64))),
            ])
            X_ind_va = np.hstack([
                pca_m.transform(sm.transform(Xm_full_b[va][:, idx_m].astype(np.float64))),
                pca_r.transform(sr.transform(Xr_full_b[va].astype(np.float64))),
                pca_c.transform(sc.transform(Xc_full_b[va][:, idx_c].astype(np.float64))),
            ])

            feature_pairs = {
                "Clinical (Age+4-Stage)": (X_clin[tr], X_clin[va]),
                "Clinical + ER + PAM50": (X_clin_er_pam[tr], X_clin_er_pam[va]),
                "MOFA+ Only": (X_mofa_mat[tr], X_mofa_mat[va]),
                "Clinical + MOFA+": (np.hstack([X_clin[tr], X_mofa_mat[tr]]), np.hstack([X_clin[va], X_mofa_mat[va]])),
                "Clinical + WGCNA MEs": (np.hstack([X_clin[tr], X_wgcna_mat[tr]]), np.hstack([X_clin[va], X_wgcna_mat[va]])),
                "Clinical + Inductive PCA": (np.hstack([X_clin[tr], X_ind_tr]), np.hstack([X_clin[va], X_ind_va])),
            }

            for m_name, (F_tr, F_va) in feature_pairs.items():
                scaler = StandardScaler()
                F_tr_s = scaler.fit_transform(F_tr)
                F_va_s = scaler.transform(F_va)
                mdl, best_alpha = fit_coxnet_inner_cv(F_tr_s, y_tr, e_tr, seed=SEED + split_i)
                pred = mdl.predict(F_va_s)
                c_val = harrell_c_index(t_va, e_va, pred)
                ipcw_val, brier_val = safe_ipcw_and_brier(mdl, y_tr, y_va, F_va_s, pred, tau=HORIZON_5Y_DAYS)

                c_scores[m_name].append(c_val)
                ipcw_scores[m_name].append(ipcw_val)
                brier_scores[m_name].append(brier_val)
                bench_rows.append(
                    {
                        "endpoint": ep,
                        "split_idx": split_i,
                        "model": m_name,
                        "best_alpha": round(best_alpha, 6),
                        "oof_c_index": round(c_val, 5),
                        "uno_ipcw_c_index": round(ipcw_val, 5) if np.isfinite(ipcw_val) else None,
                        "brier_5y": round(brier_val, 5) if np.isfinite(brier_val) else None,
                    }
                )

        base_c = np.array(c_scores["Clinical (Age+4-Stage)"], dtype=float)
        base_b = np.array(brier_scores["Clinical (Age+4-Stage)"], dtype=float)
        ep_sum: list[dict] = []
        for m_name in model_names:
            arr_c = np.array(c_scores[m_name], dtype=float)
            arr_ipcw = np.array(ipcw_scores[m_name], dtype=float)
            arr_b = np.array(brier_scores[m_name], dtype=float)
            diff_c = arr_c - base_c
            nb = nadeau_bengio_paired_ttest(diff_c, n_train=n_tr_ref, n_test=n_va_ref)
            if m_name == "Clinical (Age+4-Stage)":
                nb["t_stat"], nb["p_value"] = 0.0, 1.0
            ep_sum.append(
                {
                    "endpoint": ep,
                    "model": m_name,
                    "n_splits": int(arr_c.size),
                    "n_obs": int(len(bench_base)),
                    "n_events": int(e.sum()),
                    "mean_c_index": round(float(np.nanmean(arr_c)), 4),
                    "sd_c_index": round(float(np.nanstd(arr_c)), 4),
                    "mean_delta_vs_clinical": round(float(np.nanmean(diff_c)), 4),
                    "nb_t_stat": round(float(nb["t_stat"]), 4) if np.isfinite(nb["t_stat"]) else 0.0,
                    "nb_p_value": float(nb["p_value"]),
                    "mean_ipcw_c_index": round(float(np.nanmean(arr_ipcw)), 4) if np.any(np.isfinite(arr_ipcw)) else None,
                    "mean_brier_5y": round(float(np.nanmean(arr_b)), 4) if np.any(np.isfinite(arr_b)) else None,
                    "mean_delta_brier_5y": round(float(np.nanmean(arr_b - base_b)), 4) if np.any(np.isfinite(arr_b)) else None,
                }
            )
        bench_summary[ep] = ep_sum

    pd.DataFrame(bench_rows).to_csv(OUT_BENCH_TBL, index=False)
    peak_rss = max(peak_rss, rss_gb())

    # =========================================================================
    # 4. Generate Figure 3
    # =========================================================================
    plot_fig3(
        mofa_df=mofa_df,
        wgcna_df=wgcna_df,
        wgcna_info=wgcna_info,
        bench_summary=bench_summary,
        n_aligned=int(len(sample_order)),
        n_bench=int(len(bench_base)),
        n_rppa_feats=int(len(rppa_feats)),
    )

    # =========================================================================
    # 5. Save Stage 03 Audit JSON
    # =========================================================================
    payload = {
        "schema_version": "3.0",
        "stage": "03_multiomics_wgcna_mofa",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "aligned_3omics_n": int(len(sample_order)),
        "aligned_3omics_os_events": int(aligned["OS"].sum()),
        "aligned_3omics_pfi_events": int(aligned["PFI"].sum()),
        "benchmark_complete_case_n": int(len(bench_base)),
        "benchmark_os_events": int(bench_base["OS"].sum()),
        "benchmark_pfi_events": int(bench_base["PFI"].sum()),
        "benchmark_protocol": {
            "clinical_baseline": "Age + 4-level AJCC Stage (II, III, IV vs I)",
            "outer_cv": "RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)",
            "inner_cv": "3-fold StratifiedKFold selecting Coxnet alpha by Harrell's C-index",
            "inductive_pca_leak_free": True,
            "paired_test": "Nadeau & Bengio (2003) corrected resampled paired t-test",
            "calibration_horizon_days": HORIZON_5Y_DAYS,
        },
        "mofa_n_active_factors": int(n_k),
        "mofa_factors": mofa_df.to_dict(orient="records"),
        "wgcna_summary": wgcna_info,
        "wgcna_modules": wgcna_df.to_dict(orient="records"),
        "oof_benchmark_5x5": bench_summary,
        "peak_rss_gb": round(float(peak_rss), 4),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== STAGE 03 UPGRADED MULTI-OMICS INTEGRATION COMPLETE ===")
    print(f"MOFA+ active factors: {n_k} | WGCNA beta={wgcna_info['chosen_beta']} (R2={wgcna_info['chosen_beta_r2']}), modules={wgcna_info['n_modules']}")
    for ep in ["OS", "PFI"]:
        print(f"--- 5x5 OOF Benchmark ({ep}, Nadeau-Bengio corrected t-test) ---")
        for r in bench_summary[ep]:
            print(
                f"  {r['model']:26s}: C={r['mean_c_index']:.4f}+/-{r['sd_c_index']:.4f} "
                f"(dC={r['mean_delta_vs_clinical']:+.4f}, NB p={r['nb_p_value']:.3g}) | "
                f"IPCW={r['mean_ipcw_c_index']} | Brier5y={r['mean_brier_5y']}"
            )
    print(f"Peak RSS: {peak_rss:.4f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
