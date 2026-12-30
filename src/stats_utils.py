"""Shared statistical utilities for survival analysis, PH diagnostics, and leakage auditing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import psutil
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import concordance_index
from scipy.stats import chi2, t as student_t
from sklearn.model_selection import StratifiedKFold


def fast_logrank_p(
    times: np.ndarray,
    events: np.ndarray,
    group_mask: np.ndarray,
) -> float:
    """Exact two-group Mantel-Haenszel log-rank p-value (matches lifelines.logrank_test)."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int64)
    g = np.asarray(group_mask, dtype=bool)

    ev_times = t[e == 1]
    if ev_times.size == 0 or not np.any(g) or not np.any(~g):
        return 1.0

    u_t = np.unique(ev_times)
    # Sort descending to count at-risk >= u_t via searchsorted
    t_all_s = np.sort(t)
    t_a_s = np.sort(t[g])
    n_i = (t_all_s.size - np.searchsorted(t_all_s, u_t, side="left")).astype(np.float64)
    n_1i = (t_a_s.size - np.searchsorted(t_a_s, u_t, side="left")).astype(np.float64)
    n_2i = n_i - n_1i

    # Event counts at exact unique event times
    idx_all = np.searchsorted(u_t, ev_times)
    d_i = np.bincount(idx_all, minlength=u_t.size).astype(np.float64)
    ev_a = t[(e == 1) & g]
    if ev_a.size > 0:
        d_1i = np.bincount(np.searchsorted(u_t, ev_a), minlength=u_t.size).astype(np.float64)
    else:
        d_1i = np.zeros(u_t.size, dtype=np.float64)

    valid = n_i > 1.0
    if not np.any(valid):
        return 1.0

    n_v = n_i[valid]
    n1_v = n_1i[valid]
    n2_v = n_2i[valid]
    d_v = d_i[valid]
    d1_v = d_1i[valid]

    e1_v = d_v * (n1_v / n_v)
    var_v = (n1_v * n2_v * d_v * (n_v - d_v)) / (n_v * n_v * (n_v - 1.0))

    total_var = float(np.sum(var_v))
    if total_var <= 0.0:
        return 1.0
    stat = float(np.sum(d1_v - e1_v)) ** 2 / total_var
    return float(chi2.sf(stat, df=1))


def rss_gb() -> float:
    """Return current process resident set size (RSS) in GiB."""
    return psutil.Process().memory_info().rss / (1024**3)


def benjamini_hochberg(pvals: np.ndarray | list[float]) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values, preserving NaNs."""
    arr = np.asarray(pvals, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    valid = np.isfinite(arr)
    if not np.any(valid):
        return out
    pv = np.clip(arr[valid], 0.0, 1.0)
    n = pv.size
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * n / np.arange(1, n + 1, dtype=float)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    restored = np.empty(n, dtype=float)
    restored[order] = adj
    out[valid] = restored
    return out


def harrell_c_index(
    event_times: np.ndarray | pd.Series,
    event_observed: np.ndarray | pd.Series,
    risk_scores: np.ndarray | pd.Series,
) -> float:
    """Compute Harrell's C-index where higher risk_scores mean shorter survival."""
    t = np.asarray(event_times, dtype=float)
    e = np.asarray(event_observed, dtype=int)
    r = np.asarray(risk_scores, dtype=float)
    mask = np.isfinite(t) & np.isfinite(r) & np.isin(e, [0, 1]) & (t >= 0)
    if mask.sum() < 2 or e[mask].sum() == 0:
        return float("nan")
    # lifelines.utils.concordance_index expects higher predicted_scores => longer survival
    return float(concordance_index(t[mask], -r[mask], e[mask]))


def naive_min_p_cutpoint(
    values: np.ndarray | pd.Series,
    times: np.ndarray | pd.Series,
    events: np.ndarray | pd.Series,
    min_group_frac: float = 0.2,
    n_grid: int = 25,
) -> dict:
    """Scan quantile cutpoints in-sample to find the minimum log-rank p-value (optimistic)."""
    v = np.asarray(values, dtype=float)
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    mask = np.isfinite(v) & np.isfinite(t) & np.isin(e, [0, 1])
    v, t, e = v[mask], t[mask], e[mask]

    if v.size < 10 or e.sum() < 2:
        return {
            "cutpoint": float("nan"),
            "min_logrank_p": float("nan"),
            "apparent_c_index": float("nan"),
            "direction": 0,
            "n_tested": 0,
        }

    quantiles = np.linspace(min_group_frac, 1.0 - min_group_frac, n_grid)
    candidates = np.unique(np.quantile(v, quantiles))
    min_n = max(2, int(np.floor(min_group_frac * v.size)))

    best = {
        "cutpoint": float(np.median(v)),
        "min_logrank_p": 1.0,
        "apparent_c_index": 0.5,
        "direction": 1,
        "n_tested": 0,
    }
    n_tested = 0
    for c in candidates:
        high = v >= c
        n_high = int(high.sum())
        n_low = int((~high).sum())
        if n_high < min_n or n_low < min_n:
            continue
        n_tested += 1
        p_val = fast_logrank_p(t, e, high)
        if p_val < best["min_logrank_p"]:
            # Determine direction from observed vs expected in the high group
            c_pos = harrell_c_index(t, e, high.astype(float))
            direction = 1 if c_pos >= 0.5 else -1
            c_oriented = c_pos if direction == 1 else (1.0 - c_pos)
            best = {
                "cutpoint": float(c),
                "min_logrank_p": p_val,
                "apparent_c_index": float(c_oriented),
                "direction": direction,
                "n_tested": n_tested,
            }
    best["n_tested"] = n_tested
    return best


def oof_cutpoint_evaluation(
    values: np.ndarray | pd.Series,
    times: np.ndarray | pd.Series,
    events: np.ndarray | pd.Series,
    n_splits: int = 5,
    seed: int = 42,
    min_group_frac: float = 0.2,
    n_grid: int = 25,
) -> dict:
    """Evaluate min-p cutpoint selection strictly out-of-fold using StratifiedKFold."""
    v = np.asarray(values, dtype=float)
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    mask = np.isfinite(v) & np.isfinite(t) & np.isin(e, [0, 1])
    v, t, e = v[mask], t[mask], e[mask]

    if v.size < max(10, n_splits * 2) or e.sum() < n_splits or (e == 0).sum() < n_splits:
        return {
            "oof_logrank_p": float("nan"),
            "oof_c_index": float("nan"),
            "mean_train_cutpoint": float("nan"),
            "n_splits": int(n_splits),
        }

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_risk = np.zeros(v.size, dtype=float)
    train_cutpoints: list[float] = []
    train_pvals: list[float] = []

    for tr_idx, va_idx in skf.split(v, e):
        fit = naive_min_p_cutpoint(
            v[tr_idx],
            t[tr_idx],
            e[tr_idx],
            min_group_frac=min_group_frac,
            n_grid=n_grid,
        )
        c = fit["cutpoint"]
        direction = fit["direction"]
        train_cutpoints.append(c)
        train_pvals.append(fit["min_logrank_p"])
        va_high = (v[va_idx] >= c).astype(float)
        oof_risk[va_idx] = va_high if direction >= 0 else (1.0 - va_high)

    high_oof = oof_risk >= 0.5
    if high_oof.sum() < 2 or (~high_oof).sum() < 2:
        oof_p = 1.0
    else:
        oof_p = fast_logrank_p(t, e, high_oof)

    return {
        "oof_logrank_p": oof_p,
        "oof_c_index": harrell_c_index(t, e, oof_risk),
        "mean_train_cutpoint": float(np.nanmean(train_cutpoints)),
        "median_train_min_p": float(np.nanmedian(train_pvals)),
        "n_splits": int(n_splits),
    }


def fit_cox_with_schoenfeld(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    penalizer: float = 0.0,
) -> dict:
    """Fit a lifelines CoxPHFitter model and run rank-transformed Schoenfeld PH diagnostics."""
    clean = df.dropna().copy()
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(clean, duration_col=duration_col, event_col=event_col)

    ph_test = proportional_hazard_test(cph, clean, time_transform="rank")
    ph_summary = ph_test.summary.copy()
    ph_p_by_cov = {str(idx): float(row["p"]) for idx, row in ph_summary.iterrows()}
    min_ph_p = float(ph_summary["p"].min()) if not ph_summary.empty else float("nan")

    return {
        "model": cph,
        "n_obs": int(clean.shape[0]),
        "n_events": int(clean[event_col].sum()),
        "concordance_index": float(cph.concordance_index_),
        "log_likelihood_ratio_p": float(cph.log_likelihood_ratio_test().p_value),
        "schoenfeld_summary": ph_summary,
        "schoenfeld_p_by_covariate": ph_p_by_cov,
        "min_schoenfeld_p": min_ph_p,
    }


def nadeau_bengio_paired_ttest(
    diffs: np.ndarray | list[float],
    n_train: int,
    n_test: int,
) -> dict[str, float]:
    """Nadeau & Bengio (2003) corrected resampled paired t-test for repeated k-fold CV."""
    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    m = d.size
    if m < 2 or n_train <= 0 or n_test <= 0:
        return {
            "mean_diff": float(np.nanmean(d)) if m else float("nan"),
            "corrected_se": float("nan"),
            "t_stat": float("nan"),
            "p_value": 1.0,
            "df": float(max(0, m - 1)),
        }
    mean_d = float(np.mean(d))
    var_d = float(np.var(d, ddof=1))
    corr_var = (1.0 / m + float(n_test) / float(n_train)) * var_d
    corr_se = float(np.sqrt(max(corr_var, 0.0)))
    if corr_se <= 1e-15:
        t_stat = 0.0 if abs(mean_d) <= 1e-15 else float(np.sign(mean_d) * np.inf)
        p_val = 1.0 if abs(mean_d) <= 1e-15 else 0.0
    else:
        t_stat = mean_d / corr_se
        p_val = float(2.0 * student_t.sf(abs(t_stat), df=m - 1))
    return {
        "mean_diff": mean_d,
        "corrected_se": corr_se,
        "t_stat": float(t_stat),
        "p_value": p_val,
        "df": float(m - 1),
    }


def compute_signed_tom(X_samples_x_genes: np.ndarray, beta: int = 6) -> np.ndarray:
    """Compute exact vectorized signed Topological Overlap Matrix (genes x genes)."""
    X = np.asarray(X_samples_x_genes, dtype=np.float32)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd = np.where(sd == 0, 1.0, sd)
    Xz = (X - mu) / sd
    n_samples = float(Xz.shape[0])
    R = np.clip((Xz.T @ Xz) / n_samples, -1.0, 1.0)
    S = 0.5 * (1.0 + R)
    np.fill_diagonal(S, 0.0)
    A = np.power(S, beta, dtype=np.float32)
    np.fill_diagonal(A, 0.0)
    k = A.sum(axis=1)
    AA = A @ A
    denom = np.minimum.outer(k, k) + 1.0 - A
    tom = np.where(denom > 1e-12, (AA + A) / denom, 0.0)
    np.fill_diagonal(tom, 1.0)
    tom = 0.5 * (tom + tom.T)
    return np.clip(tom, 0.0, 1.0)
