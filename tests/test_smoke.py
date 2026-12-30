"""Lightweight CI smoke tests (<15s) for core survival and statistical audit helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lifelines.statistics import logrank_test
from scipy import stats

from stats_utils import (  # noqa: E402
    benjamini_hochberg,
    compute_signed_tom,
    fast_logrank_p,
    fit_cox_with_schoenfeld,
    harrell_c_index,
    nadeau_bengio_paired_ttest,
    naive_min_p_cutpoint,
    oof_cutpoint_evaluation,
)


def test_fast_logrank_matches_lifelines() -> None:
    times = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 6.0, 8.0, 10.0, 12.0])
    events = np.array([1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1])
    group = np.array([True, True, True, True, False, True, False, False, True, False, False, False])

    p_fast = fast_logrank_p(times, events, group)
    p_ll = float(
        logrank_test(
            times[group],
            times[~group],
            event_observed_A=events[group],
            event_observed_B=events[~group],
        ).p_value
    )
    assert abs(p_fast - p_ll) < 1e-8


def test_benjamini_hochberg_bounds_and_nans() -> None:
    pvals = np.array([0.001, 0.02, np.nan, 0.5, 0.9])
    qvals = benjamini_hochberg(pvals)
    assert np.isnan(qvals[2])
    valid = qvals[~np.isnan(qvals)]
    assert np.all((valid >= 0.0) & (valid <= 1.0))
    assert qvals[0] <= qvals[1] <= qvals[3] <= qvals[4]


def test_harrell_c_index_direction() -> None:
    times = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    events = np.array([1, 1, 1, 1, 1])
    risk_good = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    risk_bad = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert np.isclose(harrell_c_index(times, events, risk_good), 1.0)
    assert np.isclose(harrell_c_index(times, events, risk_bad), 0.0)


def test_naive_cutpoint_optimism_vs_oof_on_noise() -> None:
    rng = np.random.default_rng(123)
    n = 120
    # Pure noise feature unrelated to survival
    values = rng.normal(size=n)
    times = rng.exponential(scale=10.0, size=n) + 0.1
    events = rng.binomial(1, 0.6, size=n)

    naive = naive_min_p_cutpoint(values, times, events, min_group_frac=0.2, n_grid=25)
    oof = oof_cutpoint_evaluation(values, times, events, n_splits=5, seed=42, min_group_frac=0.2, n_grid=25)

    assert np.isfinite(naive["min_logrank_p"])
    assert np.isfinite(oof["oof_logrank_p"])
    assert np.isfinite(oof["oof_c_index"])
    # In-sample min-p search should look artificially stronger (lower p) than strict OOF
    assert naive["min_logrank_p"] <= oof["oof_logrank_p"]
    assert naive["apparent_c_index"] >= oof["oof_c_index"] - 1e-9


def test_fit_cox_with_schoenfeld_synthetic() -> None:
    rng = np.random.default_rng(7)
    n = 80
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    times = rng.exponential(scale=np.exp(-0.9 * x1)) + 0.1
    events = rng.binomial(1, 0.75, size=n)
    df = pd.DataFrame({"time": times, "event": events, "x1": x1, "x2": x2})

    res = fit_cox_with_schoenfeld(df, duration_col="time", event_col="event")
    cph = res["model"]
    assert res["n_obs"] == n
    assert cph.params_["x1"] > 0.0
    assert 0.5 < res["concordance_index"] <= 1.0
    assert "x1" in res["schoenfeld_p_by_covariate"]
    assert np.isfinite(res["min_schoenfeld_p"])


def test_nadeau_bengio_more_conservative_than_naive_ttest() -> None:
    rng = np.random.default_rng(42)
    diffs = 0.04 + rng.normal(0.0, 0.02, size=25)
    nb = nadeau_bengio_paired_ttest(diffs, n_train=529, n_test=133)
    naive_t, naive_p = stats.ttest_1samp(diffs, 0.0)
    naive_se = float(np.std(diffs, ddof=1) / np.sqrt(diffs.size))
    assert nb["corrected_se"] > naive_se
    assert abs(nb["t_stat"]) < abs(float(naive_t))
    assert nb["p_value"] > float(naive_p)


def test_signed_tom_properties() -> None:
    rng = np.random.default_rng(99)
    X = rng.normal(size=(40, 12)).astype(np.float32)
    tom = compute_signed_tom(X, beta=6)
    assert tom.shape == (12, 12)
    assert np.allclose(tom, tom.T, atol=1e-6)
    assert np.allclose(np.diag(tom), 1.0, atol=1e-6)
    assert np.all((tom >= 0.0) & (tom <= 1.0))
