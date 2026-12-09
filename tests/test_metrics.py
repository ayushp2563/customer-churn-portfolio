import numpy as np
import pytest

from churn_portfolio.metrics import (
    bootstrap_auc_ci,
    classification_report_dict,
    tune_threshold_f1,
    two_proportion_z_test,
)


def test_classification_report_perfect_scores():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    out = classification_report_dict(y, p, threshold=0.5)
    assert out["roc_auc"] == 1.0
    assert out["f1"] == 1.0


def test_bootstrap_auc_ci_bounds():
    rng = np.random.default_rng(0)
    y = np.concatenate([np.zeros(50), np.ones(50)]).astype(int)
    p = np.concatenate([rng.uniform(0, 0.4, 50), rng.uniform(0.6, 1, 50)])
    point, lo, hi = bootstrap_auc_ci(y, p, n_bootstrap=200, random_state=0)
    assert lo <= point <= hi


def test_tune_threshold_improves_or_matches_default():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0.2, 0.4, 0.45, 0.55, 0.9])
    t, f1 = tune_threshold_f1(y, p)
    default_f1 = classification_report_dict(y, p, 0.5)["f1"]
    assert f1 >= default_f1
    assert 0.05 <= t <= 0.95


def test_two_proportion_z_detects_difference():
    # 50% vs 70%
    out = two_proportion_z_test(50, 100, 70, 100)
    assert out["diff"] == pytest.approx(0.2)
    assert out["p_value"] < 0.05