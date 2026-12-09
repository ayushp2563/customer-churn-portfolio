"""Classification metrics, bootstrap CIs, and model comparison tests."""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_report_dict(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Precision, recall, F1, accuracy at a decision threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> tuple[float, float, float]:
    """
    Percentile bootstrap CI for ROC-AUC.

    Returns (point_estimate, lower, upper).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    point = roc_auc_score(y_true, y_prob)
    if n < 2 or len(np.unique(y_true)) < 2:
        return float(point), float(point), float(point)

    boot_scores: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        y_b = y_true[idx]
        p_b = y_prob[idx]
        if len(np.unique(y_b)) < 2:
            continue
        boot_scores.append(roc_auc_score(y_b, p_b))

    if not boot_scores:
        return float(point), float(point), float(point)

    lower = float(np.percentile(boot_scores, 100 * alpha / 2))
    upper = float(np.percentile(boot_scores, 100 * (1 - alpha / 2)))
    return float(point), lower, upper


def bootstrap_auc_difference_test(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_bootstrap: int = 2000,
    random_state: int = 42,
) -> dict[str, float]:
    """
    Paired bootstrap test: H0 difference in AUC (a - b) = 0.

    Returns observed difference, CI for difference, and two-sided p-value.
    """
    y_true = np.asarray(y_true)
    prob_a = np.asarray(prob_a)
    prob_b = np.asarray(prob_b)
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    auc_a = roc_auc_score(y_true, prob_a)
    auc_b = roc_auc_score(y_true, prob_b)
    observed = auc_a - auc_b

    diffs: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        y_b = y_true[idx]
        if len(np.unique(y_b)) < 2:
            continue
        da = roc_auc_score(y_b, prob_a[idx])
        db = roc_auc_score(y_b, prob_b[idx])
        diffs.append(da - db)

    if not diffs:
        return {
            "auc_a": float(auc_a),
            "auc_b": float(auc_b),
            "diff": float(observed),
            "diff_ci_lower": float(observed),
            "diff_ci_upper": float(observed),
            "p_value": 1.0,
        }

    diffs_arr = np.array(diffs)
    # Two-sided p-value: fraction of bootstrap replicates at least as extreme as 0
    p_value = 2 * min(np.mean(diffs_arr <= 0), np.mean(diffs_arr >= 0))
    p_value = float(min(1.0, max(p_value, 1.0 / (n_bootstrap + 1))))

    return {
        "auc_a": float(auc_a),
        "auc_b": float(auc_b),
        "diff": float(observed),
        "diff_ci_lower": float(np.percentile(diffs_arr, 2.5)),
        "diff_ci_upper": float(np.percentile(diffs_arr, 97.5)),
        "p_value": p_value,
    }


def tune_threshold_f1(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Grid search threshold in [0.05, 0.95] maximizing F1. Returns (threshold, best_f1)."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        f1 = f1_score(y_true, y_prob >= t, zero_division=0)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_t = float(t)
    return best_t, best_f1


def cv_aggregate_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """Single-fold style metrics from out-of-fold or holdout predictions."""
    point, lo, hi = bootstrap_auc_ci(y_true, y_prob, n_bootstrap=500, random_state=0)
    base = classification_report_dict(y_true, y_prob, threshold=0.5)
    base["roc_auc_ci_lower"] = lo
    base["roc_auc_ci_upper"] = hi
    return base


def two_proportion_z_test(
    successes_control: int,
    n_control: int,
    successes_treatment: int,
    n_treatment: int,
) -> dict[str, float]:
    """Two-sample z-test; ``diff`` is treatment rate minus control rate."""
    p_control = successes_control / n_control
    p_treatment = successes_treatment / n_treatment
    p_pool = (successes_control + successes_treatment) / (n_control + n_treatment)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_control + 1 / n_treatment))
    diff = p_treatment - p_control
    if se == 0:
        z = 0.0
        p = 1.0
    else:
        z = diff / se
        p = 2 * (1 - stats.norm.cdf(abs(z)))
    return {
        "p_control": float(p_control),
        "p_treatment": float(p_treatment),
        "diff": float(diff),
        "z_stat": float(z),
        "p_value": float(p),
    }