"""Model training, cross-validation, and reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from churn_portfolio.data import feature_target_split, load_churn_data
from churn_portfolio.metrics import (
    bootstrap_auc_ci,
    bootstrap_auc_difference_test,
    classification_report_dict,
    cv_aggregate_metrics,
    tune_threshold_f1,
)
from churn_portfolio.preprocess import get_feature_names, make_model_pipeline


def _model_candidates() -> dict[str, Any]:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
    }


def evaluate_models_cv(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """
    Stratified K-fold CV: out-of-fold predicted probabilities per model.

    Returns summary table and dict of OOF prob arrays.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows: list[dict[str, Any]] = []
    oof_probs: dict[str, np.ndarray] = {}

    for name, estimator in _model_candidates().items():
        pipe = make_model_pipeline(estimator)
        prob = cross_val_predict(
            pipe,
            X,
            y,
            cv=cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        oof_probs[name] = prob
        metrics = cv_aggregate_metrics(y.values, prob)
        rows.append({"model": name, **metrics})

    summary = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    return summary, oof_probs


def fit_best_and_report(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    reports_dir: Path,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit chosen model on train, evaluate on test, plots and threshold tuning."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    estimator = _model_candidates()[model_name]
    pipe = make_model_pipeline(estimator)
    pipe.fit(X_train, y_train)

    test_prob = pipe.predict_proba(X_test)[:, 1]
    train_prob = pipe.predict_proba(X_train)[:, 1]
    threshold, _ = tune_threshold_f1(y_train.values, train_prob)

    test_metrics_default = classification_report_dict(y_test.values, test_prob, 0.5)
    test_metrics_tuned = classification_report_dict(y_test.values, test_prob, threshold)
    _, auc_lo, auc_hi = bootstrap_auc_ci(y_test.values, test_prob, random_state=random_state)

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, test_prob, ax=ax, name=model_name)
    ax.set_title(f"ROC curve — {model_name} (test)")
    fig.tight_layout()
    fig.savefig(reports_dir / f"roc_curve_{model_name}.png", dpi=150)
    plt.close(fig)

    _plot_feature_importance(pipe, X_test, y_test, model_name, reports_dir, random_state)

    return {
        "model": model_name,
        "test_roc_auc": test_metrics_default["roc_auc"],
        "test_roc_auc_ci_lower": auc_lo,
        "test_roc_auc_ci_upper": auc_hi,
        "test_metrics_default_threshold": test_metrics_default,
        "test_metrics_tuned_threshold": test_metrics_tuned,
        "tuned_threshold": threshold,
    }


def _plot_feature_importance(
    pipe,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    reports_dir: Path,
    random_state: int,
) -> None:
    """Tree importances or permutation importance for any pipeline."""
    preprocess = pipe.named_steps["preprocess"]
    feature_names = get_feature_names(preprocess)
    model = pipe.named_steps["model"]

    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
        title = "Feature importances (Gini)"
    else:
        result = permutation_importance(
            pipe,
            X_test,
            y_test,
            n_repeats=15,
            random_state=random_state,
            n_jobs=-1,
            scoring="roc_auc",
        )
        imp = result.importances_mean
        title = "Permutation importance (ROC-AUC)"

    order = np.argsort(imp)[-15:]
    top_names = [feature_names[i] for i in order]
    top_vals = imp[order]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=top_vals, y=top_names, orient="h", ax=ax)
    ax.set_title(f"{title} — {model_name}")
    fig.tight_layout()
    fig.savefig(reports_dir / f"feature_importance_{model_name}.png", dpi=150)
    plt.close(fig)


def run_training_pipeline(
    csv_path: Path,
    reports_dir: Path,
    random_state: int = 42,
) -> dict[str, Any]:
    """End-to-end: CV comparison, significance test, fit best on holdout."""
    df = load_churn_data(csv_path)
    X, y = feature_target_split(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=random_state,
    )

    cv_summary, oof_probs = evaluate_models_cv(X_train, y_train, random_state=random_state)
    top_two = cv_summary["model"].iloc[:2].tolist()
    comp = bootstrap_auc_difference_test(
        y_train.values,
        oof_probs[top_two[0]],
        oof_probs[top_two[1]],
        random_state=random_state,
    )

    best_name = cv_summary["model"].iloc[0]
    holdout = fit_best_and_report(
        X_train, y_train, X_test, y_test, best_name, reports_dir, random_state
    )

    # Refit best for optional artifact
    best_pipe = make_model_pipeline(_model_candidates()[best_name])
    best_pipe.fit(X_train, y_train)

    payload = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "churn_rate_train": float(y_train.mean()),
        "cv_summary": cv_summary.to_dict(orient="records"),
        "top_two_comparison": {
            "model_a": top_two[0],
            "model_b": top_two[1],
            **comp,
        },
        "holdout_best_model": holdout,
    }

    out_json = Path(reports_dir) / "model_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    cv_summary.to_csv(Path(reports_dir) / "cv_model_comparison.csv", index=False)

    return payload