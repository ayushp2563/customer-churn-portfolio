"""Simulated retention-offer A/B test: power, sample size, and inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint, proportions_ztest

from churn_portfolio.metrics import two_proportion_z_test


def retention_sample_size(
    p_control: float,
    mde_relative: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
) -> int:
    """
    Per-arm sample size for a two-proportion test (normal approximation).

    ``mde_relative`` is the minimum detectable *relative* lift on the control rate
    (e.g. 0.10 means +10% relative: p_treatment = p_control * 1.10).
    """
    from scipy import stats as sp_stats

    p_treatment = min(p_control * (1 + mde_relative), 0.99)
    p_bar = (p_control + ratio * p_treatment) / (1 + ratio)
    z_alpha = sp_stats.norm.ppf(1 - alpha / 2)
    z_beta = sp_stats.norm.ppf(power)
    num = (
        z_alpha * np.sqrt(p_bar * (1 - p_bar) * (1 + 1 / ratio))
        + z_beta
        * np.sqrt(
            p_control * (1 - p_control) + p_treatment * (1 - p_treatment) / ratio
        )
    ) ** 2
    denom = (p_treatment - p_control) ** 2
    if denom <= 0:
        raise ValueError("MDE must imply p_treatment != p_control")
    return int(np.ceil(num / denom))


def simulate_retention_experiment(
    n_control: int,
    n_treatment: int,
    p_control: float,
    lift: float,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Simulate binary retention outcomes for control vs discount offer.

    ``lift`` is additive on probability scale (e.g. 0.03 → +3 percentage points).
    """
    rng = np.random.default_rng(random_state)
    p_treatment = min(max(p_control + lift, 0.0), 1.0)
    ctrl = rng.binomial(1, p_control, size=n_control)
    treat = rng.binomial(1, p_treatment, size=n_treatment)
    return pd.DataFrame(
        {
            "group": ["control"] * n_control + ["treatment"] * n_treatment,
            "retained": np.concatenate([ctrl, treat]),
        }
    )


def analyze_ab_test(df: pd.DataFrame, alpha: float = 0.05) -> dict[str, object]:
    """Two-proportion z-test, Wilson CIs, and chi-square via statsmodels."""
    ctrl = df.loc[df["group"] == "control", "retained"]
    treat = df.loc[df["group"] == "treatment", "retained"]
    n_c, n_t = len(ctrl), len(treat)
    s_c, s_t = int(ctrl.sum()), int(treat.sum())

    custom = two_proportion_z_test(s_c, n_c, s_t, n_t)
    count = np.array([[s_c, n_c - s_c], [s_t, n_t - s_t]])
    z_sm, p_sm = proportions_ztest(count[:, 0], count.sum(axis=1))

    ci_c = proportion_confint(s_c, n_c, alpha=alpha, method="wilson")
    ci_t = proportion_confint(s_t, n_t, alpha=alpha, method="wilson")

    interpretation = _interpret(
        p_val=float(p_sm),
        diff=float(custom["diff"]),
        ci_control=ci_c,
        ci_treatment=ci_t,
    )

    return {
        "n_control": n_c,
        "n_treatment": n_t,
        "retained_control": s_c,
        "retained_treatment": s_t,
        "rate_control": custom["p_control"],
        "rate_treatment": custom["p_treatment"],
        "rate_diff_treatment_minus_control": custom["diff"],
        "z_stat_custom": custom["z_stat"],
        "p_value_custom": custom["p_value"],
        "z_stat_statsmodels": float(z_sm),
        "p_value_statsmodels": float(p_sm),
        "ci_control_wilson": [float(ci_c[0]), float(ci_c[1])],
        "ci_treatment_wilson": [float(ci_t[0]), float(ci_t[1])],
        "interpretation": interpretation,
    }


def _interpret(
    p_val: float,
    diff: float,
    ci_control: tuple[float, float],
    ci_treatment: tuple[float, float],
) -> str:
    sig = "statistically significant" if p_val < 0.05 else "not statistically significant"
    direction = "higher" if diff > 0 else "lower"
    return (
        f"The treatment group's retention rate is {abs(diff):.1%} percentage points "
        f"{direction} than control (two-proportion z-test, p={p_val:.4f}, {sig} at α=0.05). "
        f"Control Wilson 95% CI: [{ci_control[0]:.1%}, {ci_control[1]:.1%}]; "
        f"treatment: [{ci_treatment[0]:.1%}, {ci_treatment[1]:.1%}]. "
        "This is a simulated experiment for methodology demonstration only."
    )


def run_ab_analysis(
    reports_dir: Path,
    random_state: int = 42,
) -> dict[str, object]:
    """Power calculation, simulation, analysis, write JSON report."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    p_control = 0.72
    mde_relative = 0.05
    per_arm_n = retention_sample_size(
        p_control=p_control,
        mde_relative=mde_relative,
        alpha=0.05,
        power=0.8,
    )
    # Simulate with slightly smaller true lift to mirror underpowered / noisy runs
    true_lift_pp = 0.025
    sim = simulate_retention_experiment(
        n_control=per_arm_n,
        n_treatment=per_arm_n,
        p_control=p_control,
        lift=true_lift_pp,
        random_state=random_state,
    )
    results = analyze_ab_test(sim)
    payload = {
        "design": {
            "baseline_retention": p_control,
            "target_relative_lift": mde_relative,
            "computed_per_arm_n": per_arm_n,
            "simulated_true_lift_pp": true_lift_pp,
        },
        "results": results,
    }
    out = reports_dir / "ab_test_results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload