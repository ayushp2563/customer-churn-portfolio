"""Exploratory data analysis charts saved to ``reports/``."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def run_eda(df: pd.DataFrame, output_dir: Path) -> None:
    """Generate and save EDA figures for the churn dataset."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="talk")

    churn_rate = df["Churn"].mean()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x="Churn", ax=ax)
    ax.set_title(f"Churn class balance (churn rate = {churn_rate:.1%})")
    fig.tight_layout()
    fig.savefig(output_dir / "churn_balance.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(data=df, x="tenure", hue="Churn", bins=30, multiple="stack", ax=ax)
    ax.set_title("Tenure distribution by churn")
    fig.tight_layout()
    fig.savefig(output_dir / "tenure_by_churn.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="Churn", y="MonthlyCharges", ax=ax)
    ax.set_title("Monthly charges by churn")
    fig.tight_layout()
    fig.savefig(output_dir / "monthly_charges_by_churn.png", dpi=150)
    plt.close(fig)

    contract = (
        df.groupby("Contract", as_index=False)["Churn"].mean().sort_values("Churn", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=contract, x="Contract", y="Churn", ax=ax)
    ax.set_ylabel("Churn rate")
    ax.set_title("Churn rate by contract type")
    fig.tight_layout()
    fig.savefig(output_dir / "churn_by_contract.png", dpi=150)
    plt.close(fig)

    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] >= 2:
        corr = numeric.corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
        ax.set_title("Numeric feature correlation")
        fig.tight_layout()
        fig.savefig(output_dir / "numeric_correlation.png", dpi=150)
        plt.close(fig)