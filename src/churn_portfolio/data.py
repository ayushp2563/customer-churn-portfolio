"""Load and clean the IBM Telco Customer Churn dataset."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

DEFAULT_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATA_SOURCE_DOC = """
Dataset: IBM Telco Customer Churn
Source: https://github.com/IBM/telco-customer-churn-on-icp4d
Direct CSV: {url}
License: Apache License 2.0 (see repository LICENSE file)
Citation: IBM sample dataset distributed for analytics education; not production Telco data.
""".strip()


def download_churn_csv(
    dest: Path,
    url: str = DEFAULT_URL,
) -> Path:
    """Download the public IBM Telco churn CSV to ``dest``."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    with urllib.request.urlopen(url, timeout=120) as response:
        dest.write_bytes(response.read())
    return dest


def clean_churn_df(raw: pd.DataFrame) -> pd.DataFrame:
    """Standardize dtypes and target for modeling."""
    df = raw.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df


def load_churn_data(csv_path: Path) -> pd.DataFrame:
    """Read CSV and return cleaned dataframe."""
    raw = pd.read_csv(csv_path)
    return clean_churn_df(raw)


def feature_target_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return features X and binary target y (1 = churn)."""
    drop_cols = ["customerID", "Churn"]
    X = df.drop(columns=drop_cols)
    y = df["Churn"]
    return X, y