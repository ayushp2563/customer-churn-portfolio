# Project guide

_Author: Ayush Prajapati_

This document complements the [README](../README.md) with module boundaries, execution flow, and talking points for technical interviews.

## Goals

| Track | Question answered | Primary modules |
| --- | --- | --- |
| **Churn ML** | Who is likely to churn? | `data.py`, `preprocess.py`, `train.py`, `metrics.py` |
| **Experimentation** | Did a retention offer improve stay rate? | `ab_test.py`, `metrics.two_proportion_z_test` |

## End-to-end flow (churn)

```mermaid
flowchart LR
  A[Download CSV] --> B[clean_churn_df]
  B --> C[EDA plots]
  B --> D[train/test split]
  D --> E[Stratified 5-fold CV]
  E --> F[Model comparison table]
  F --> G[Bootstrap AUC test top-2]
  F --> H[Fit best model]
  H --> I[Holdout metrics + threshold tune]
  H --> J[ROC + importance plots]
```

1. **`data.py`** — Fetches the IBM CSV, coerces `TotalCharges`, encodes `Churn` as 0/1, drops invalid rows.
2. **`preprocess.py`** — Builds a reusable `ColumnTransformer` (numeric vs categorical) inside a `Pipeline`.
3. **`train.py`** — Compares three classifiers with out-of-fold probabilities, picks the best by CV ROC-AUC, reports holdout performance.
4. **`metrics.py`** — Shared utilities: classification dict, bootstrap AUC CI, paired bootstrap for ΔAUC, F1 threshold search.

### Design choices (be ready to explain)

- **Pipeline + ColumnTransformer** — Preprocessing is fit only on training folds (via `cross_val_predict` / `Pipeline`), reducing leakage.
- **Class weights** — Logistic regression and random forest use balanced weights because churn is the minority class (~27%).
- **Threshold tuning** — Default 0.5 is not optimal for imbalanced costs; F1-max threshold on train is a simple, interpretable rule.
- **Significance between models** — Paired bootstrap on OOF predictions; if p is large, prefer the simpler model unless business needs differ.

## A/B test flow

1. **`retention_sample_size`** — Normal-approximation power calc (per-arm *n* for a target relative lift).
2. **`simulate_retention_experiment`** — Binomial draws for control vs treatment (demonstration only).
3. **`analyze_ab_test`** — `statsmodels` z-test, Wilson CIs, plain-language interpretation.

Real experiments would add: randomized assignment logging, exposure checks, sequential testing policy, and pre-registered metrics.

## CLI map

| Command | Action |
| --- | --- |
| `download` | Save CSV under `data/` |
| `eda` | Write PNGs to `reports/` |
| `train` | CV table, JSON results, ROC/importance plots |
| `ab-test` | Power design + simulated analysis JSON |
| `all` | Runs the full sequence (`--seed` for reproducibility) |

## Reproducing published results

```bash
python -m churn_portfolio.cli all --seed 42
```

Artifacts: `reports/model_results.json`, `reports/cv_model_comparison.csv`, `reports/ab_test_results.json`, and PNG figures.

## Tests

| File | What it guards |
| --- | --- |
| `test_data.py` | Cleaning logic and feature/target split |
| `test_metrics.py` | Metric math and bootstrap/threshold helpers |
| `test_ab_test.py` | Sample size sanity and analysis schema |

Run: `pytest -q tests/`