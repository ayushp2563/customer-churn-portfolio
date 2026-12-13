# Customer Churn Prediction and A/B Test Analysis (simulated A/B test)

Portfolio-style Python project for junior **Data Scientist / ML Developer** interviews: supervised churn modeling on public Telco data, plus a separate simulated retention-offer **A/B test** with power analysis and inference.

Personal project built with AI coding tools (Cursor); I reviewed and tested the code and results myself.

**Repository:** https://github.com/ayushp2563/customer-churn-portfolio

This is an **educational** codebase—not a production deployment. Metrics below come from running the pipeline locally (`seed=42`).

## Problem

1. **Churn modeling** — Given customer demographics, contract, and service usage, estimate probability of churn to support prioritization for retention outreach.
2. **Experiment analysis** — For a hypothetical discount/retention offer, estimate required sample size, run a two-arm experiment (simulated), and test whether retention improved.

## Data

| Item | Detail |
| --- | --- |
| Dataset | IBM Telco Customer Churn |
| Source | [telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) |
| CSV | `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv` |
| License | Apache 2.0 (see `data/DATA_SOURCE.md`) |

After cleaning (drop rows with invalid `TotalCharges`, binary `Churn`), **7,032** customers remain (~26.6% churn rate).

## Approach

### Churn pipeline (`src/churn_portfolio/`)

- **EDA** — Class balance, tenure/charges by churn, contract type, correlations (`reports/*.png`).
- **Preprocessing** — `sklearn.pipeline.Pipeline` + `ColumnTransformer`: median imputation + scaling for numerics; most-frequent imputation + one-hot for categoricals.
- **Models** — Logistic regression (balanced), random forest, gradient boosting.
- **Evaluation** — Stratified **5-fold CV** on the training split (80%); **20% holdout** for final metrics. Report ROC-AUC, precision/recall/F1 at 0.5 threshold; **bootstrap 95% CIs** for AUC; **paired bootstrap** significance test between the top two CV models; **F1 threshold tuning** on train; **feature importances** (Gini or permutation).

### Simulated retention A/B module (`ab_test.py`)

- Normal-approximation **power / sample-size** per arm for a two-proportion test.
- **Simulated** control vs treatment retention (`numpy` RNG, fixed seed).
- **statsmodels** `proportions_ztest` + Wilson CIs; short automated interpretation.

## Results (actual run, `seed=42`)

### Cross-validated model comparison (train set, OOF predictions)

| Model | ROC-AUC | 95% CI (AUC) | Precision | Recall | F1 |
| --- | ---: | --- | ---: | ---: | ---: |
| Gradient boosting | **0.847** | [0.837, 0.857] | 0.656 | 0.518 | 0.579 |
| Logistic regression | 0.846 | [0.836, 0.856] | 0.522 | 0.803 | 0.632 |
| Random forest | 0.825 | [0.814, 0.836] | 0.641 | 0.493 | 0.557 |

**Top-two comparison (gradient boosting vs logistic regression):** AUC difference = **+0.0014** (95% bootstrap CI [−0.0026, 0.0055], **p = 0.488**). Differences are small; we select gradient boosting by CV AUC for holdout reporting.

### Holdout test set (gradient boosting)

| Metric | @ threshold 0.5 | @ tuned threshold (0.30) |
| --- | ---: | ---: |
| ROC-AUC | 0.839 (95% CI [0.817, 0.859]) | 0.839 |
| Precision | 0.643 | 0.515 |
| Recall | 0.529 | 0.759 |
| F1 | 0.581 | **0.614** |

Lowering the threshold trades precision for recall—reasonable if outreach cost is low relative to missing churners.

### Simulated retention A/B test

| Design | Value |
| --- | --- |
| Baseline retention | 72% |
| Target relative lift (MDE) | +5% |
| **Computed n per arm** | **2,341** |
| Simulated true lift | +2.5 pp |

**Observed:** control **71.1%** vs treatment **75.0%** (+3.8 pp); two-proportion z-test **p = 0.003** (significant at α = 0.05). See `reports/ab_test_results.json` for CIs.

### Charts

Generated under `reports/`. EDA charts and the feature-importance chart use Seaborn:

- `churn_balance.png`, `tenure_by_churn.png`, `monthly_charges_by_churn.png`, `churn_by_contract.png`
- `roc_curve_gradient_boosting.png`, `feature_importance_gradient_boosting.png`

## Documentation

- [Project guide](docs/PROJECT_GUIDE.md) — Module map, pipelines, interview talking points
- [Data source & license](data/DATA_SOURCE.md)
- [Contributing](CONTRIBUTING.md)

## Project layout

```
data/                 # Downloaded CSV + DATA_SOURCE.md
docs/                 # Extended documentation
reports/              # Figures and JSON summaries (gitignored artifacts)
src/churn_portfolio/  # Importable modules (data, eda, preprocess, train, metrics, ab_test, cli)
tests/                # pytest unit tests
.github/workflows/    # project-level GitHub Actions CI running pytest
Makefile              # Convenience targets
```

## Run on Linux

Requires Python **3.10+**.

```bash
git clone https://github.com/ayushp2563/customer-churn-portfolio.git
cd customer-churn-portfolio
python3 -m venv .venv          # if needed: sudo apt install python3-venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"

# Full pipeline: download → EDA → train → simulated A/B
python -m churn_portfolio.cli all --seed 42

# Or individually
make download
make eda
make train
make ab-test

pytest -q tests/
```

Without a venv: `pip install -e ".[dev]"` and use `python3 -m churn_portfolio.cli ...`.

## Tests

8 pytest tests cover data cleaning, metrics/bootstrap helpers, and simulated A/B utilities, with project-level GitHub Actions CI running pytest.

## Limitations (honest scope for interviews)

- **Public sample data** — Not representative of any real carrier; no PII handling or drift monitoring.
- **No hyperparameter search** — Fixed sensible defaults; CV compares families, not tuned grids.
- **Threshold tuning on train** — Simple F1 grid; no nested CV for threshold (would be a next step).
- **A/B data is simulated** — Illustrates power and inference; real experiments need assignment randomization, SRM checks, and multiple-testing discipline.
- **No API or batch scoring** — Batch CLI only; suitable for portfolio discussion, not deployment.

## Author

**Ayush Prajapati**

## License

Project code: MIT — Copyright (c) 2026 Ayush Prajapati (see `LICENSE`). Churn dataset: Apache 2.0 per IBM repository.