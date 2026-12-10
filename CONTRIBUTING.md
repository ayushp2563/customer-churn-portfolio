# Contributing

Thanks for your interest. This is a small portfolio repo; contributions are welcome but optional.

## Development setup

```bash
git clone https://github.com/ayushp2563/customer-churn-portfolio.git
cd customer-churn-portfolio
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q tests/
```

## Pull requests

1. Branch from `main`.
2. Keep changes focused; match existing style in `src/churn_portfolio/`.
3. Add or update tests for behavior changes.
4. Ensure `pytest` and the GitHub Actions workflow would pass.

## Data

Do not commit `data/Telco-Customer-Churn.csv` (gitignored). Use `python -m churn_portfolio.cli download` or document any alternate source in `data/DATA_SOURCE.md`.