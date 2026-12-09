.PHONY: install download eda train ab-test all test lint clean

PYTHON ?= python3
VENV ?= .venv
PIP = $(VENV)/bin/pip
PY = $(VENV)/bin/python

install:
	@$(PYTHON) -m venv $(VENV) || (echo "Install python3-venv (e.g. apt install python3-venv) or: pip install -e \".[dev]\""; exit 1)
	$(PIP) install -U pip
	$(PIP) install -e ".[dev]"

download:
	$(PY) -m churn_portfolio.cli download

eda: download
	$(PY) -m churn_portfolio.cli eda

train: download
	$(PY) -m churn_portfolio.cli train

ab-test:
	$(PY) -m churn_portfolio.cli ab-test

all:
	$(PY) -m churn_portfolio.cli all

test:
	$(PY) -m pytest -q tests/

clean:
	rm -rf .pytest_cache .venv reports/*.png reports/*.json reports/*.csv