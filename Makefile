.PHONY: setup setup-all test lint benchmark benchmark-all dashboard check-original check

PYTHON := .venv/bin/python
PIP := .venv/bin/pip
PYTHON_BOOTSTRAP ?= python3

setup: .venv/bin/python
	$(PIP) install -e ".[app,dev]"

setup-all: .venv/bin/python
	$(PIP) install -e ".[all,dev]"

.venv/bin/python:
	$(PYTHON_BOOTSTRAP) -m venv .venv

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .

benchmark:
	$(PYTHON) -m github_forecasting.benchmark --models seasonal-naive sarimax

benchmark-all:
	$(PYTHON) -m github_forecasting.benchmark --models seasonal-naive sarimax prophet lstm

dashboard:
	$(PYTHON) -m streamlit run app.py

check-original:
	$(PYTHON) scripts/check_original_sources.py

check: lint test benchmark check-original
