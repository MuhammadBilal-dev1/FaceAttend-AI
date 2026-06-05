# FaceAttend — common developer tasks.
# Uses the project virtualenv at .venv if present, else the system python.

PYTHON ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)
PIP ?= $(PYTHON) -m pip

.DEFAULT_GOAL := help
.PHONY: help venv install test test-cov verify train capture run clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

venv: ## Create the .venv virtual environment
	python3 -m venv .venv

install: ## Install pinned dependencies into the active environment
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

test: ## Run the test suite with coverage (>=80% required)
	$(PYTHON) -m pytest tests/ -v --cov=src --cov-report=term-missing --cov-fail-under=80

test-cov: ## Run tests and write an HTML coverage report to htmlcov/
	$(PYTHON) -m pytest tests/ --cov=src --cov-report=html --cov-report=term-missing

verify: ## Run the self-verification tool
	$(PYTHON) scripts/verify.py

train: ## Train the recogniser from data/raw_faces
	$(PYTHON) -m scripts.train

capture: ## Capture faces for a student:  make capture ID=CS-2026-001
	$(PYTHON) -m scripts.capture $(ID)

run: ## Start the FaceAttend web app
	$(PYTHON) main.py

clean: ## Remove caches and coverage artefacts
	rm -rf .pytest_cache htmlcov .coverage coverage.xml
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
