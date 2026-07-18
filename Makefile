.DEFAULT_GOAL := help
.PHONY: help install lint format test test-cov ingest benchmark docker-up docker-down clean

PYTHON ?= python
PKG := herald
SRC := herald mcp_servers

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Install package with dev + eval extras and pre-commit hooks
	$(PYTHON) -m pip install -e ".[dev,eval]"
	$(PYTHON) -m spacy download en_core_web_sm
	pre-commit install

lint:  ## Run ruff (lint) and mypy (types)
	ruff check $(SRC) tests
	ruff format --check $(SRC) tests
	mypy $(SRC)

format:  ## Auto-format and auto-fix
	ruff format $(SRC) tests
	ruff check --fix $(SRC) tests

test:  ## Run the test suite
	pytest

test-cov:  ## Run tests with coverage gate (fails under 75%)
	pytest --cov=$(PKG) --cov-report=term-missing --cov-report=xml --cov-fail-under=75

ingest:  ## Ingest a company: make ingest TICKER=AAPL YEARS="2021 2022 2023"
	$(PYTHON) -m herald.cli ingest --ticker $(TICKER) --years "$(YEARS)"

benchmark:  ## Run the 200-question benchmark
	$(PYTHON) -m herald.cli benchmark --tiers all

docker-up:  ## Start the full stack (api, chromadb, redis, grafana, prometheus)
	docker compose up -d --build

docker-down:  ## Stop the stack
	docker compose down

clean:  ## Remove caches and build artifacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage coverage.xml build dist
	find . -type d -name __pycache__ -exec rm -rf {} +
