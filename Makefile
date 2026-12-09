# Targets run through `uv`, so they work the same locally and in CI.
# Only the Postgres settings are read from .env: the compose file's EMBEDDER/LLM settings
# must not silently change what `make eval` measures.
POSTGRES_PASSWORD ?= $(shell sed -n 's/^POSTGRES_PASSWORD=//p' .env 2>/dev/null)
POSTGRES_PORT ?= $(shell sed -n 's/^POSTGRES_PORT=//p' .env 2>/dev/null)

EMBEDDER ?= mock
export EMBEDDER

.DEFAULT_GOAL := help
.PHONY: help setup ingest test test-pg lint eval calibrate demo serve up down

help: ## List targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-10s %s\n", $$1, $$2}'

setup: ## Install everything, including the fastembed and litellm extras
	uv sync --all-extras

ingest: ## Index data/corpus into SQLite (.data/ghr.sqlite) or DATABASE_URL
	uv run ghr ingest

test: ## Unit + contract tests (Postgres cases skip without GHR_TEST_DATABASE_URL)
	uv run pytest

test-pg: ## Run the store contract suite against a ghr_test database in the compose Postgres
	docker compose up -d --wait postgres
	docker compose exec -T postgres sh -c 'psql -U ghr -d ghr -tc "SELECT 1 FROM pg_database WHERE datname = '"'"'ghr_test'"'"'" | grep -q 1 || createdb -U ghr ghr_test'
	GHR_TEST_DATABASE_URL="postgresql://ghr:$(POSTGRES_PASSWORD)@127.0.0.1:$(or $(POSTGRES_PORT),5433)/ghr_test" uv run pytest -m postgres

lint: ## ruff (lint + format check) and mypy --strict
	uv run ruff check src tests
	uv run ruff format --check src tests
	uv run mypy

eval: ## Golden-set benchmark for EMBEDDER (mock|fastembed); fails on gate regressions
	uv run ghr eval --gates evals/gates.json

calibrate: ## Sweep abstention thresholds on the calibration set for EMBEDDER
	uv run ghr calibrate

demo: ## Ingest the sample corpus in memory and run showcase questions
	uv run ghr demo

serve: ## Run the API locally on 127.0.0.1:8000
	uv run ghr serve

up: ## Start Postgres, Phoenix and the API with Docker Compose
	docker compose up -d --build --wait

down: ## Stop the Compose stack
	docker compose down
