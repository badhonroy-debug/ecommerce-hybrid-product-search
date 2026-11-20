# Recipes are single `uv run` lines so they work whether GNU make uses sh or cmd (Windows).
.PHONY: lint test test-model test-live format

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

test:
	uv run pytest

# Real fastembed models (downloads into FASTEMBED_CACHE_PATH on first run).
test-model:
	uv run pytest -m model

# Real Cohere API calls (needs COHERE_API_KEY; hard budget of 20 calls).
test-live:
	uv run pytest -m live

format:
	uv run ruff format .
	uv run ruff check --fix .
