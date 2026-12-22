.PHONY: install test lint format-check pipeline dashboard

install:
	uv sync --dev

test:
	uv run pytest -q --cov=src/nepal_earthquake --cov-report=term-missing

lint:
	uv run ruff check src tests

format-check:
	uv run ruff format --check src tests

pipeline:
	uv run nepal-earthquake --data-dir data --district-id 4

dashboard:
	uv run streamlit run dashboard.py
