.PHONY: install dev test lint typecheck format train clean

install:
	python -m pip install --upgrade pip
	python -m pip install -e .

dev:
	python -m pip install --upgrade pip
	python -m pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check .

typecheck:
	mypy src tests

format:
	ruff format .
	ruff check . --fix

train:
	finance-ai train --config config/default.toml

clean:
	python -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['artifacts', 'reports', '.pytest_cache', '.ruff_cache', '.mypy_cache']]"

