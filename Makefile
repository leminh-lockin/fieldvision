PY := .venv/bin/python

.PHONY: install test lint check data prepare preview

install:
	uv venv --allow-existing --python 3.11 .venv
	uv pip install --python $(PY) -e ".[dev]"

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests scripts
	$(PY) -m ruff format --check src tests scripts

check: lint test

data:
	./scripts/fetch_data.sh

prepare:
	$(PY) scripts/prepare_data.py

preview:
	$(PY) scripts/preview_labels.py
