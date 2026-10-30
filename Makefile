PY := .venv/bin/python

.PHONY: install install-gpu test lint check data prepare preview

install:
	uv venv --allow-existing --python 3.11 .venv
	uv pip install --python $(PY) -e ".[dev]"

# Blackwell (sm_120) needs CUDA >= 12.8 wheels; stock PyPI torch fails with
# "no kernel image is available for execution on the device".
install-gpu: install
	uv pip install --python $(PY) torch torchvision --index-url https://download.pytorch.org/whl/cu128
	uv pip install --python $(PY) -e ".[dev,train]"
	$(PY) -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"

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
