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
	$(PY) -m ruff check src tests scripts prototype tools calibration training
	$(PY) -m ruff format --check src scripts

check: lint test

data:
	./scripts/fetch_data.sh

prepare:
	$(PY) scripts/prepare_data.py

preview:
	$(PY) scripts/preview_labels.py

# --- head impact system ----------------------------------------------------------------
.PHONY: runtime runtime-test replay replay-baseline synth ci tags-sheets

runtime:
	cmake -S runtime -B runtime/build -DCMAKE_BUILD_TYPE=Release
	cmake --build runtime/build -j

runtime-test: runtime
	runtime/build/hi_tests

# Replay regression (spec: CI fails if any metric drops vs the last release)
replay:
	$(PY) tools/replay.py

replay-baseline:
	$(PY) tools/replay.py --update-baseline

tags-sheets:
	$(PY) calibration/make_tag_map.py --print-sheets data/tag_sheets --helmets 0-23

ci: lint test runtime-test replay
