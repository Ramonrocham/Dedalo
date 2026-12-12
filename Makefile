PY ?= python
RUNS := bc dagger ppo evolution

.PHONY: setup test smoke train-all report

setup:
	$(PY) -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
	.venv/bin/python -m pip install -e ".[dev]"

test:
	$(PY) -m pytest

smoke:
	@for algo in $(RUNS); do \
		echo "== smoke $$algo =="; \
		$(PY) -m dedalo train --algo $$algo --config configs/smoke.yaml --no-post --tag smoke || exit 1; \
	done

train-all:
	@for algo in $(RUNS); do \
		echo "== treino $$algo =="; \
		$(PY) -m dedalo train --algo $$algo || exit 1; \
	done

report:
	$(PY) -m dedalo list
