.PHONY: install test lint fmt typecheck cov samples eval demo up down clean
PY ?= python

install:
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .

test:
	$(PY) -m pytest -m "not heavy and not gpu"

cov:
	$(PY) -m pytest -m "not heavy and not gpu" --cov --cov-report=term-missing

lint:
	ruff check . && ruff format --check .

fmt:
	ruff check --fix . && ruff format .

typecheck:
	mypy src

samples:
	$(PY) scripts/make_samples.py --help

eval:
	$(PY) -m eval.run_all --fast

demo:
	$(PY) scripts/demo_p7.py

up:
	docker compose up -d --build

down:
	docker compose down

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
