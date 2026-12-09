.PHONY: help install lint format typecheck test coverage benchmark clean

help:
	@echo "install     install the package with dev + viz extras"
	@echo "lint        ruff check"
	@echo "format      ruff format + ruff check --fix"
	@echo "typecheck   mypy src/csicodec"
	@echo "test        pytest -q"
	@echo "coverage    pytest with coverage report"
	@echo "benchmark   regenerate BENCHMARK.md + artifacts"
	@echo "clean       remove build/test artifacts"

install:
	python -m pip install -e ".[dev,viz]"

lint:
	ruff check src tests examples contrib

format:
	ruff format src tests examples contrib
	ruff check --fix src tests examples contrib

typecheck:
	mypy src/csicodec

test:
	pytest -q

coverage:
	pytest -q --cov=csicodec --cov-report=term-missing

benchmark:
	csicodec benchmark --n-train 512 --n-val 64 --n-test 32 --train-epochs 20 --write-markdown

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov artifacts
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
