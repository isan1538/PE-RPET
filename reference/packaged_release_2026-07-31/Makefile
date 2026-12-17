.PHONY: install dev test compile clean

install:
	python -m pip install -e .

dev:
	python -m pip install -e ".[dev]"

test:
	pytest

compile:
	python -m compileall -q src tests

clean:
	rm -rf build dist .pytest_cache .ruff_cache src/*.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
