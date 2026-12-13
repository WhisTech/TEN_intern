.PHONY: run install test test-all security
install:
	python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
run: install
	.venv/bin/python run.py
test:
	.venv/bin/python -m pytest
test-all:
	.venv/bin/python -m pytest -m "slow or not slow"
security:
	sh scripts/security_check.sh
