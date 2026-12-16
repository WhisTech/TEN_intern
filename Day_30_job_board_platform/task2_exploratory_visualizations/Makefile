.PHONY: run test security all

run:
	python3 -m src.main

test:
	python3 -m unittest discover -s tests -v

security:
	python3 scripts/security_check.py

all: security test run
