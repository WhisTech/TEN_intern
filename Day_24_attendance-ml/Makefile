.PHONY: run install test security docker
run:        ## one command: install + test + run both tasks (60,000 records)
	./run.sh
install:
	python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements-dev.txt
test:
	PYTHONPATH=src python3 -m pytest
security:   ## static security scan + dependency vulnerability audit
	python3 -m bandit -q -r src -ll
	python3 -m pip_audit -r requirements.txt
docker:
	docker build -t attendance-ml-portal . && docker run --rm -v "$$PWD/reports:/app/reports" attendance-ml-portal
