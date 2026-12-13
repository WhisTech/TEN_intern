#!/usr/bin/env sh
# Static security scan + dependency vulnerability audit.
set -eu
cd "$(dirname "$0")/.."
PY=python; [ -x .venv/bin/python ] && PY=.venv/bin/python
$PY -m bandit -r fintrack_sent -ll
$PY -m pip_audit -r requirements.txt
