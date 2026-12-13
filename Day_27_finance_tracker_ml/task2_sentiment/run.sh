#!/usr/bin/env sh
# One-command run (Linux/macOS): ./run.sh   (extra args are passed through)
set -eu
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install --quiet -r requirements.txt
.venv/bin/python run.py "$@"
