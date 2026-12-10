#!/usr/bin/env bash
# ONE COMMAND:  ./run.sh            -> install, test, run both tasks on 60,000 records, print timings
# Options:      SKIP_TESTS=1 ./run.sh      extra args go to the app, e.g. ./run.sh --synthetic --stub
set -euo pipefail
cd "$(dirname "$0")"

python3 -m venv .venv
# shellcheck disable=SC1091
. .venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet -r requirements-dev.txt

if [ -f .env ]; then set -a; . ./.env; set +a; fi
export PYTHONPATH="$PWD/src"

if [ "${SKIP_TESTS:-0}" != "1" ]; then python -m pytest; fi
python -m portal all "$@"
