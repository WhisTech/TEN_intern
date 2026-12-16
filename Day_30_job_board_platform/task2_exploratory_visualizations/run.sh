#!/usr/bin/env bash
set -euo pipefail
python3 scripts/security_check.py
python3 -m unittest discover -s tests -v
python3 -m src.main
