# Day 27 - Task 1: Scikit-Learn Regression (Personal Finance Tracker)

Trains a **simple linear regression** to predict housing prices and reports **MSE** (plus RMSE, MAE, R2) against a naive mean-predictor baseline. In the Finance Tracker this powers a "what might a home cost" estimate used in long-term budget planning.

**New today:** handles **75,000 records** and records how long every step takes.

---

## Quick start (one command)

| OS | Command |
|---|---|
| Windows | `run.bat` |
| Linux / macOS | `./run.sh` |
| Any (with make) | `make run` |
| Docker | `docker build -t fintrack-reg . && docker run --rm fintrack-reg` |
| Manual | `pip install -r requirements.txt` then `python run.py` |

Default run = 75,000 synthetic records, no downloads needed. Needs Python 3.9+.

Example output (numbers will differ on your machine):
```
Records: 75000
Test MSE: ~25 | RMSE: ~5 | R2: ~0.99
Total time: <x> s  (fit: <x> s)
Results saved in: outputs/run_20261213_101500_123456
```

## Options

```
python run.py --n-records 10000          # change record count
python run.py --input my_houses.csv      # use your own CSV
python run.py --seed 7 --output-dir out  # reproducibility / location
python run.py --config my_settings.json  # custom settings file
```

## Input CSV format (only if you use `--input`)

Required columns (any order, extra columns ignored):
`area_sqft, bedrooms, bathrooms, age_years, distance_center_km, price_lakh`

Validation rejects: empty file, missing columns, fewer than `min_records` rows, more than `max_records`, NaN/blank/non-numeric/infinite values, out-of-range values (e.g. area 0, negative price), constant target, wrong extension, files over `max_input_mb`.

## Settings (kept outside the code)

Edit `config/settings.json`, or override with env vars `FINTRACK_REG_<NAME>`, or CLI flags. Priority: **CLI > env > file > defaults**.

| Setting | Default | Meaning |
|---|---|---|
| n_records | 75000 | Synthetic rows to generate |
| seed | 42 | Random seed (reproducible) |
| test_size | 0.2 | Fraction held out for testing |
| min_records / max_records | 50 / 1,000,000 | Allowed dataset size |
| max_input_mb | 200 | Max CSV size |
| output_dir | outputs | Where run folders go |
| log_level | INFO | DEBUG/INFO/WARNING/ERROR |

Example: `FINTRACK_REG_N_RECORDS=5000 python run.py`

## Outputs - never overwritten

Every run creates a **new** folder `outputs/run_<timestamp>/` containing:
- `metrics.json` - all metrics, coefficients, timings
- `report.md` - human-readable summary table
- `model.joblib` - trained pipeline

Old runs are never touched or replaced.

## Timings at 75,000 records

The program measures each step and prints/saves it (`generate, validate, split, fit, predict, evaluate, total`). To get your numbers:

```
python run.py                       # see "Total time" + metrics.json
pytest -m slow -s                   # 75k scale test also prints timings
```

Paste your results here after running:

| Step | Seconds (your machine) |
|---|---|
| generate | |
| validate | |
| split | |
| fit | |
| predict | |
| evaluate | |
| **total** | |

> Why it's fast: no row-by-row Python loops, only vectorised NumPy/pandas, and closed-form least squares.

## Tests

```
pip install -r requirements-dev.txt
pytest                      # fast tests (config, validation, edge cases, model, CLI)
pytest -m slow -s           # 75,000-record scale test
pytest -m "slow or not slow"  # everything
```

Edge cases covered: empty data, missing columns, too few/many rows, NaN, text in numeric columns, inf, negative/zero values, constant target, bad/missing/oversized/empty CSV, bad config, unknown config keys, bad env values, output path is a file, repeated runs not overwriting, determinism with seed.

## Tests on every push

`.github/workflows/tests.yml` (in the zip root) runs the tests, the 75k scale test, and the security scan on every push and pull request.
*If you push this task as its own repo:* copy that file to `.github/workflows/` in the repo and delete the `working-directory` lines / matrix.

## Security

See `SECURITY.md`. Run `make security` (or `sh scripts/security_check.sh`) for bandit + pip-audit.

## Docs

- `DESIGN.md` - architecture and why
- `TRADEOFFS.md` - what we chose and gave up
- `SECURITY.md` - checklist and known risks

## Project layout

```
task1_regression/
  run.py  run.sh  run.bat  Makefile  Dockerfile
  config/settings.json
  fintrack_reg/   (config, data, model, pipeline, outputs, timing, cli, errors)
  tests/
  scripts/security_check.sh
  README.md  DESIGN.md  TRADEOFFS.md  SECURITY.md
```

## Exit codes / troubleshooting

| Code | Meaning |
|---|---|
| 0 | Success |
| 2 | Expected problem (bad config, bad data, bad path) - message shown, no traceback |
| 1 | Unexpected error - full traceback printed |

- `ModuleNotFoundError: sklearn` -> run `pip install -r requirements.txt`.
- `python` not found on Linux -> use `python3`.
- Memory is fine at 75k rows (a few MB); the 1,000,000-row cap protects against accidents.
