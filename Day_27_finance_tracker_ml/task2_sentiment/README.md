# Day 27 - Task 2: Sentiment Classification with SVM / Decision Tree (Personal Finance Tracker)

Classifies the free-text **note on a transaction** ("refund pending at zomato", "great cashback") as `negative`, `neutral` or `positive`, using **TF-IDF + Linear SVM** and/or a **Decision Tree**. In the Finance Tracker this highlights merchants/expenses that left users unhappy.

**New today:** handles **75,000 records** and records how long every step takes (per model).

---

## Quick start (one command)

| OS | Command |
|---|---|
| Windows | `run.bat` |
| Linux / macOS | `./run.sh` |
| Any (with make) | `make run` |
| Docker | `docker build -t fintrack-sent . && docker run --rm fintrack-sent` |
| Manual | `pip install -r requirements.txt` then `python run.py` |

Default run = 75,000 synthetic notes, both models, no downloads. Needs Python 3.9+.

Example output (numbers will differ on your machine):
```
Records: 75000
[svm] accuracy=0.9x macro_f1=0.9x fit=<x>s predict=<x>s
[tree] accuracy=0.9x macro_f1=0.9x fit=<x>s predict=<x>s
Total time: <x> s
Results saved in: outputs/run_20261213_101500_123456
```

## Options

```
python run.py --model svm                # svm | tree | both (default both)
python run.py --n-records 10000          # change record count
python run.py --input my_notes.csv       # use your own CSV
python run.py --seed 7 --output-dir out
python run.py --config my_settings.json
```

## Input CSV format (only if you use `--input`)

Two columns: `text,label`. Labels (case-insensitive): `negative`, `neutral`, `positive`.

```
text,label
refund pending at zomato,negative
monthly payment for rent,neutral
great cashback on amazon order,positive
```

Validation rejects: empty file, missing columns, too few/many rows, blank/NaN/non-string text, text longer than `max_text_chars` (default 1000), unknown labels, any class with fewer than `min_per_class` examples, wrong extension, files over `max_input_mb`.

## Settings (kept outside the code)

Edit `config/settings.json`, or override with env vars `FINTRACK_SENT_<NAME>`, or CLI flags. Priority: **CLI > env > file > defaults**.

| Setting | Default | Meaning |
|---|---|---|
| n_records | 75000 | Synthetic rows to generate |
| model | both | `svm`, `tree` or `both` |
| seed | 42 | Random seed |
| test_size | 0.2 | Held-out fraction (stratified) |
| tfidf_max_features | 20000 | SVM vocabulary size |
| svm_c | 1.0 | SVM regularisation strength |
| tree_max_features / tree_max_depth / tree_min_samples_leaf | 3000 / 30 / 5 | Tree size limits |
| label_noise | 0.03 | Fraction of synthetic labels flipped (keeps scores realistic) |
| min_records / max_records | 50 / 1,000,000 | Allowed dataset size |
| max_text_chars / min_per_class / max_input_mb | 1000 / 5 / 200 | Input safety limits |
| output_dir / log_level | outputs / INFO | Where results go / verbosity |

Example: `FINTRACK_SENT_MODEL=svm python run.py`

## Outputs - never overwritten

Every run creates a **new** folder `outputs/run_<timestamp>/`:
- `metrics.json` - accuracy, macro-F1, per-class report, confusion matrix, timings
- `report.md` - summary table comparing models
- `model_svm.joblib`, `model_tree.joblib` - trained pipelines (only for the models you ran)

Old runs are never touched or replaced.

## Timings at 75,000 records

Recorded per step: `generate, validate, split, svm_fit, svm_predict, svm_evaluate, tree_fit, tree_predict, tree_evaluate, total`. To get your numbers:

```
python run.py                 # prints per-model fit/predict + total; full list in metrics.json
pytest -m slow -s             # 75k scale test also prints timings
```

Paste your results here after running:

| Step | Seconds (your machine) |
|---|---|
| generate | |
| validate | |
| svm_fit | |
| svm_predict | |
| tree_fit | |
| tree_predict | |
| **total** | |

> Expect the decision tree to be the slowest step; use `--model svm` for fastest runs. Tree cost is capped by `tree_max_depth` and `tree_max_features`.

## Tests

```
pip install -r requirements-dev.txt
pytest                        # fast tests
pytest -m slow -s             # 75,000-record scale test
pytest -m "slow or not slow"  # everything
```

Edge cases covered: empty data, missing columns, too few/many rows, NaN/blank/whitespace/non-string/over-long text, unicode & emoji text, unknown/NaN labels, upper-case labels, missing or too-rare classes, bad/missing/empty/oversized CSV, blank cells in CSV, bad config / unknown keys / bad env values, unknown model name, single-model run, repeated runs not overwriting, output path is a file, determinism with seed.

## Tests on every push

`.github/workflows/tests.yml` (in the zip root) runs tests, the 75k scale test and the security scan on every push and pull request.
*If you push this task as its own repo:* copy that file to `.github/workflows/` in the repo and remove the matrix / `working-directory` lines.

## Security

See `SECURITY.md`. Run `make security` (or `sh scripts/security_check.sh`) for bandit + pip-audit.

## Docs

- `DESIGN.md` - architecture and why
- `TRADEOFFS.md` - what we chose and gave up
- `SECURITY.md` - checklist and known risks

## Important honesty note

The built-in data is **synthetic** with a small vocabulary, so its accuracy is higher than you would see on real, messy notes. Use `--input` with real labelled notes for real conclusions.

## Project layout

```
task2_sentiment/
  run.py  run.sh  run.bat  Makefile  Dockerfile
  config/settings.json
  fintrack_sent/  (config, data, model, pipeline, outputs, timing, cli, errors)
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

- `dual="auto"` error -> upgrade scikit-learn (`pip install -U "scikit-learn>=1.3"`).
- `python` not found on Linux -> use `python3`.
- Too slow? Run `--model svm` or lower `--n-records`.
