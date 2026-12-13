# Day 27 - Personal Finance Tracker ML (two tasks)

| Folder | Task | Start here |
|---|---|---|
| `task1_regression/` | Scikit-Learn linear regression, housing price, MSE | `task1_regression/README.md` |
| `task2_sentiment/` | SVM / Decision Tree text sentiment classification | `task2_sentiment/README.md` |

Each task is fully independent (own code, config, tests, docs). Neither overwrites the other, and neither overwrites its own earlier outputs.

## Run each in one command

```
cd task1_regression && run.bat        # Windows   (Linux/macOS: ./run.sh)
cd task2_sentiment  && run.bat
```

Both default to **75,000 records** and print timings.

## Checklist coverage

| Requirement | Where |
|---|---|
| README | each task's `README.md` |
| Input checks | `data.py` + `config.py` |
| Tests + edge-case tests | `tests/` |
| Error handling | `errors.py`, `cli.py` (exit codes 0/1/2) |
| Settings outside code | `config/settings.json`, env vars, CLI flags |
| Tests on every push | `.github/workflows/tests.yml` |
| Timings | `timing.py` -> console, `metrics.json`, `report.md` |
| Production-ready one-command run | `run.bat` / `run.sh` / `make run` / Docker |
| Security check | `SECURITY.md`, `scripts/security_check.sh` |
| Design notes / trade-offs | `DESIGN.md`, `TRADEOFFS.md` |
| 75,000 records | default `n_records`, `tests/test_scale.py` |

## Note

This code was written but **not executed** on my side, as you asked. Run `pytest` in each folder first. If anything fails, send me the error and I'll fix it.
