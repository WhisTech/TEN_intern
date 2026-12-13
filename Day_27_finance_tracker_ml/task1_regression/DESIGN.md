# Design notes - Task 1 (Regression)

## Flow
`cli.py` -> `config.py` (settings) -> `pipeline.py` -> `data.py` (generate/load + validate) -> `model.py` (train/evaluate) -> `outputs.py` (new run folder).

## Decisions
- **Pipeline(StandardScaler, LinearRegression):** scaling makes coefficients comparable ("which feature matters most"). It does not change predictions for plain linear regression.
- **Mean baseline (DummyRegressor):** an MSE number means nothing alone. The report shows how much better we are than guessing the average.
- **Validation before training:** every failure mode raises `DataValidationError` with a clear message, never a raw stack trace.
- **Settings outside the code:** `config/settings.json`, overridden by `FINTRACK_REG_*` env vars, overridden by CLI flags.
- **Timestamped, never-overwritten outputs:** `mkdir(exist_ok=False)`.
- **Synthetic data by default:** the project runs with zero downloads. Use `--input your.csv` for real data.
- **Timings per step:** generate/load, validate, split, fit, predict, evaluate, total.

## Scaling to 75,000 records
Everything is vectorised NumPy/pandas; there are no Python-level row loops. LinearRegression is closed-form (least squares), so cost grows roughly linearly with rows for this small number of features.
