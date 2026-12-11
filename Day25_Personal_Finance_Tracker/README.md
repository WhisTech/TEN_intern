# Day 25 — Personal Finance Tracker

Combined solution for **Task 1 (Conda + JupyterLab)** and **Task 2 (NumPy vector calculations)**.

## Setup (Windows PowerShell / macOS / Linux)

```bash
conda env create -f environment.yml
conda activate day25-finance
```

Run the complete pipeline with one command:

```bash
python src/finance_tracker.py
```

Override the record count or seed:

```bash
python src/finance_tracker.py --records 65000 --seed 42
```

Launch JupyterLab:

```bash
jupyter lab
```

Open `notebooks/personal_finance_tracker.ipynb` and run the cells from top to bottom. If you do not use Conda, `pip install -r requirements.txt` is an alternative.

## What it does

- Generates 65,000 reproducible synthetic transactions (no real bank/customer data).
- Validates required columns, nulls, numeric/non-negative amounts and transaction types.
- Produces income, expense, balance and category summaries using pandas.
- Uses NumPy vectorization, a matrix-vector dot product, a 2-D feature matrix and batched 3-D matrix multiplication.
- Prints stage timings and output shapes.

## Tests

```bash
pytest -q
```

Run tests before every push. The suite includes the 65,000-row case and invalid/edge inputs.

## Timing record

Run `python src/finance_tracker.py` on your machine and record the printed `Timings (seconds)` in `reports/performance.md`. Timings vary by CPU, Python/NumPy build and system load; do not treat another machine's result as your own.

## Configuration

Change `records`, `seed` or `currency` in `settings.toml`; no source-code edit is required.

## Security and privacy

- The project uses synthetic local data and makes no network requests.
- Do not commit bank statements, account numbers, credentials or `.env` files.
- Review input files before importing them; restrict access to any real financial data.
- Dependencies are listed in `environment.yml` and `requirements.txt`; pin versions for a controlled deployment.

## Design notes and trade-offs

- NumPy/pandas vectorization is concise and efficient for this 65k-row workload.
- Synthetic data makes tests repeatable but does not represent real spending behaviour.
- The in-memory pipeline is intentionally simple; for much larger datasets, use chunked reads or a database.
- Currency is display metadata only; no exchange-rate conversion is performed.
- This is a learning project, not a bank-connected or audited accounting system.
