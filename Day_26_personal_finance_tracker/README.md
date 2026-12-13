# Personal Finance Tracker — Day 26 (Tasks 1 & 2)

A reproducible tabular-data workflow for a Personal Finance Tracker. This project combines:

- **Task 1 — Pandas data pre-processing:** validation, missing-value handling, duplicate removal, outlier treatment, categorical encoding, and train/test splitting.
- **Task 2 — Exploratory data visualizations:** correlation matrix, annotated feature heatmap, numeric distribution curves, and saved chart files.
- **70,000-row workload:** deterministic sample-data generator and a benchmark report produced by the same one-command run.

> This is an analytics/ML preparation project, not a banking application. The included data is synthetic and contains no real financial or personal information.

## 1. Requirements

- Python 3.10+
- Windows, macOS, or Linux
- Packages listed in `requirements.txt`

## 2. Quick start

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python run.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python run.py
```

`python run.py` is the production-style single command. It generates 70,000 synthetic transactions, validates and preprocesses them, creates a reproducible train/test split, saves the transformed datasets, generates all charts, and writes a timing report.

To run the workflow on your own CSV:

```bash
python run.py --input path/to/transactions.csv
```

The input CSV must contain these columns:

| Column | Type | Meaning |
|---|---|---|
| transaction_date | date/string | Transaction date |
| amount | numeric | Transaction amount |
| category | categorical | Expense/income category |
| payment_method | categorical | Payment method |
| transaction_type | categorical | income or expense |
| merchant_type | categorical | Merchant group |
| account_type | categorical | Account type |
| is_weekend | 0/1 or boolean | Weekend indicator |
| month | integer | Month number (1–12) |
| day_of_week | integer | Monday=0 through Sunday=6 |
| balance_after | numeric | Balance after transaction |

The target column used for the demonstration model dataset is `transaction_type`. The project does **not** train or evaluate a predictive model; it prepares features and creates split datasets only.

## 3. Project structure

```text
personal_finance_tracker_day26/
├── config/
│   └── settings.json          # Dataset size, split, seed, outlier settings
├── data/
│   └── sample_transactions.csv # Generated 70,000-row synthetic dataset
├── outputs/
│   ├── charts/                # PNG charts
│   ├── processed/             # Cleaned and encoded train/test CSVs
│   └── benchmark.json         # Runtime and row-count report
├── src/
│   ├── data_generator.py      # Reproducible synthetic data
│   ├── preprocessing.py       # Validation and preprocessing
│   └── visualizations.py      # EDA charts
├── tests/
│   └── test_pipeline.py       # Unit and edge-case tests
├── run.py                     # One-command entry point
├── requirements.txt
└── README.md
```

## 4. Task 1 — Pandas data pre-processing

The preprocessing pipeline performs these steps in order:

1. **Schema validation:** checks required columns, rejects missing columns, and verifies numeric fields.
2. **Date and value validation:** parses dates, coerces numeric fields, removes rows with invalid essential values, and rejects negative transaction amounts.
3. **Duplicate handling:** removes exact duplicate rows.
4. **Missing values:** fills categorical values with `Unknown`; fills numeric values with the median; drops rows with an unusable transaction date/amount.
5. **Outlier treatment:** clips `amount` and `balance_after` using configurable lower/upper quantiles. Quantile limits are fitted on the training partition to avoid using test-set information.
6. **Categorical encoding:** fits one-hot encoding on training data and applies the same encoder to test data. Unknown categories are handled safely.
7. **Dataset splitting:** uses a configurable 80/20 split and fixed random seed. Stratification is used when class counts permit it.

The raw cleaned dataset is also retained as `outputs/processed/cleaned_transactions.csv`. Encoded train and test files are saved separately.

### Leakage prevention

The split happens before learning outlier thresholds and encoder categories. The test partition is transformed using parameters learned from the training partition only. This avoids leaking test-set distribution information into preprocessing.

## 5. Task 2 — Exploratory Data Visualizations

The workflow saves the following PNG files in `outputs/charts/`:

- `correlation_matrix.png` — numeric feature correlation matrix.
- `feature_heatmap.png` — annotated correlation heatmap.
- `amount_distribution.png` — transaction amount distribution with a smooth KDE curve.
- `balance_distribution.png` — balance-after-transaction distribution with a smooth KDE curve.
- `category_distribution.png` — transaction counts by category.

Charts are generated from the cleaned dataset. Correlation describes linear association; it does not establish causation. One-hot encoded categories are not included in the raw numeric correlation heatmap.

## 6. 70,000-record performance and timing

Default settings generate **70,000 rows**. Every run writes `outputs/benchmark.json` containing:

- requested, generated, cleaned, training, and test row counts;
- elapsed seconds for generation, preprocessing, visualization, and total execution;
- Python and library versions.

A reference run in the package-building environment processed 70,000 input rows (69,999 after duplicate removal) in **5.6589 seconds total**: generation 0.8433 s, preprocessing 2.9198 s, and visualization 1.8958 s. The run used Python 3.13.5, pandas 2.2.3, and scikit-learn 1.8.0. Your machine will differ; `outputs/benchmark.json` is regenerated on every run and is the authoritative local measurement.

## 7. Configuration (settings outside code)

Edit `config/settings.json` rather than changing source code:

```json
{
  "n_rows": 70000,
  "test_size": 0.2,
  "random_state": 42,
  "outlier_lower_quantile": 0.01,
  "outlier_upper_quantile": 0.99,
  "input_path": "data/sample_transactions.csv",
  "output_dir": "outputs"
}
```

- `n_rows`: synthetic dataset size.
- `test_size`: fraction reserved for testing.
- `random_state`: reproducibility seed.
- Quantiles: clipping boundaries learned from the training partition.
- `input_path`: used by default when no `--input` is provided.
- `output_dir`: output location.

## 8. Input checks and error handling

The program fails with a clear message when the file does not exist, required columns are missing, the CSV is empty, the split is invalid, or no valid records remain after essential validation. Invalid numeric values are coerced and then handled by the missing-value policy. Unexpected exceptions are not silently swallowed.

## 9. Tests

Run:

```bash
python -m pytest -q
```

Tests cover schema validation, missing values, duplicates, invalid values, outlier clipping, train/test separation, stable encoding, and small/edge-case datasets.

Run tests before every push:

```bash
pytest -q
```

Suggested GitHub Actions CI: install `requirements.txt`, run `pytest -q`, and fail the workflow if tests fail. The project includes a test suite but does not configure a remote repository or CI credentials.

## 10. Security check

- Synthetic data only; do not commit real bank statements or personally identifiable financial data.
- No credentials, API keys, network calls, or external services are required.
- CSV input paths are supplied explicitly; output is written only under the configured output directory.
- Do not open untrusted CSV files in spreadsheet software without checking formula-like cells.
- Keep `.venv/`, caches, and local sensitive datasets out of version control (see `.gitignore`).

## 11. Design notes and trade-offs

| Decision | Reason | Trade-off |
|---|---|---|
| Median imputation | Robust to skewed financial values | Can reduce natural variance |
| Quantile clipping | Limits extreme values without dropping many rows | Genuine high-value transactions may be clipped |
| One-hot encoding | No artificial order between categories | More columns when cardinality is high |
| Train-only fitted preprocessing | Prevents test leakage | Requires retaining fitted preprocessing objects for future inference |
| Fixed random seed | Reproducible results | One split may not represent every future period |
| CSV outputs | Easy to inspect and portable | Larger/slower than columnar formats such as Parquet |

## 12. Limitations and next improvements

- Random splitting is suitable for this learning task, but time-aware evaluation is preferable for forecasting future spending.
- Amount outliers may be legitimate; review domain rules before using clipped values in a real financial product.
- Add a persisted preprocessing pipeline (for example, joblib) before serving predictions.
- Add data-drift monitoring and schema-versioning for production ingestion.
- The example does not connect to a bank, store credentials, or provide financial advice.

## 13. Reproducibility

The generator and split use fixed seeds. Re-running with the same settings and package versions should produce the same synthetic input and split membership. Chart rendering can vary slightly across library versions.
