# Job Board Platform — Day 29 (Tasks 1 & 2)

A reproducible data-engineering and numerical-computing workspace for a Job Board Platform. This project combines **Conda + JupyterLab setup** with **NumPy vector calculations** in one codebase and one runnable workflow.

> **Scope:** The repository creates a deterministic synthetic dataset of 85,000 job listings. It does not scrape job sites or contain real applicant data. Runtime figures are measured on the machine that runs the pipeline; no benchmark has been pre-filled or claimed.

## Tasks covered

### Task 1 — Conda & Jupyter Notebook setup
- `environment.yml` defines an isolated Conda environment (`job-board-day29`).
- JupyterLab is installed in that environment and the notebook kernel is registered.
- `notebooks/job_board_analysis.ipynb` explores the generated 85,000-row dataset.
- The notebook calls the same reusable package functions as the command-line pipeline.

### Task 2 — NumPy vector calculations
- Converts selected numeric job features into a multi-dimensional NumPy matrix.
- Performs feature standardization, matrix multiplication, dot products, and score calculation.
- Uses array broadcasting and vectorized operations rather than `np.vectorize` or row-wise Python loops.
- Includes shape, finite-value, and numerical-safety checks.

## Project layout

```text
job_board_day29/
├── README.md
├── environment.yml
├── pyproject.toml
├── .env.example
├── .gitignore
├── config/settings.yaml
├── data/                  # generated CSV is ignored by Git
├── docs/
│   ├── DESIGN.md
│   ├── SECURITY.md
│   └── TRADE_OFFS.md
├── notebooks/job_board_analysis.ipynb
├── scripts/run_pipeline.py
├── src/job_board/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── validation.py
│   ├── numpy_features.py
│   └── pipeline.py
├── tests/
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_validation.py
│   ├── test_numpy_features.py
│   └── test_pipeline.py
└── .github/workflows/tests.yml
```

## Requirements

- Miniforge or another Conda distribution
- Python 3.11 (installed by the environment file)
- Windows, macOS, or Linux

## Setup

Run these commands from the project root.

```bash
conda env create -f environment.yml
conda activate job-board-day29
python -m pip install -e .
python -m ipykernel install --user --name job-board-day29 --display-name "Python (Job Board Day 29)"
```

If the environment already exists, update it with:

```bash
conda env update -f environment.yml --prune
```

## One-command pipeline

```bash
python scripts/run_pipeline.py
```

The command generates `data/jobs.csv`, validates the input, runs NumPy feature calculations, and writes `data/pipeline_report.json`. The default target is 85,000 rows and can be changed in `config/settings.yaml` or with `--records`.

Useful options:

```bash
python scripts/run_pipeline.py --records 85000
python scripts/run_pipeline.py --records 10000 --seed 7
python scripts/run_pipeline.py --input path/to/jobs.csv
```

The script prints elapsed wall-clock time for generation, validation, NumPy calculations, and the complete run. **Record the timings printed on your own machine here after running; do not compare timings across machines without noting CPU, RAM, Python, and NumPy versions.**

## Launch JupyterLab

```bash
jupyter lab
```

Open `notebooks/job_board_analysis.ipynb`. Select the `Python (Job Board Day 29)` kernel if prompted. Run all cells from top to bottom. The notebook loads `data/jobs.csv` if it exists; otherwise it generates the configured dataset.

## Input data contract

Required columns:

| Column | Type | Validation |
|---|---|---|
| `job_id` | string | non-empty and unique |
| `title` | string | non-empty |
| `company` | string | non-empty |
| `location` | string | non-empty |
| `experience_years` | integer | 0–40 |
| `salary_min` | numeric | non-negative |
| `salary_max` | numeric | greater than or equal to minimum |
| `remote` | boolean | true/false |
| `applicants` | integer | non-negative |
| `days_listed` | integer | non-negative |
| `employment_type` | string | non-empty |

The validator rejects missing columns, nulls in required fields, duplicate IDs, invalid numeric ranges, malformed booleans, and empty required text. It does not silently repair invalid user-supplied input.

## NumPy calculations

The pipeline constructs a numeric feature matrix from experience, salary midpoint, applicant count, listing age, and remote indicator. It standardizes columns using column-wise means and standard deviations (zero-variance columns are handled safely), then calculates a weighted ranking signal using a matrix-vector product / dot product. This is an **illustrative ranking signal**, not a trained hiring model and not a recommendation about candidate suitability.

## Tests (not executed in this delivery)

You asked to run tests on your side, so no tests or benchmark commands have been executed for this package here.

```bash
pytest -q
```

For a notebook validation, open JupyterLab and use **Kernel → Restart Kernel and Run All Cells**. On every push, GitHub Actions installs the project and runs the test suite.

## Configuration

Edit `config/settings.yaml` to change record count, random seed, output path, and chunk size. The pipeline does not require secrets. `.env.example` is provided only as a template for future integrations; never commit real credentials.

## Performance and memory notes

- The synthetic dataset is generated in batches to avoid constructing large intermediate Python objects.
- CSV output is streamed by batches.
- NumPy calculations operate on a compact `float64` matrix. At 85,000 rows × 5 features, the raw matrix is approximately 3.24 MiB (85,000 × 5 × 8 bytes), excluding temporary arrays and Python/pandas overhead.
- Actual elapsed time and peak memory depend on hardware, OS, storage, and library versions. Capture local timings before reporting results.

## Security and responsible use

- Dataset values are synthetic; do not add personal applicant data to the repository.
- Validate externally supplied CSVs before analysis.
- Do not load untrusted pickle files or execute notebook code from unknown sources.
- Keep credentials in environment variables or a secret manager, never in source control.
- Generated data, reports, virtual environments, caches, and local environment files are excluded by `.gitignore`.

See [Security review](docs/SECURITY.md), [Design notes](docs/DESIGN.md), and [Trade-offs](docs/TRADE_OFFS.md).

## Troubleshooting

- **`conda` not found:** install Miniforge, reopen the terminal, and verify `conda --version`.
- **Jupyter opens the wrong Python:** choose the `Python (Job Board Day 29)` kernel.
- **Import error for `job_board`:** activate the environment and run `python -m pip install -e .` from the repository root.
- **Input validation fails:** inspect the exception; check required headers, null values, IDs, and numeric ranges. Do not bypass validation to force a run.

## Reproducibility

The synthetic generator uses a configurable fixed seed. With the same seed and compatible dependency versions, generated records are deterministic. The report records the row count, seed, dependency versions, and measured stage timings.
