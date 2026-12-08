# Student Attendance Portal — Day 21

A Python + NumPy project for generating, validating, analysing, and benchmarking student attendance data at a target scale of **45,000 attendance records**.

## Features

- Generates reproducible synthetic student attendance data.
- Validates required columns, missing values, duplicate records, dates, and attendance statuses.
- Calculates student-wise, subject-wise, and date-wise attendance using pandas and NumPy.
- Demonstrates NumPy vector operations, multidimensional arrays, matrix transformations, and dot products.
- Exports CSV reports and records runtime and memory usage.
- Includes unit tests and edge-case tests.
- Keeps settings outside application code in `config/settings.py`.
- Supports a one-command run.

> This is a local learning project. The included dataset is synthetic; it is not connected to a real college/student database.

## Requirements

You said your Conda environment is already created. Activate it, then install dependencies:

```powershell
conda activate attendance-day21
python -m pip install -r requirements.txt
```

If your environment has a different name, activate that environment instead.

## Run

From the project root:

```powershell
python main.py
```

The command generates 45,000 records, validates them, runs the attendance analytics and NumPy demonstrations, and writes output files under `data/` and `reports/`.

## Run tests

```powershell
python -m pytest -v
```

## Run the Jupyter notebook

```powershell
jupyter lab
```

Open `notebooks/attendance_analysis.ipynb`.

## Dataset schema

| Column | Meaning |
|---|---|
| `student_id` | Synthetic student identifier |
| `subject` | Subject code |
| `date` | Attendance date (`YYYY-MM-DD`) |
| `status` | `Present`, `Absent`, or `Late` |

Each row represents one student's attendance for one subject on one date. The default generator creates 45,000 unique student-subject-date records.

## NumPy concepts demonstrated

1. **Vector calculations:** boolean masks and vectorized percentages.
2. **Dot product:** attendance counts multiplied by subject weights.
3. **Linear algebra:** matrix multiplication and a 2D rotation transformation.
4. **Multidimensional arrays:** a student × subject × day attendance tensor.
5. **Performance:** measured wall-clock runtime and peak Python-tracked memory.

## Design notes

- `src/attendance.py` owns dataset generation, validation, and reporting.
- `src/calculations.py` owns NumPy-focused calculations.
- `config/settings.py` owns configurable record counts, seed, paths, and subject weights.
- `main.py` orchestrates the workflow and writes benchmark results.
- Tests exercise normal input and important invalid/edge cases.

## Input validation and error handling

The application rejects missing columns, null values, invalid status labels, invalid dates, and duplicate student-subject-date keys. It raises clear `ValueError` exceptions rather than silently correcting invalid records.

## Security checks

- Uses synthetic data only; do not put real student names, phone numbers, roll numbers, or other personal data in this sample project.
- No passwords, API keys, or credentials are required.
- CSV output is generated locally.
- Avoid opening untrusted CSV files from unknown sources without reviewing them first.

## Performance measurement

`reports/benchmark.json` records the actual runtime and peak traced Python memory from the machine running the project. Timings depend on CPU, RAM, Python, NumPy, and disk speed; no fixed performance result is claimed.

## Trade-offs

- Synthetic data makes the project reproducible but does not represent real institutional data quality.
- Pandas is used for tabular validation and CSV handling; NumPy handles vectorized numerical work.
- The 3D tensor is useful for demonstrating multidimensional operations, but its dense representation can consume substantial memory at much larger scales.
- The demo uses a compact set of subjects and days. A production portal would need authentication, authorization, audit logs, database transactions, backups, and privacy controls.
