# [Day 30 · Task 1] Pandas Data Pre-processing: Job Board Platform (Level 30)

Production-ready tabular data pre-processing pipeline for a **Job Board Platform** handling **90,000+ records** with schema validation, IQR outlier clipping, leakage-safe categorical encoding, stratified dataset splitting, automated CI tests, security AST checks, and stage-level timing telemetry.

## One-Command Run
```bash
./run.sh
# or via Make:
make all
# or pipeline only:
python3 -m src.main
```

## 90,000-Record Benchmark Timings
| Pipeline Stage | Duration (s) | Records Processed | Throughput (rows/s) |
| :--- | ---: | ---: | ---: |
| `1_load_config` | 0.0010 | 0 | — |
| `2_generate_raw_dataset` | 1.1875 | 90,000 | 75,789.5 |
| `3_validate_inputs` | 0.0814 | 90,180 | 1,107,862.4 |
| `4_clean_outliers_and_engineer` | 0.1078 | 90,180 | 836,549.2 |
| `5_split_and_encode` | 0.8366 | 90,000 | 107,578.3 |
| `6_save_processed_artifacts` | 1.3784 | 90,000 | 65,293.1 |
| **Total End-to-End** | **3.5945** | **90,000** | — |

## Project Structure
- `config/settings.json` — Externalized thresholds, IQR multipliers, feature lists, and split ratios (supports `JOBBOARD_NUM_RECORDS` env override).
- `src/validators.py` — Input checks (schema, missingness ratios, binary target integrity, numeric bounds).
- `src/preprocessor.py` — Deduplication, salary inversion repair, IQR outlier clipping, domain feature engineering (`salary_spread_usd`, `salary_midpoint_usd`, `applicants_per_day`), and leakage-safe `70/15/15` stratified split + `ColumnTransformer` (`StandardScaler`, `OrdinalEncoder`, `OneHotEncoder`).
- `src/timer.py` & `artifacts/timings_report.json` — High-resolution stage timings and throughput metrics.
- `tests/` — Unit and edge-case test suites (`python3 -m unittest discover -s tests -v`).
- `scripts/security_check.py` — AST security scanner blocking `eval`, `exec`, `pickle.load`, unsafe `yaml.load`, plus path-traversal guards in `src/config_loader.py`.
- `docs/DESIGN_NOTES.md` & `docs/TRADEOFFS_REPORT.md` — Architecture and engineering trade-off analysis.
- `.github/workflows/ci.yml` — Automated security check, test suite, and 90k benchmark on every push.
