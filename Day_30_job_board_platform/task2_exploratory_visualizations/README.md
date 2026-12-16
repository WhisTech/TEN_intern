# [Day 30 · Task 2] Exploratory Data Visualizations: Job Board Platform (Level 30)

Production-ready exploratory data visualization pipeline for a **Job Board Platform** processing **90,000+ records** to generate high-resolution correlation matrices, feature pivot heatmaps, distribution/KDE curves, and 2D density plots.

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
| `1_load_config` | 0.0011 | 0 | — |
| `2_generate_raw_dataset` | 0.9888 | 90,000 | 91,019.4 |
| `3_validate_inputs` | 0.0028 | 90,180 | 32,207,142.9 |
| `4_render_and_save_charts` | 6.4477 | 90,180 | 13,986.4 |
| **Total End-to-End** | **7.4420** | **90,000** | — |

## Generated Charts (`artifacts/charts/`)
1. `01_correlation_matrices.png` — Side-by-side Pearson linear and Spearman rank correlation heatmaps across 8 job posting features.
2. `02_feature_heatmaps_role_experience.png` — Role Category × Experience Level heatmaps for median salary ($K) and hire conversion rate (%).
3. `03_distribution_curves_multi_panel.png` — Multi-panel KDE curves, histograms, and quartile violin plots across seniority, remote policy, and hire outcome.
4. `04_experience_salary_hexbin_density.png` — Full 90,000-record 2D hexbin density plot mapping required experience to salary midpoint.

## Project Structure
- `config/settings.json` — Externalized DPI, palette, KDE sample cap, and column configurations.
- `src/validators.py` — Input validation checks before rendering.
- `src/visualizer.py` — Headless (`Agg`) statistical chart generation scaled for 90,000 records.
- `tests/` — Unit and edge-case tests (`python3 -m unittest discover -s tests -v`).
- `scripts/security_check.py` — Static AST security check and path-traversal guards.
- `docs/DESIGN_NOTES.md` & `docs/TRADEOFFS_REPORT.md` — Architecture and visualization trade-offs.
- `.github/workflows/ci.yml` — Automated CI checks on every push.
