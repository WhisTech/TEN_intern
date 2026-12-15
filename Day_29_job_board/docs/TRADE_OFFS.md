# Trade-offs report

| Choice | Benefit | Cost / limitation |
|---|---|---|
| Conda environment | Reproducible isolated scientific stack | Environment solve and disk usage can be higher than a minimal venv |
| JupyterLab for exploration | Combines code, notes, and outputs | Notebook state can become stale; run all cells from a clean kernel |
| NumPy vectorization | Efficient array operations and concise linear algebra | Temporary arrays consume memory; vectorization can reduce readability if overused |
| Synthetic 85k-row dataset | Safe, repeatable scale exercise | Does not represent real labor-market distributions |
| CSV storage | Simple and inspectable | Less suitable than a database for concurrent production workloads |
| Weighted ranking signal | Demonstrates standardization and dot products | Weights are illustrative and are not empirically validated |
| Batch CSV writing | Limits serialization chunk size | The full DataFrame is still held in memory during generation |

## Performance reporting

No fixed runtime is claimed. Run `python scripts/run_pipeline.py` and use `data/pipeline_report.json` to record local stage timings and software/platform versions. For rigorous comparisons, repeat runs, separate cold-start from warm runs, and report median plus hardware details.
