# Design notes

1. `make_transactions` creates deterministic synthetic data from a seed.
2. `validate_transactions` is the single input-validation boundary.
3. `summarize` performs pandas aggregation.
4. `numpy_analysis` demonstrates vectorized feature construction, dot product and batched 3-D transforms.
5. `run` times generation, summary and NumPy work separately.

The notebook calls the same tested functions as the CLI, avoiding duplicated business logic.
