# Design notes

## Architecture

The project separates configuration, synthetic data creation/I/O, input validation, NumPy feature engineering, orchestration, and CLI concerns. The notebook is an exploration interface; core logic remains in importable Python modules so it can be tested and reused outside Jupyter.

## Data flow

Settings → deterministic synthetic generator or external CSV → strict schema validation → numeric feature matrix → column standardization → weighted dot product → JSON timing/report artifact.

## Numerical design

A 2D `float64` matrix is used for predictable numerical behavior. Column statistics are calculated along axis 0. Standard deviations equal to zero are replaced with 1 only for division, leaving constant columns at zero after centering. A single weight vector is multiplied by the standardized matrix with `np.dot`.

## Failure behavior

Invalid settings, missing input files, empty CSVs, missing columns, null required values, duplicate IDs, invalid salary ranges, and non-finite numerical data raise actionable exceptions. The pipeline does not silently drop rows or fabricate replacement values.
