from typing import Any, Dict
import pandas as pd
from .exceptions import DataValidationError


def validate_input_dataframe(df: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate schema, row counts, missingness ratios, and domain bounds."""
    if df is None or not isinstance(df, pd.DataFrame):
        raise DataValidationError("Input must be a valid pandas DataFrame.")

    val_cfg = cfg["validation"]
    min_rows = int(val_cfg["min_rows"])
    if len(df) < min_rows:
        raise DataValidationError(f"Dataset has {len(df)} rows; minimum required is {min_rows}.")

    required = set(val_cfg["required_columns"])
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise DataValidationError(f"Missing required columns: {missing_cols}")

    max_missing_ratio = float(val_cfg["max_missing_ratio"])
    null_ratios = df[list(required)].isna().mean().to_dict()
    high_null_cols = {k: round(v, 4) for k, v in null_ratios.items() if v > max_missing_ratio}
    if high_null_cols:
        raise DataValidationError(
            f"Columns exceed max missing ratio ({max_missing_ratio}): {high_null_cols}"
        )

    target_col = cfg["data"]["target_column"]
    if df[target_col].isna().any():
        raise DataValidationError(f"Target column '{target_col}' cannot contain null values.")

    unique_targets = set(df[target_col].unique())
    if not unique_targets.issubset({0, 1}) or len(unique_targets) < 2:
        raise DataValidationError(
            f"Target column '{target_col}' must be binary {{0, 1}} with both classes present; got {unique_targets}."
        )

    bounds = val_cfg.get("numeric_bounds", {})
    out_of_bounds = {}
    for col, (low, high) in bounds.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            raise DataValidationError(f"Numeric column '{col}' contains no valid numbers.")
        bad_count = int(((series < low) | (series > high)).sum())
        if bad_count > 0:
            out_of_bounds[col] = bad_count

    if out_of_bounds:
        raise DataValidationError(f"Values outside domain bounds: {out_of_bounds}")

    return {
        "row_count": len(df),
        "column_count": df.shape[1],
        "duplicate_job_ids": int(df.duplicated(subset=[cfg["data"]["id_column"]]).sum()),
        "null_ratios": {k: round(v, 5) for k, v in null_ratios.items() if v > 0},
    }
