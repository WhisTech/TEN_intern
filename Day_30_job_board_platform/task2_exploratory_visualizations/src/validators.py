from typing import Any, Dict
import pandas as pd
from .exceptions import DataValidationError


def validate_visualization_input(df: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    if df is None or not isinstance(df, pd.DataFrame):
        raise DataValidationError("Input must be a valid pandas DataFrame.")

    min_rows = int(cfg["validation"]["min_rows"])
    if len(df) < min_rows:
        raise DataValidationError(f"Dataset has {len(df)} rows; minimum required is {min_rows}.")

    required = set(cfg["validation"]["required_columns"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")

    for col in ["salary_min_usd", "salary_max_usd", "applicant_count", "days_open"]:
        if pd.to_numeric(df[col], errors="coerce").dropna().empty:
            raise DataValidationError(f"Column '{col}' has no valid numeric values.")

    return {
        "row_count": len(df),
        "column_count": df.shape[1],
    }
