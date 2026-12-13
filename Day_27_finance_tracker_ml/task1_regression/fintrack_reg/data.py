"""Data generation, loading and validation for the housing-price model.

In the Personal Finance Tracker this feeds a "what could a home cost me" feature
used in long-term budget planning. Prices are in INR lakh.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .errors import DataValidationError

FEATURES = ["area_sqft", "bedrooms", "bathrooms", "age_years", "distance_center_km"]
TARGET = "price_lakh"
REQUIRED_COLUMNS = FEATURES + [TARGET]

# Inclusive sanity ranges per column (lo, hi). None = unbounded.
RANGES = {
    "area_sqft": (1, 100_000),
    "bedrooms": (0, 50),
    "bathrooms": (0, 50),
    "age_years": (0, 300),
    "distance_center_km": (0, 1_000),
    TARGET: (0, None),
}


def generate_data(n: int, seed: int = 42) -> pd.DataFrame:
    """Synthetic housing data with a known linear signal plus noise."""
    if n <= 0:
        raise DataValidationError("Cannot generate a non-positive number of records")
    rng = np.random.default_rng(seed)
    area = rng.uniform(300, 4000, n)
    bedrooms = rng.integers(1, 6, n)
    bathrooms = np.clip(bedrooms - rng.integers(0, 2, n), 1, None)
    age = rng.uniform(0, 40, n)
    dist = rng.uniform(0.5, 40, n)
    noise = rng.normal(0, 5, n)
    price = 0.06 * area + 4 * bedrooms + 3 * bathrooms - 0.15 * age - 0.8 * dist + 10 + noise
    price = np.clip(price, 1, None)
    return pd.DataFrame(
        {
            "area_sqft": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age_years": age,
            "distance_center_km": dist,
            TARGET: price,
        }
    )


def validate_dataframe(df: pd.DataFrame, min_records: int, max_records: int) -> pd.DataFrame:
    """Return a clean float DataFrame or raise DataValidationError."""
    if not isinstance(df, pd.DataFrame):
        raise DataValidationError("Input must be a pandas DataFrame")
    if df.empty:
        raise DataValidationError("Dataset is empty")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required column(s): {missing}")

    if len(df) < min_records:
        raise DataValidationError(f"Need at least {min_records} rows, got {len(df)}")
    if len(df) > max_records:
        raise DataValidationError(f"Too many rows ({len(df)}); limit is {max_records}")

    clean = pd.DataFrame(index=df.index)
    for col in REQUIRED_COLUMNS:
        numeric = pd.to_numeric(df[col], errors="coerce")
        bad = int(numeric.isna().sum())
        if bad:
            raise DataValidationError(
                f"Column '{col}' has {bad} missing or non-numeric value(s)"
            )
        values = numeric.astype(float)
        if not np.isfinite(values.to_numpy()).all():
            raise DataValidationError(f"Column '{col}' contains infinite values")
        lo, hi = RANGES[col]
        if lo is not None and (values < lo).any():
            raise DataValidationError(f"Column '{col}' has values below {lo}")
        if hi is not None and (values > hi).any():
            raise DataValidationError(f"Column '{col}' has values above {hi}")
        clean[col] = values

    if clean[TARGET].nunique() < 2:
        raise DataValidationError("Target column has no variation; cannot train a model")
    return clean.reset_index(drop=True)


def load_csv(path, max_input_mb: int) -> pd.DataFrame:
    """Safely read a CSV file (existence, extension, size, parse errors)."""
    p = Path(path)
    if not p.is_file():
        raise DataValidationError(f"Input file not found: {p}")
    if p.suffix.lower() != ".csv":
        raise DataValidationError("Input file must have a .csv extension")
    size_mb = p.stat().st_size / (1024 * 1024)
    if size_mb > max_input_mb:
        raise DataValidationError(
            f"Input file is {size_mb:.1f} MB; limit is {max_input_mb} MB"
        )
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("CSV file is empty") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataValidationError(f"CSV could not be parsed: {exc}") from exc
