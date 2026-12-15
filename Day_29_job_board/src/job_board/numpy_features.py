"""Vectorized numerical feature engineering using NumPy."""
import numpy as np
import pandas as pd

FEATURE_NAMES = ("experience_years", "salary_midpoint", "applicants", "days_listed", "remote")


def build_feature_matrix(frame: pd.DataFrame) -> np.ndarray:
    required = {"experience_years", "salary_min", "salary_max", "applicants", "days_listed", "remote"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing numeric feature columns: {', '.join(sorted(missing))}")
    values = np.column_stack((
        frame["experience_years"].to_numpy(dtype=np.float64),
        (frame["salary_min"].to_numpy(dtype=np.float64) + frame["salary_max"].to_numpy(dtype=np.float64)) / 2.0,
        frame["applicants"].to_numpy(dtype=np.float64),
        frame["days_listed"].to_numpy(dtype=np.float64),
        frame["remote"].astype(np.float64).to_numpy(),
    ))
    if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
        raise ValueError("Unexpected feature matrix shape")
    if not np.isfinite(values).all():
        raise ValueError("Feature matrix contains NaN or infinite values")
    return values


def standardize_matrix(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("matrix must be a non-empty 2D array")
    if not np.isfinite(values).all():
        raise ValueError("matrix must contain only finite values")
    means = values.mean(axis=0)
    stds = values.std(axis=0)
    safe_stds = np.where(stds == 0.0, 1.0, stds)
    standardized = (values - means) / safe_stds
    return standardized, means, stds


def calculate_ranking_signal(matrix: np.ndarray) -> np.ndarray:
    """Return a transparent illustrative job-listing signal, not a hiring score."""
    standardized, _, _ = standardize_matrix(matrix)
    weights = np.array([0.15, 0.35, -0.20, -0.25, 0.05], dtype=np.float64)
    scores = np.dot(standardized, weights)
    if scores.shape != (standardized.shape[0],) or not np.isfinite(scores).all():
        raise ValueError("Numerical ranking calculation produced invalid output")
    return scores
