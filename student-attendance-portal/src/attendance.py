
"""Attendance dataset generation, validation, and summary analytics."""
from __future__ import annotations

from datetime import date, timedelta
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"student_id", "subject", "date", "status"}
VALID_STATUSES = {"Present", "Absent", "Late"}
KEY_COLUMNS = ["student_id", "subject", "date"]


def generate_attendance_data(
    n_records: int,
    seed: int,
    n_students: int,
    subjects: list[str],
    start_date: date = date(2026, 1, 1),
    n_days: int = 30,
    probabilities: list[float] | None = None,
) -> pd.DataFrame:
    """Generate reproducible, unique student-subject-date attendance rows."""
    if n_records <= 0:
        raise ValueError("n_records must be greater than zero.")
    if n_students <= 0 or not subjects or n_days <= 0:
        raise ValueError("n_students, subjects, and n_days must be non-empty/positive.")

    capacity = n_students * len(subjects) * n_days
    if n_records > capacity:
        raise ValueError(
            f"Cannot generate {n_records:,} unique records; maximum is {capacity:,}."
        )

    rng = np.random.default_rng(seed)
    # Build all possible unique keys, then select without replacement.
    student_idx = np.repeat(np.arange(1, n_students + 1), len(subjects) * n_days)
    subject_idx = np.tile(np.repeat(np.arange(len(subjects)), n_days), n_students)
    day_idx = np.tile(np.arange(n_days), n_students * len(subjects))

    chosen = rng.choice(capacity, size=n_records, replace=False)
    probs = probabilities if probabilities is not None else [0.78, 0.17, 0.05]
    if len(probs) != 3 or not np.isclose(sum(probs), 1.0):
        raise ValueError("probabilities must contain three values that sum to 1.")

    statuses = rng.choice(
        np.array(["Present", "Absent", "Late"]),
        size=n_records,
        p=probs,
    )
    dates = [
        (start_date + timedelta(days=int(day_idx[i]))).isoformat()
        for i in chosen
    ]

    return pd.DataFrame({
        "student_id": student_idx[chosen].astype(np.int32),
        "subject": np.asarray(subjects, dtype=object)[subject_idx[chosen]],
        "date": dates,
        "status": statuses,
    })


def validate_attendance_data(df: pd.DataFrame) -> None:
    """Raise ValueError if the attendance table violates the project schema."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Attendance data must be a pandas DataFrame.")

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
    if df.empty:
        raise ValueError("Attendance data cannot be empty.")

    data = df[list(REQUIRED_COLUMNS)]
    if data.isnull().any().any():
        raise ValueError("Attendance data contains missing values.")

    invalid_statuses = set(data["status"].unique()) - VALID_STATUSES
    if invalid_statuses:
        raise ValueError(f"Invalid attendance statuses: {sorted(invalid_statuses)}")

    try:
        parsed_dates = pd.to_datetime(data["date"], errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError("The date column contains invalid dates.") from exc

    if (pd.to_numeric(data["student_id"], errors="coerce").isna()).any():
        raise ValueError("student_id must contain numeric identifiers.")
    if (pd.to_numeric(data["student_id"], errors="coerce") <= 0).any():
        raise ValueError("student_id values must be positive.")

    if df.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate student-subject-date attendance records found.")

    if parsed_dates.isna().any():
        raise ValueError("The date column contains invalid dates.")


def attendance_summary(df: pd.DataFrame) -> dict[str, pd.DataFrame | float]:
    """Return overall, student-wise, and subject-wise attendance summaries."""
    validate_attendance_data(df)
    present_or_late = df["status"].isin(["Present", "Late"])
    overall_rate = float(present_or_late.mean() * 100)

    student_summary = (
        df.assign(attended=present_or_late.astype(np.int8))
        .groupby("student_id", as_index=False)
        .agg(total_classes=("status", "size"), attended_classes=("attended", "sum"))
    )
    student_summary["attendance_percentage"] = (
        student_summary["attended_classes"] / student_summary["total_classes"] * 100
    ).round(2)

    subject_summary = (
        df.assign(attended=present_or_late.astype(np.int8))
        .groupby("subject", as_index=False)
        .agg(total_classes=("status", "size"), attended_classes=("attended", "sum"))
    )
    subject_summary["attendance_percentage"] = (
        subject_summary["attended_classes"] / subject_summary["total_classes"] * 100
    ).round(2)

    return {
        "overall_attendance_percentage": overall_rate,
        "student_summary": student_summary,
        "subject_summary": subject_summary,
    }
