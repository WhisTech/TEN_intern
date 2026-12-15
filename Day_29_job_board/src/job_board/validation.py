"""Strict validation for incoming job listing tables."""
import pandas as pd

REQUIRED_COLUMNS = ["job_id", "title", "company", "location", "experience_years", "salary_min", "salary_max", "remote", "applicants", "days_listed", "employment_type"]


def validate_jobs(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")
    if frame.empty:
        raise ValueError("Jobs dataset must not be empty")
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    data = frame[REQUIRED_COLUMNS]
    if data.isnull().any().any():
        columns = data.columns[data.isnull().any()].tolist()
        raise ValueError(f"Null values found in required columns: {', '.join(columns)}")
    for column in ["job_id", "title", "company", "location", "employment_type"]:
        if not data[column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"{column} must contain non-empty text")
    if data["job_id"].duplicated().any():
        raise ValueError("job_id values must be unique")
    for column in ["experience_years", "salary_min", "salary_max", "applicants", "days_listed"]:
        values = pd.to_numeric(data[column], errors="coerce")
        if values.isna().any() or (~values.map(lambda x: float(x) == float(x) and abs(float(x)) != float("inf"))).any():
            raise ValueError(f"{column} must contain finite numeric values")
    if (data["experience_years"] < 0).any() or (data["experience_years"] > 40).any():
        raise ValueError("experience_years must be between 0 and 40")
    if (data["salary_min"] < 0).any() or (data["salary_max"] < data["salary_min"]).any():
        raise ValueError("Salary values must be non-negative and salary_max >= salary_min")
    if (data["applicants"] < 0).any() or (data["days_listed"] < 0).any():
        raise ValueError("applicants and days_listed must be non-negative")
    if not data["remote"].isin([True, False, 0, 1]).all():
        raise ValueError("remote must contain boolean values")
