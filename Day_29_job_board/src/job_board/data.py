"""Deterministic synthetic job listing generation and CSV I/O."""
from pathlib import Path
import numpy as np
import pandas as pd

EMPLOYMENT_TYPES = np.array(["Full-time", "Contract", "Part-time", "Internship"])
TITLES = np.array(["Data Analyst", "Python Developer", "ML Engineer", "Backend Engineer", "BI Analyst", "Data Scientist", "QA Engineer", "Cloud Engineer"])
COMPANIES = np.array(["Northstar Labs", "BluePeak Tech", "Vertex Systems", "Orbit Analytics", "MapleWorks", "BrightPath AI", "NovaStack", "Cedar Digital"])
LOCATIONS = np.array(["Mumbai", "Pune", "Bengaluru", "Hyderabad", "Delhi", "Chennai", "Remote"])


def generate_jobs(records: int = 85000, seed: int = 29) -> pd.DataFrame:
    if isinstance(records, bool) or int(records) != records or records <= 0:
        raise ValueError("records must be a positive integer")
    rng = np.random.default_rng(seed)
    experience = rng.integers(0, 16, size=records, dtype=np.int16)
    base = rng.integers(250_000, 2_000_001, size=records, dtype=np.int64)
    low = (base + experience * 35_000).astype(np.int64)
    spread = rng.integers(80_000, 650_001, size=records, dtype=np.int64)
    high = low + spread
    return pd.DataFrame({
        "job_id": [f"JOB-{i:07d}" for i in range(1, records + 1)],
        "title": rng.choice(TITLES, size=records),
        "company": rng.choice(COMPANIES, size=records),
        "location": rng.choice(LOCATIONS, size=records),
        "experience_years": experience,
        "salary_min": low,
        "salary_max": high,
        "remote": rng.choice(np.array([True, False]), size=records, p=[0.28, 0.72]),
        "applicants": rng.poisson(lam=42, size=records).astype(np.int32),
        "days_listed": rng.integers(0, 91, size=records, dtype=np.int16),
        "employment_type": rng.choice(EMPLOYMENT_TYPES, size=records),
    })


def write_jobs_csv(frame: pd.DataFrame, path: str | Path, batch_size: int = 10000) -> None:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if frame.empty:
        raise ValueError("Refusing to write an empty jobs dataset")
    for start in range(0, len(frame), batch_size):
        chunk = frame.iloc[start:start + batch_size]
        chunk.to_csv(destination, mode="w" if start == 0 else "a", header=(start == 0), index=False)


def read_jobs_csv(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Input CSV not found: {source}")
    if source.stat().st_size == 0:
        raise ValueError(f"Input CSV is empty: {source}")
    return pd.read_csv(source)
