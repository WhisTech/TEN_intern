
import numpy as np
import pandas as pd

DEPARTMENTS = ["Computer Science", "Mechanical", "Civil", "Electronics", "Electrical"]
YEARS = ["First", "Second", "Third", "Fourth"]
COURSE_TYPES = ["Core", "Elective", "Practical"]

def generate_data(n_records=50_000, seed=42):
    if n_records <= 0:
        raise ValueError("n_records must be greater than zero.")

    rng = np.random.default_rng(seed)
    total_classes = rng.integers(30, 101, size=n_records)
    late_count = np.minimum(rng.poisson(4, size=n_records), total_classes)
    commute = np.clip(rng.normal(35, 15, size=n_records), 5, 120).round(1)
    gpa = np.clip(rng.normal(7.2, 1.1, size=n_records), 3.0, 10.0).round(2)

    # Attendance is generated for EDA and target creation only.
    attendance = np.clip(
        rng.normal(82 - late_count * 0.7, 10, size=n_records), 35, 100
    ).round(2)
    at_risk = (attendance < 75).astype(int)

    df = pd.DataFrame({
        "student_id": np.arange(1, n_records + 1),
        "department": rng.choice(DEPARTMENTS, n_records),
        "year": rng.choice(YEARS, n_records),
        "course_type": rng.choice(COURSE_TYPES, n_records),
        "total_classes": total_classes,
        "late_count": late_count,
        "commute_minutes": commute,
        "prior_gpa": gpa,
        "attendance_percentage": attendance,
        "at_risk": at_risk,
    })

    # Add a small, controlled amount of missing data and extreme values
    # so preprocessing has real examples to handle.
    missing_rows = rng.choice(n_records, size=max(1, n_records // 100), replace=False)
    df.loc[missing_rows[:len(missing_rows)//2], "commute_minutes"] = np.nan
    df.loc[missing_rows[len(missing_rows)//2:], "department"] = np.nan

    outlier_rows = rng.choice(n_records, size=max(1, n_records // 200), replace=False)
    df.loc[outlier_rows, "commute_minutes"] = 300

    return df
