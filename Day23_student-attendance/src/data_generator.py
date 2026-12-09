
import numpy as np
import pandas as pd

TEXT = {
    "Positive": [
        "The classes are helpful and teaching is excellent",
        "I enjoy lectures and understand topics clearly",
        "The course material is useful and well organised",
        "The instructor explains concepts very well",
    ],
    "Neutral": [
        "The class schedule is normal and the course is ongoing",
        "The lecture covered the planned topics today",
        "The course has regular assignments and attendance",
        "The classroom session followed the timetable",
    ],
    "Negative": [
        "The lectures are confusing and teaching is poor",
        "The class schedule is frustrating and poorly managed",
        "The course material is difficult and not helpful",
        "I am unhappy with lessons and unclear explanations",
    ],
}

def generate_data(n_records=55_000, seed=42):
    if not isinstance(n_records, int) or n_records <= 0:
        raise ValueError("n_records must be a positive integer.")
    rng = np.random.default_rng(seed)
    total = rng.integers(30, 101, n_records)
    late = np.minimum(rng.poisson(4, n_records), total)
    commute = rng.normal(35, 14, n_records).clip(5, 120).round(1)
    gpa = rng.normal(7.1, 1.0, n_records).clip(3, 10).round(2)
    study = rng.normal(12, 5, n_records).clip(0, 35).round(1)
    participation = rng.normal(70, 15, n_records).clip(10, 100).round(1)
    attendance = (
        83 - late * 1.15 - commute * .035 + (gpa - 5) * 1.4
        + study * .16 + participation * .035 + rng.normal(0, 5, n_records)
    ).clip(35, 100).round(2)

    labels = np.resize(np.array(["Positive", "Neutral", "Negative"]), n_records)
    rng.shuffle(labels)
    feedback = [rng.choice(TEXT[label]) for label in labels]

    return pd.DataFrame({
        "student_id": np.arange(1, n_records + 1),
        "department": rng.choice(["Computer Science", "Mechanical", "Civil", "Electronics"], n_records),
        "year": rng.choice(["First", "Second", "Third", "Fourth"], n_records),
        "total_classes": total,
        "late_count": late,
        "commute_minutes": commute,
        "prior_gpa": gpa,
        "study_hours": study,
        "participation_score": participation,
        "attendance_percentage": attendance,
        "feedback_text": feedback,
        "sentiment": labels,
    })

def validate_data(df):
    required = {
        "student_id", "total_classes", "late_count", "commute_minutes",
        "prior_gpa", "study_hours", "participation_score",
        "attendance_percentage", "feedback_text", "sentiment"
    }
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Dataset cannot be empty.")
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df.student_id.isna().any() or df.student_id.duplicated().any():
        raise ValueError("student_id must be present and unique.")
    numeric = ["total_classes", "late_count", "commute_minutes", "prior_gpa",
               "study_hours", "participation_score", "attendance_percentage"]
    if df[numeric].isna().any().any():
        raise ValueError("Numeric columns cannot contain missing values.")
    if not np.isfinite(df[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Numeric columns must be finite.")
    if (df[["total_classes", "late_count", "commute_minutes", "study_hours"]] < 0).any().any():
        raise ValueError("Counts and durations cannot be negative.")
    if not df.attendance_percentage.between(0, 100).all():
        raise ValueError("attendance_percentage must be between 0 and 100.")
    if df.feedback_text.isna().any() or (df.feedback_text.astype(str).str.strip() == "").any():
        raise ValueError("feedback_text cannot be empty.")
    if not set(df.sentiment.unique()).issubset(set(TEXT)):
        raise ValueError("Unsupported sentiment label.")
    return True
