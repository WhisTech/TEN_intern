
import pandas as pd
import pytest
from src.attendance import (
    attendance_summary,
    generate_attendance_data,
    validate_attendance_data,
)


def sample_data():
    return pd.DataFrame({
        "student_id": [1, 1, 2],
        "subject": ["MAT101", "PHY101", "MAT101"],
        "date": ["2026-01-01", "2026-01-01", "2026-01-01"],
        "status": ["Present", "Absent", "Late"],
    })


def test_generate_requested_record_count():
    df = generate_attendance_data(100, 7, 10, ["A", "B"], n_days=5)
    assert len(df) == 100
    assert not df.duplicated(["student_id", "subject", "date"]).any()


def test_generation_is_reproducible():
    a = generate_attendance_data(20, 10, 5, ["A"], n_days=4)
    b = generate_attendance_data(20, 10, 5, ["A"], n_days=4)
    pd.testing.assert_frame_equal(a, b)


def test_capacity_overflow_rejected():
    with pytest.raises(ValueError):
        generate_attendance_data(11, 1, 1, ["A"], n_days=10)


def test_valid_data_passes():
    validate_attendance_data(sample_data())


def test_missing_column_rejected():
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_attendance_data(sample_data().drop(columns=["status"]))


def test_null_value_rejected():
    df = sample_data()
    df.loc[0, "status"] = None
    with pytest.raises(ValueError, match="missing values"):
        validate_attendance_data(df)


def test_invalid_status_rejected():
    df = sample_data()
    df.loc[0, "status"] = "Unknown"
    with pytest.raises(ValueError, match="Invalid attendance statuses"):
        validate_attendance_data(df)


def test_duplicate_key_rejected():
    df = sample_data()
    df.loc[1, ["student_id", "subject", "date"]] = [1, "MAT101", "2026-01-01"]
    with pytest.raises(ValueError, match="Duplicate"):
        validate_attendance_data(df)


def test_invalid_date_rejected():
    df = sample_data()
    df.loc[0, "date"] = "not-a-date"
    with pytest.raises(ValueError, match="invalid dates"):
        validate_attendance_data(df)


def test_summary_counts_late_as_attended():
    result = attendance_summary(sample_data())
    assert result["overall_attendance_percentage"] == pytest.approx(66.6666667)
