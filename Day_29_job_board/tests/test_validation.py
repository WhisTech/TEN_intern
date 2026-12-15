import pytest
from job_board.validation import validate_jobs

def test_valid_data_passes(sample_jobs):
    validate_jobs(sample_jobs)

def test_duplicate_ids_fail(sample_jobs):
    sample_jobs.loc[1, "job_id"] = sample_jobs.loc[0, "job_id"]
    with pytest.raises(ValueError, match="unique"):
        validate_jobs(sample_jobs)

def test_invalid_salary_range_fails(sample_jobs):
    sample_jobs.loc[0, "salary_max"] = -1
    with pytest.raises(ValueError):
        validate_jobs(sample_jobs)

def test_missing_column_fails(sample_jobs):
    with pytest.raises(ValueError, match="Missing"):
        validate_jobs(sample_jobs.drop(columns=["title"]))

def test_null_required_value_fails(sample_jobs):
    sample_jobs.loc[0, "company"] = None
    with pytest.raises(ValueError, match="Null"):
        validate_jobs(sample_jobs)
