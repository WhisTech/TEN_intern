import pandas as pd
import pytest
from job_board.data import generate_jobs, write_jobs_csv, read_jobs_csv

def test_generation_is_deterministic():
    pd.testing.assert_frame_equal(generate_jobs(20, 9), generate_jobs(20, 9))

def test_generation_rejects_invalid_size():
    with pytest.raises(ValueError):
        generate_jobs(0)

def test_csv_round_trip(tmp_path, sample_jobs):
    path = tmp_path / "jobs.csv"
    write_jobs_csv(sample_jobs, path, batch_size=17)
    loaded = read_jobs_csv(path)
    assert len(loaded) == len(sample_jobs)
    assert loaded.job_id.is_unique
