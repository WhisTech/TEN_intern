import pytest
from job_board.data import generate_jobs

@pytest.fixture
def sample_jobs():
    return generate_jobs(100, seed=3)
