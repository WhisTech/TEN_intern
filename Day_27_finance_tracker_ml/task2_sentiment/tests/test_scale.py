"""75,000-record scale test. Run with:  pytest -m slow -s"""
import pytest

from fintrack_sent.config import load_settings
from fintrack_sent.pipeline import run_pipeline


@pytest.mark.slow
def test_handles_75000_records():
    settings = load_settings(overrides={"n_records": 75000, "model": "both"})
    _, summary = run_pipeline(settings)
    assert summary["n_records"] == 75000
    assert summary["timings_seconds"]["total"] < 600  # generous ceiling
    print("75k timings:", summary["timings_seconds"])
