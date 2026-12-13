"""75,000-record scale test. Run with:  pytest -m slow"""
import pytest

from fintrack_reg.config import load_settings
from fintrack_reg.pipeline import run_pipeline


@pytest.mark.slow
def test_handles_75000_records():
    settings = load_settings(overrides={"n_records": 75000})
    _, summary = run_pipeline(settings)
    assert summary["n_records"] == 75000
    assert summary["timings_seconds"]["total"] < 120  # very generous ceiling
    print("75k timings:", summary["timings_seconds"])
