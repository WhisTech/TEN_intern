import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
import pytest
from finance_tracker import (
    make_transactions,
    numpy_analysis,
    summarize,
    validate_transactions,
)


def test_65000_records():
    df = make_transactions(65000)
    assert len(df) == 65000
    assert summarize(df)["records"] == 65000
    assert numpy_analysis(df)["feature_shape"] == (65000, 3)

def test_reproducible():
    pd.testing.assert_frame_equal(make_transactions(10, 7), make_transactions(10, 7))

def test_rejects_empty():
    with pytest.raises(ValueError):
        validate_transactions(pd.DataFrame(columns=["date", "category", "amount", "type"]))

def test_rejects_negative_amount():
    df = make_transactions(3)
    df.loc[0, "amount"] = -1
    with pytest.raises(ValueError):
        validate_transactions(df)

def test_rejects_bad_type():
    df = make_transactions(3)
    df.loc[0, "type"] = "unknown"
    with pytest.raises(ValueError):
        validate_transactions(df)

def test_rejects_missing_column():
    with pytest.raises(ValueError):
        validate_transactions(pd.DataFrame({"amount": [10]}))

def test_invalid_record_count():
    with pytest.raises(ValueError):
        make_transactions(0)
