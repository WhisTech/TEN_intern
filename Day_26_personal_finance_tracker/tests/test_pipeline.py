import pandas as pd
import pytest
from src.data_generator import generate_transactions
from src.preprocessing import clean_data, split_and_encode, validate_schema

def test_generator_creates_requested_rows():
    assert len(generate_transactions(250, 7)) == 250

def test_missing_required_column_rejected():
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_schema(pd.DataFrame({"amount": [10]}))

def test_cleaning_removes_duplicates_and_handles_missing():
    raw = generate_transactions(150, 9)
    cleaned = clean_data(raw)
    assert not cleaned.duplicated().any()
    assert cleaned["category"].notna().all()
    assert (cleaned["amount"] >= 0).all()

def test_invalid_essential_rows_removed():
    raw = generate_transactions(100, 5)
    raw.loc[0, "amount"] = -100
    raw.loc[1, "transaction_date"] = "not-a-date"
    cleaned = clean_data(raw)
    assert len(cleaned) <= len(raw) - 2

def test_split_sizes_and_encoding():
    cleaned = clean_data(generate_transactions(500, 10))
    train, test, X_train, X_test, y_train, y_test, bounds = split_and_encode(cleaned)
    assert len(X_train) + len(X_test) == len(cleaned)
    assert X_train.shape[1] == X_test.shape[1]
    assert set(X_train.columns) == set(X_test.columns)
    assert "amount" in bounds and "balance_after" in bounds

def test_invalid_split_rejected():
    cleaned = clean_data(generate_transactions(100, 2))
    with pytest.raises(ValueError, match="test_size"):
        split_and_encode(cleaned, test_size=1.0)

def test_outlier_clipping_uses_finite_bounds():
    cleaned = clean_data(generate_transactions(500, 3))
    train, test, *_rest, bounds = split_and_encode(cleaned)
    for col, (lo, hi) in bounds.items():
        assert train[col].between(lo, hi).all()
        assert test[col].between(lo, hi).all()
