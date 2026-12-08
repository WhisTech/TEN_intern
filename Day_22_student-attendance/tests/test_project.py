
import pandas as pd
import pytest
from src.data_generator import generate_data
from src.preprocessing import preprocess_data, validate_data


def test_generator_creates_requested_rows():
    df = generate_data(100, 1)
    assert len(df) == 100

def test_generated_data_passes_validation():
    assert validate_data(generate_data(100, 2)) is True

def test_empty_data_is_rejected():
    with pytest.raises(ValueError):
        validate_data(pd.DataFrame())

def test_missing_column_is_rejected():
    df = generate_data(100, 3).drop(columns=["department"])
    with pytest.raises(ValueError):
        validate_data(df)

def test_preprocessing_splits_and_encodes():
    train, test, _summary = preprocess_data(generate_data(500, 4))
    assert len(train) + len(test) == 500
    assert "at_risk" in train.columns
    assert list(train.columns) == list(test.columns)
    assert train.isna().sum().sum() == 0
    assert test.isna().sum().sum() == 0

def test_invalid_attendance_percentage_is_rejected():
    df = generate_data(100, 5)
    df.loc[0, "attendance_percentage"] = 150
    with pytest.raises(ValueError):
        validate_data(df)
