import numpy as np
import pandas as pd
import pytest

from fintrack_reg.data import REQUIRED_COLUMNS, generate_data, load_csv, validate_dataframe
from fintrack_reg.errors import DataValidationError


def good(n=100):
    return generate_data(n, seed=1)


def test_generate_shape_and_columns():
    df = good(200)
    assert len(df) == 200
    assert list(df.columns) == REQUIRED_COLUMNS


def test_generate_is_deterministic():
    pd.testing.assert_frame_equal(generate_data(50, 7), generate_data(50, 7))


def test_generate_rejects_zero():
    with pytest.raises(DataValidationError):
        generate_data(0)


def test_valid_data_passes():
    assert len(validate_dataframe(good(), 50, 1000)) == 100


def test_empty_dataframe():
    with pytest.raises(DataValidationError):
        validate_dataframe(pd.DataFrame(), 50, 1000)


def test_missing_column():
    with pytest.raises(DataValidationError, match="Missing"):
        validate_dataframe(good().drop(columns=["area_sqft"]), 50, 1000)


def test_too_few_rows():
    with pytest.raises(DataValidationError, match="at least"):
        validate_dataframe(good(60).head(10), 50, 1000)


def test_too_many_rows():
    with pytest.raises(DataValidationError, match="Too many"):
        validate_dataframe(good(100), 50, 80)


def test_nan_value():
    df = good()
    df.loc[3, "age_years"] = np.nan
    with pytest.raises(DataValidationError, match="missing or non-numeric"):
        validate_dataframe(df, 50, 1000)


def test_non_numeric_value():
    df = good().astype({"bedrooms": object})
    df.loc[0, "bedrooms"] = "three"
    with pytest.raises(DataValidationError):
        validate_dataframe(df, 50, 1000)


def test_infinite_value():
    df = good()
    df.loc[0, "area_sqft"] = np.inf
    with pytest.raises(DataValidationError):
        validate_dataframe(df, 50, 1000)


def test_negative_price():
    df = good()
    df.loc[0, "price_lakh"] = -5
    with pytest.raises(DataValidationError, match="below"):
        validate_dataframe(df, 50, 1000)


def test_zero_area():
    df = good()
    df.loc[0, "area_sqft"] = 0
    with pytest.raises(DataValidationError):
        validate_dataframe(df, 50, 1000)


def test_constant_target():
    df = good()
    df["price_lakh"] = 10.0
    with pytest.raises(DataValidationError, match="no variation"):
        validate_dataframe(df, 50, 1000)


def test_numeric_strings_are_accepted():
    df = good().astype(str)
    assert len(validate_dataframe(df, 50, 1000)) == 100


def test_load_csv_roundtrip(tmp_path):
    p = tmp_path / "d.csv"
    good().to_csv(p, index=False)
    assert len(load_csv(p, 10)) == 100


def test_load_csv_missing_file(tmp_path):
    with pytest.raises(DataValidationError, match="not found"):
        load_csv(tmp_path / "x.csv", 10)


def test_load_csv_wrong_extension(tmp_path):
    p = tmp_path / "d.txt"
    p.write_text("a,b\n1,2\n")
    with pytest.raises(DataValidationError, match=".csv"):
        load_csv(p, 10)


def test_load_csv_empty_file(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("")
    with pytest.raises(DataValidationError):
        load_csv(p, 10)


def test_load_csv_too_big(tmp_path):
    p = tmp_path / "d.csv"
    good().to_csv(p, index=False)
    with pytest.raises(DataValidationError, match="limit"):
        load_csv(p, 0.000001)
