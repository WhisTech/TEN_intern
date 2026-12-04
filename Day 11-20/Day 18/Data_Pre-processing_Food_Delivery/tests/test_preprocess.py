
import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path

# Add project root to Python import path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main

from main import IQRClipper, build_preprocessor, load_data


# Test 1: Outlier clipping
def test_iqr_clipping():

    data = np.array([[10], [12], [11], [13], [1000]])

    clipper = IQRClipper()
    result = clipper.fit_transform(data)

    assert result.max() < 1000


# Test 2: Feature names preservation
def test_feature_names():

    data = np.array([[10, 20], [12, 22], [11, 21]])

    clipper = IQRClipper()
    clipper.fit(data)

    names = clipper.get_feature_names_out(["distance", "rating"])

    assert list(names) == ["distance", "rating"]


# Test 3: Missing value handling
def test_missing_values():

    X = pd.DataFrame({
        "distance": [2, np.nan, 6, 8],
        "city": ["Mumbai", "Pune", np.nan, "Mumbai"]
    })

    config = {
        "outlier_factor": 1.5,
        "min_category_frequency": 1
    }

    processor = build_preprocessor(X, config)
    result = processor.fit_transform(X)

    assert not np.isnan(result).any()


# Test 4: Unknown categorical values
def test_unknown_category():

    X_train = pd.DataFrame({
        "distance": [2, 4, 6, 8],
        "city": ["Mumbai", "Pune", "Mumbai", "Pune"]
    })

    X_test = pd.DataFrame({
        "distance": [5],
        "city": ["Delhi"]
    })

    config = {
        "outlier_factor": 1.5,
        "min_category_frequency": 1
    }

    processor = build_preprocessor(X_train, config)
    processor.fit(X_train)

    result = processor.transform(X_test)

    assert result.shape[0] == 1


# Test 5: Duplicate removal
def test_duplicate_removal(tmp_path, monkeypatch):

    df = pd.DataFrame({
        "order_id": list(range(1, 11)) + [10],
        "distance_km": [5, 8, 6, 7, 9, 4, 3, 5, 6, 8, 8],
        "delivery_time_minutes": [20, 30, 25, 28, 35, 18, 15, 22, 26, 30, 30]
    })

    (tmp_path / "data").mkdir()

    df.to_csv(
        tmp_path / "data" / "test.csv",
        index=False
    )

    monkeypatch.setattr(main, "BASE_DIR", tmp_path)

    config = {
        "input_file": "data/test.csv",
        "target": "delivery_time_minutes"
    }

    X, y = load_data(config)

    assert len(X) == 10
    assert len(y) == 10
    assert "order_id" not in X.columns


# Test 6: Missing target validation
def test_missing_target(tmp_path, monkeypatch):

    df = pd.DataFrame({
        "distance_km": [5, 8, 10],
        "delivery_time_minutes": [20, np.nan, 30]
    })

    (tmp_path / "data").mkdir()

    df.to_csv(
        tmp_path / "data" / "test.csv",
        index=False
    )

    monkeypatch.setattr(main, "BASE_DIR", tmp_path)

    config = {
        "input_file": "data/test.csv",
        "target": "delivery_time_minutes"
    }

    with pytest.raises(ValueError):
        load_data(config)
