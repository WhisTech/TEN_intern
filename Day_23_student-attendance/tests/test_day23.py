
import pandas as pd
import pytest
from src.data_generator import generate_data, validate_data
from src.models import train_regression, train_sentiment

def test_generate_requested_rows():
    assert len(generate_data(90, 1)) == 90

def test_generated_data_is_valid():
    assert validate_data(generate_data(90, 2))

def test_empty_data_rejected():
    with pytest.raises(ValueError):
        validate_data(pd.DataFrame())

def test_missing_column_rejected():
    with pytest.raises(ValueError):
        validate_data(generate_data(90, 3).drop(columns=["feedback_text"]))

def test_regression_metrics_and_predictions():
    _, metrics, predictions = train_regression(generate_data(300, 4))
    assert metrics["mse"] >= 0
    assert len(predictions) > 0

def test_sentiment_predictions_are_valid():
    _, metrics, predictions = train_sentiment(generate_data(300, 5))
    assert 0 <= metrics["accuracy"] <= 1
    assert set(predictions.predicted_sentiment).issubset({"Positive", "Neutral", "Negative"})
