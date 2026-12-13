from fintrack_reg.data import generate_data, validate_dataframe
from fintrack_reg.model import train_and_evaluate
from fintrack_reg.timing import Timings


def _run(seed=3):
    df = validate_dataframe(generate_data(2000, seed), 50, 10000)
    return train_and_evaluate(df, 0.2, seed, Timings())


def test_metrics_present_and_sane():
    _, res = _run()
    assert set(res["test"]) == {"mse", "rmse", "mae", "r2"}
    assert res["test"]["mse"] > 0
    assert res["test"]["r2"] > 0.9


def test_beats_baseline():
    _, res = _run()
    assert res["test"]["mse"] < res["baseline_mean_predictor"]["mse"]


def test_split_sizes():
    _, res = _run()
    assert res["n_train"] + res["n_test"] == 2000
    assert res["n_test"] == 400


def test_deterministic_with_seed():
    assert _run(5)[1]["test"]["mse"] == _run(5)[1]["test"]["mse"]


def test_model_predicts_one_row():
    model, _ = _run()
    import pandas as pd

    row = pd.DataFrame(
        [{"area_sqft": 1000, "bedrooms": 2, "bathrooms": 2, "age_years": 5, "distance_center_km": 5}]
    )
    assert model.predict(row).shape == (1,)
