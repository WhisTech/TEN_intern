"""Linear regression training + evaluation (MSE and friends)."""
from __future__ import annotations

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, TARGET
from .timing import Timings


def _metrics(y_true, y_pred) -> dict:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mse": mse,
        "rmse": mse ** 0.5,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_and_evaluate(df, test_size: float, seed: int, timings: Timings):
    """Train LinearRegression and a mean-baseline; return (pipeline, results dict)."""
    X, y = df[FEATURES], df[TARGET]

    with timings.measure("split"):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed
        )

    model = Pipeline([("scale", StandardScaler()), ("linreg", LinearRegression())])
    with timings.measure("fit"):
        model.fit(X_train, y_train)
    with timings.measure("predict"):
        pred = model.predict(X_test)
    with timings.measure("evaluate"):
        test_metrics = _metrics(y_test, pred)
        baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
        baseline_metrics = _metrics(y_test, baseline.predict(X_test))
        train_metrics = _metrics(y_train, model.predict(X_train))

    linreg = model.named_steps["linreg"]
    scale = model.named_steps["scale"]
    results = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test": test_metrics,
        "train": train_metrics,
        "baseline_mean_predictor": baseline_metrics,
        "coefficients_standardised": {
            name: float(c) for name, c in zip(FEATURES, linreg.coef_)
        },
        "intercept": float(linreg.intercept_),
        "feature_means": {n: float(m) for n, m in zip(FEATURES, scale.mean_)},
    }
    return model, results
