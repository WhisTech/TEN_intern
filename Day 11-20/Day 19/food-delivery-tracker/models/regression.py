import time
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["distance_km", "preparation_time_min", "partner_experience_years"]
CATEGORICAL_FEATURES = ["traffic_level", "weather"]
TARGET = "delivery_time_min"
REQUIRED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]


def train_and_evaluate(csv_path, random_state=42, test_size=0.2):
    """Train a leakage-safe regression pipeline and return metrics and timings."""
    df = pd.read_csv(csv_path)
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Regression dataset is missing columns: {missing}")
    if df.empty:
        raise ValueError("Regression dataset is empty.")
    if df[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("Regression dataset contains missing values.")
    if (df[NUMERIC_FEATURES] < 0).any().any():
        raise ValueError("Numeric input features must be non-negative.")
    if (df[TARGET] <= 0).any():
        raise ValueError("Delivery time must be greater than zero.")

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression()),
    ])

    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_seconds = time.perf_counter() - start

    start = time.perf_counter()
    predictions = model.predict(X_test)
    prediction_seconds = time.perf_counter() - start

    mse = mean_squared_error(y_test, predictions)
    return {
        "records": int(len(df)),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "mae_minutes": float(mean_absolute_error(y_test, predictions)),
        "mse": float(mse),
        "rmse_minutes": float(mse ** 0.5),
        "r2": float(r2_score(y_test, predictions)),
        "training_seconds": training_seconds,
        "prediction_seconds": prediction_seconds,
    }
