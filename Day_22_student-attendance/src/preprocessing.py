
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config.settings import (
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN,
    TEST_SIZE, RANDOM_SEED, OUTLIER_IQR_FACTOR,
)

REQUIRED_COLUMNS = {
    "student_id", "department", "year", "course_type", "total_classes",
    "late_count", "commute_minutes", "prior_gpa",
    "attendance_percentage", "at_risk",
}

def validate_data(df):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input dataset is empty.")
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df["student_id"].isna().any() or df["student_id"].duplicated().any():
        raise ValueError("student_id must be present and unique.")
    if not df["attendance_percentage"].dropna().between(0, 100).all():
        raise ValueError("attendance_percentage must be between 0 and 100.")
    for col in ["total_classes", "late_count", "commute_minutes"]:
        values = pd.to_numeric(df[col], errors="coerce").dropna()
        if (values < 0).any():
            raise ValueError(f"{col} cannot contain negative values.")
    if not set(df[TARGET_COLUMN].dropna().unique()).issubset({0, 1}):
        raise ValueError("at_risk must contain only 0 or 1.")
    return True

def _fit_iqr_limits(train_df):
    limits = {}
    for col in NUMERIC_FEATURES:
        series = pd.to_numeric(train_df[col], errors="coerce")
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        limits[col] = (
            float(q1 - OUTLIER_IQR_FACTOR * iqr),
            float(q3 + OUTLIER_IQR_FACTOR * iqr),
        )
    return limits

def preprocess_data(df):
    """Split first, then fit imputation/outlier limits on training data only."""
    validate_data(df)

    # ID and attendance_percentage are excluded from model features.
    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_columns].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    missing_before = {
        col: int(X_train[col].isna().sum() + X_test[col].isna().sum())
        for col in feature_columns
    }

    # Learn imputation values only from training data.
    numeric_medians = X_train[NUMERIC_FEATURES].median().fillna(0)
    categorical_modes = {}
    for col in CATEGORICAL_FEATURES:
        mode = X_train[col].mode(dropna=True)
        categorical_modes[col] = mode.iloc[0] if not mode.empty else "Unknown"

    for frame in (X_train, X_test):
        for col in NUMERIC_FEATURES:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(numeric_medians[col])
        for col in CATEGORICAL_FEATURES:
            frame[col] = frame[col].fillna(categorical_modes[col]).astype(str)

    # Fit outlier thresholds on train only; apply the same thresholds to test.
    limits = _fit_iqr_limits(X_train)
    outliers_capped = {}
    for col, (lower, upper) in limits.items():
        outliers_capped[col] = int(((X_train[col] < lower) | (X_train[col] > upper)).sum()
                                   + ((X_test[col] < lower) | (X_test[col] > upper)).sum())
        X_train[col] = X_train[col].clip(lower, upper)
        X_test[col] = X_test[col].clip(lower, upper)

    # One-hot encode categories and make train/test columns identical.
    X_train = pd.get_dummies(X_train, columns=CATEGORICAL_FEATURES, dtype=int)
    X_test = pd.get_dummies(X_test, columns=CATEGORICAL_FEATURES, dtype=int)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    summary = {
        "input_records": int(len(df)),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "missing_values_before_imputation": missing_before,
        "numeric_medians_from_training_data": {
            key: float(value) for key, value in numeric_medians.items()
        },
        "outlier_limits_from_training_data": {
            key: [float(value[0]), float(value[1])] for key, value in limits.items()
        },
        "outlier_values_capped": outliers_capped,
        "encoded_feature_count": int(X_train.shape[1]),
        "target_column": TARGET_COLUMN,
        "excluded_from_features": ["student_id", "attendance_percentage"],
    }

    train_output = X_train.reset_index(drop=True)
    train_output[TARGET_COLUMN] = y_train.reset_index(drop=True)
    test_output = X_test.reset_index(drop=True)
    test_output[TARGET_COLUMN] = y_test.reset_index(drop=True)
    return train_output, test_output, summary
