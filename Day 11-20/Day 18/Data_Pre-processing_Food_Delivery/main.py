
import json
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import csr_matrix, save_npz

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent


class IQRClipper(BaseEstimator, TransformerMixin):

    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        q1 = np.percentile(X, 25, axis=0)
        q3 = np.percentile(X, 75, axis=0)

        iqr = q3 - q1

        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr

        return self

    def transform(self, X):
        return np.clip(X, self.lower_, self.upper_)

    # Preserve feature names after outlier clipping
    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)



def load_data(config):

    file_path = BASE_DIR / config["input_file"]

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names found.")

    target = config["target"]

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")

    df = df.drop_duplicates()

    if df[target].isna().any():
        raise ValueError("Target contains missing values.")

    df[target] = pd.to_numeric(df[target], errors="coerce")

    df = df.dropna(subset=[target])

    if not np.isfinite(df[target]).all():
        raise ValueError("Target contains infinite values.")

    # Remove identifier column
    df = df.drop(columns=["order_id"], errors="ignore")

    X = df.drop(columns=[target])
    y = df[target]

    if X.empty or len(X) < 10:
        raise ValueError("Insufficient training data.")

    if X.isna().all().any():
        raise ValueError("A feature contains only missing values.")

    print(f"Clean records: {len(df):,}")
    print(f"Input features: {X.shape[1]}")

    return X, y


def build_preprocessor(X, config):

    numeric_cols = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    transformers = []

    if numeric_cols:

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("outlier", IQRClipper(config["outlier_factor"])),
            ("scaler", StandardScaler())
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numeric_cols)
        )

    if categorical_cols:

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="constant",
                fill_value="missing"
            )),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=config["min_category_frequency"]
            ))
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_cols)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


def preprocess(config):

    start_time = time.perf_counter()

    X, y = load_data(config)

    # Split before fitting preprocessing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["test_size"],
        random_state=config["random_state"]
    )

    preprocessor = build_preprocessor(X_train, config)

    # Fit on training data only
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    output_dir = BASE_DIR / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save processed datasets
    save_npz(
        output_dir / "X_train.npz",
        csr_matrix(X_train_processed)
    )

    save_npz(
        output_dir / "X_test.npz",
        csr_matrix(X_test_processed)
    )

    y_train.to_csv(output_dir / "y_train.csv", index=False)
    y_test.to_csv(output_dir / "y_test.csv", index=False)

    # Save reusable preprocessing pipeline
    joblib.dump(
        preprocessor,
        output_dir / "preprocessor.joblib"
    )

    # Save processed feature names
    feature_names = preprocessor.get_feature_names_out()

    pd.Series(feature_names, name="feature").to_csv(
        output_dir / "feature_names.csv",
        index=False
    )

    elapsed = time.perf_counter() - start_time

    # Save execution report
    report = {
        "total_records": len(X),
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "original_features": X.shape[1],
        "processed_features": len(feature_names),
        "training_shape": list(X_train_processed.shape),
        "testing_shape": list(X_test_processed.shape),
        "processing_time_seconds": round(elapsed, 3)
    }

    with open(output_dir / "report.json", "w") as file:
        json.dump(report, file, indent=4)

    print("\nPreprocessing completed!")
    print("-" * 35)
    print(f"Training records: {len(X_train):,}")
    print(f"Testing records: {len(X_test):,}")
    print(f"Processed features: {len(feature_names)}")
    print(f"Processing time: {elapsed:.3f} seconds")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":

    try:
        with open(BASE_DIR / "config.json", "r") as file:
            config = json.load(file)

        preprocess(config)

    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"Error: {error}")
        raise SystemExit(1)
