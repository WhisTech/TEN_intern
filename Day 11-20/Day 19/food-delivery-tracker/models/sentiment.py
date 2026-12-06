import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

REQUIRED_COLUMNS = ["review_text", "sentiment"]


def train_and_evaluate(csv_path, random_state=42, test_size=0.2):
    """Train TF-IDF + LinearSVC; vectorizer is fitted only on training data."""
    df = pd.read_csv(csv_path)
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Sentiment dataset is missing columns: {missing}")
    if df.empty:
        raise ValueError("Sentiment dataset is empty.")
    if df[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("Sentiment dataset contains missing values.")
    df["review_text"] = df["review_text"].astype(str).str.strip()
    if (df["review_text"] == "").any():
        raise ValueError("Review text cannot be blank.")
    if df["sentiment"].nunique() < 2:
        raise ValueError("At least two sentiment classes are required.")

    X_train, X_test, y_train, y_test = train_test_split(
        df["review_text"], df["sentiment"], test_size=test_size,
        random_state=random_state, stratify=df["sentiment"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20_000, ngram_range=(1, 2),
                                  stop_words="english", min_df=2)),
        ("classifier", LinearSVC()),
    ])

    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_seconds = time.perf_counter() - start

    start = time.perf_counter()
    predictions = model.predict(X_test)
    prediction_seconds = time.perf_counter() - start

    labels = sorted(df["sentiment"].unique())
    return {
        "records": len(df),
        "train_records": len(X_train),
        "test_records": len(X_test),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
        "class_labels": labels,
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "training_seconds": training_seconds,
        "prediction_seconds": prediction_seconds,
    }
