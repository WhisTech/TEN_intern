
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from config.settings import REGRESSION_FEATURES, TEST_SIZE, SEED
from src.data_generator import validate_data

def train_regression(df):
    validate_data(df)
    X = df[REGRESSION_FEATURES]
    y = df["attendance_percentage"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED
    )
    model = LinearRegression().fit(X_train, y_train)
    pred = model.predict(X_test)
    mse = float(mean_squared_error(y_test, pred))
    metrics = {
        "mse": mse, "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_test, pred)),
        "r2": float(r2_score(y_test, pred)),
        "train_records": len(X_train), "test_records": len(X_test)
    }
    output = pd.DataFrame({
        "actual_attendance": y_test.to_numpy(),
        "predicted_attendance": pred.round(2)
    }).reset_index(drop=True)
    return model, metrics, output

def train_sentiment(df):
    validate_data(df)
    x_train, x_test, y_train, y_test = train_test_split(
        df.feedback_text.astype(str), df.sentiment.astype(str),
        test_size=TEST_SIZE, random_state=SEED, stratify=df.sentiment
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, stop_words="english", max_features=1200,
            ngram_range=(1, 2)
        )),
        ("tree", DecisionTreeClassifier(
            max_depth=18, min_samples_leaf=2, random_state=SEED
        ))
    ])
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "classification_report": classification_report(
            y_test, pred, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_test, pred, labels=["Negative", "Neutral", "Positive"]
        ).tolist(),
        "labels_order": ["Negative", "Neutral", "Positive"],
        "train_records": len(x_train), "test_records": len(x_test)
    }
    output = pd.DataFrame({
        "feedback_text": x_test.reset_index(drop=True),
        "actual_sentiment": y_test.reset_index(drop=True),
        "predicted_sentiment": pred
    })
    return model, metrics, output
