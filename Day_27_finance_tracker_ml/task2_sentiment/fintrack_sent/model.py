"""SVM (LinearSVC) and Decision Tree sentiment classifiers on TF-IDF features."""
from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .config import Settings
from .data import LABELS
from .errors import ConfigError
from .timing import Timings


def build_model(kind: str, s: Settings) -> Pipeline:
    if kind == "svm":
        return Pipeline([
            ("tfidf", TfidfVectorizer(max_features=s.tfidf_max_features, ngram_range=(1, 2),
                                      sublinear_tf=True, lowercase=True)),
            ("clf", LinearSVC(C=s.svm_c, random_state=s.seed, dual="auto")),
        ])
    if kind == "tree":
        return Pipeline([
            ("tfidf", TfidfVectorizer(max_features=s.tree_max_features, lowercase=True)),
            ("clf", DecisionTreeClassifier(max_depth=s.tree_max_depth,
                                           min_samples_leaf=s.tree_min_samples_leaf,
                                           random_state=s.seed)),
        ])
    raise ConfigError(f"Unknown model kind: {kind!r}")


def kinds_for(setting: str):
    if setting == "both":
        return ["svm", "tree"]
    if setting in ("svm", "tree"):
        return [setting]
    raise ConfigError(f"Unknown model setting: {setting!r}")


def evaluate(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0)),
        "per_class": classification_report(y_true, y_pred, labels=LABELS,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": {
            "labels": LABELS,
            "rows_true_cols_pred": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        },
    }


def train_and_evaluate(df, s: Settings, timings: Timings):
    """Returns (models dict, results dict)."""
    with timings.measure("split"):
        X_train, X_test, y_train, y_test = train_test_split(
            df["text"], df["label"], test_size=s.test_size,
            random_state=s.seed, stratify=df["label"],
        )

    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    results = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "baseline_majority_class_accuracy": float(accuracy_score(y_test, baseline.predict(X_test))),
        "models": {},
    }
    models = {}
    for kind in kinds_for(s.model):
        model = build_model(kind, s)
        with timings.measure(f"{kind}_fit"):
            model.fit(X_train, y_train)
        with timings.measure(f"{kind}_predict"):
            pred = model.predict(X_test)
        with timings.measure(f"{kind}_evaluate"):
            results["models"][kind] = evaluate(y_test, pred)
        models[kind] = model
    return models, results


def predict_notes(model, notes):
    """Convenience helper: classify a list of transaction notes."""
    if isinstance(notes, str) or not notes:
        raise ValueError("notes must be a non-empty list of strings")
    return [str(p) for p in model.predict(list(notes))]
