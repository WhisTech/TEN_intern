import pytest

from fintrack_sent.config import load_settings
from fintrack_sent.data import generate_notes, validate_dataframe
from fintrack_sent.errors import ConfigError
from fintrack_sent.model import build_model, kinds_for, predict_notes, train_and_evaluate
from fintrack_sent.timing import Timings


def _run(model="both", n=3000, seed=3):
    s = load_settings(overrides={"model": model, "n_records": n, "seed": seed})
    df = validate_dataframe(generate_notes(n, seed), 50, 10000, 1000, 5)
    return train_and_evaluate(df, s, Timings())


def test_both_models_beat_baseline():
    _, res = _run("both")
    base = res["baseline_majority_class_accuracy"]
    for kind in ("svm", "tree"):
        assert res["models"][kind]["accuracy"] > max(0.7, base + 0.2)


def test_single_model_only():
    models, res = _run("svm")
    assert list(models) == ["svm"] and list(res["models"]) == ["svm"]


def test_metrics_structure():
    _, res = _run("tree")
    m = res["models"]["tree"]
    assert {"accuracy", "macro_f1", "per_class", "confusion_matrix"} <= set(m)
    assert len(m["confusion_matrix"]["rows_true_cols_pred"]) == 3


def test_split_sizes():
    _, res = _run("svm", n=1000)
    assert res["n_train"] + res["n_test"] == 1000


def test_deterministic():
    a = _run("svm", seed=5)[1]["models"]["svm"]["accuracy"]
    b = _run("svm", seed=5)[1]["models"]["svm"]["accuracy"]
    assert a == b


def test_predict_notes_helper():
    models, _ = _run("svm")
    out = predict_notes(models["svm"], ["terrible service refund pending", "great deal love it"])
    assert out[0] == "negative" and out[1] == "positive"


def test_predict_notes_rejects_bad_input():
    models, _ = _run("svm", n=500)
    with pytest.raises(ValueError):
        predict_notes(models["svm"], "just a string")
    with pytest.raises(ValueError):
        predict_notes(models["svm"], [])


def test_unknown_kind():
    s = load_settings()
    with pytest.raises(ConfigError):
        build_model("forest", s)
    with pytest.raises(ConfigError):
        kinds_for("forest")
