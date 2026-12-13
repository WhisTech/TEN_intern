import json

import pytest

from fintrack_sent.config import load_settings
from fintrack_sent.errors import ConfigError


def test_defaults_load():
    s = load_settings()
    assert s.n_records == 75000 and s.model == "both"


def test_env_overrides_file(monkeypatch):
    monkeypatch.setenv("FINTRACK_SENT_MODEL", "svm")
    assert load_settings().model == "svm"


def test_cli_override_beats_env(monkeypatch):
    monkeypatch.setenv("FINTRACK_SENT_MODEL", "svm")
    assert load_settings(overrides={"model": "tree"}).model == "tree"


def test_model_is_case_insensitive(monkeypatch):
    monkeypatch.setenv("FINTRACK_SENT_MODEL", "SVM")
    assert load_settings().model == "svm"


def test_missing_config_file(tmp_path):
    with pytest.raises(ConfigError):
        load_settings(tmp_path / "nope.json")


def test_unknown_key(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"bogus": 1}))
    with pytest.raises(ConfigError):
        load_settings(p)


def test_invalid_json(tmp_path):
    p = tmp_path / "c.json"
    p.write_text("{oops")
    with pytest.raises(ConfigError):
        load_settings(p)


def test_non_numeric_env(monkeypatch):
    monkeypatch.setenv("FINTRACK_SENT_N_RECORDS", "abc")
    with pytest.raises(ConfigError):
        load_settings()


@pytest.mark.parametrize("bad", [
    {"model": "forest"}, {"test_size": 0}, {"test_size": 1}, {"n_records": 5},
    {"svm_c": 0}, {"label_noise": 0.6}, {"min_per_class": 1}, {"tree_max_depth": 0},
])
def test_out_of_range(bad):
    with pytest.raises(ConfigError):
        load_settings(overrides=bad)
