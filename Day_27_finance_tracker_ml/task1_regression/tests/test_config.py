import json

import pytest

from fintrack_reg.config import load_settings
from fintrack_reg.errors import ConfigError


def test_defaults_load():
    s = load_settings()
    assert s.n_records == 75000


def test_env_overrides_file(monkeypatch):
    monkeypatch.setenv("FINTRACK_REG_N_RECORDS", "123")
    assert load_settings().n_records == 123


def test_cli_override_beats_env(monkeypatch):
    monkeypatch.setenv("FINTRACK_REG_N_RECORDS", "123")
    assert load_settings(overrides={"n_records": 456}).n_records == 456


def test_missing_config_file_errors(tmp_path):
    with pytest.raises(ConfigError):
        load_settings(tmp_path / "nope.json")


def test_unknown_key_errors(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"bogus": 1}))
    with pytest.raises(ConfigError):
        load_settings(p)


def test_invalid_json_errors(tmp_path):
    p = tmp_path / "c.json"
    p.write_text("{not json")
    with pytest.raises(ConfigError):
        load_settings(p)


def test_non_numeric_value_errors(monkeypatch):
    monkeypatch.setenv("FINTRACK_REG_N_RECORDS", "abc")
    with pytest.raises(ConfigError):
        load_settings()


@pytest.mark.parametrize("bad", [{"test_size": 0}, {"test_size": 1}, {"n_records": 5}, {"seed": -1}])
def test_out_of_range_errors(bad):
    with pytest.raises(ConfigError):
        load_settings(overrides=bad)
