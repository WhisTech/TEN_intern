import pytest

from portal.config import load_settings
from portal.errors import ConfigError


def test_defaults_are_60k_records():
    s = load_settings({})
    assert s.records == 60_000 and s.gen_backend == "hf"


def test_env_overrides():
    s = load_settings({"PORTAL_EPOCHS": "5", "PORTAL_USE_SYNTHETIC": "true", "PORTAL_HIDDEN": "64,32"})
    assert s.epochs == 5 and s.use_synthetic and s.hidden_sizes == (64, 32)


@pytest.mark.parametrize(
    "env",
    [
        {"PORTAL_EPOCHS": "abc"},
        {"PORTAL_EPOCHS": "0"},
        {"PORTAL_LR": "5"},
        {"PORTAL_USE_SYNTHETIC": "maybe"},
        {"PORTAL_HIDDEN": "0,5"},
        {"PORTAL_HIDDEN": "a,b"},
        {"PORTAL_GEN_BACKEND": "gpt5"},
        {"PORTAL_HF_MODEL": "https://evil.example/model"},
        {"PORTAL_HF_MODEL": "../../etc/passwd"},
        {"PORTAL_RECORDS": "2000000", "PORTAL_MAX_RECORDS": "1000"},
    ],
)
def test_bad_settings_rejected(env):
    with pytest.raises(ConfigError):
        load_settings(env)
