from pathlib import Path
import pytest
from day28.config import load_config


def test_config_loads():
    path = Path(__file__).parents[1] / "config.yaml"
    assert load_config(path)["mnist"]["training_records"] == 80000


def test_missing_config_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")
