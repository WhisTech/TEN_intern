"""Settings: defaults < JSON file < environment variables < CLI overrides.

Environment variables use the prefix FINTRACK_SENT_ (e.g. FINTRACK_SENT_MODEL=svm).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields
from pathlib import Path

from .errors import ConfigError

ENV_PREFIX = "FINTRACK_SENT_"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "settings.json"
VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR"}
VALID_MODELS = {"svm", "tree", "both"}


@dataclass(frozen=True)
class Settings:
    n_records: int = 75000
    seed: int = 42
    test_size: float = 0.2
    min_records: int = 50
    max_records: int = 1_000_000
    max_input_mb: int = 200
    max_text_chars: int = 1000
    min_per_class: int = 5
    model: str = "both"
    tfidf_max_features: int = 20000
    svm_c: float = 1.0
    tree_max_features: int = 3000
    tree_max_depth: int = 30
    tree_min_samples_leaf: int = 5
    label_noise: float = 0.03
    output_dir: str = "outputs"
    log_level: str = "INFO"

    def validate(self) -> None:
        if self.min_records < 30:
            raise ConfigError("min_records must be >= 30")
        if self.max_records < self.min_records:
            raise ConfigError("max_records must be >= min_records")
        if not (self.min_records <= self.n_records <= self.max_records):
            raise ConfigError(
                f"n_records={self.n_records} must be between "
                f"{self.min_records} and {self.max_records}"
            )
        if not (0.0 < self.test_size < 1.0):
            raise ConfigError("test_size must be between 0 and 1 (exclusive)")
        if self.seed < 0:
            raise ConfigError("seed must be >= 0")
        if self.max_input_mb <= 0 or self.max_text_chars <= 0:
            raise ConfigError("max_input_mb and max_text_chars must be > 0")
        if self.min_per_class < 2:
            raise ConfigError("min_per_class must be >= 2 (needed for a stratified split)")
        if self.model.lower() not in VALID_MODELS:
            raise ConfigError(f"model must be one of {sorted(VALID_MODELS)}")
        if self.tfidf_max_features < 10 or self.tree_max_features < 10:
            raise ConfigError("max_features settings must be >= 10")
        if self.svm_c <= 0:
            raise ConfigError("svm_c must be > 0")
        if self.tree_max_depth < 1 or self.tree_min_samples_leaf < 1:
            raise ConfigError("tree_max_depth and tree_min_samples_leaf must be >= 1")
        if not (0.0 <= self.label_noise < 0.5):
            raise ConfigError("label_noise must be in [0, 0.5)")
        if self.log_level.upper() not in VALID_LOG_LEVELS:
            raise ConfigError(f"log_level must be one of {sorted(VALID_LOG_LEVELS)}")
        if not self.output_dir.strip():
            raise ConfigError("output_dir must not be empty")


def load_settings(path=None, overrides=None) -> Settings:
    data = {f.name: f.default for f in fields(Settings)}
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH

    if cfg_path.exists():
        try:
            file_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot read config file {cfg_path}: {exc}") from exc
        if not isinstance(file_data, dict):
            raise ConfigError("Config file must contain a JSON object")
        unknown = set(file_data) - set(data)
        if unknown:
            raise ConfigError(f"Unknown setting(s) in config file: {sorted(unknown)}")
        data.update(file_data)
    elif path:
        raise ConfigError(f"Config file not found: {cfg_path}")

    for f in fields(Settings):
        env_val = os.environ.get(ENV_PREFIX + f.name.upper())
        if env_val is not None:
            data[f.name] = env_val

    if overrides:
        data.update({k: v for k, v in overrides.items() if v is not None})

    for f in fields(Settings):
        caster = type(f.default)
        try:
            data[f.name] = caster(data[f.name])
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"Invalid value for '{f.name}': {data[f.name]!r}") from exc

    data["model"] = data["model"].lower()
    settings = Settings(**data)
    settings.validate()
    return settings
