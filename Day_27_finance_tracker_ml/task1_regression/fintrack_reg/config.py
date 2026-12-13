"""Settings: defaults < JSON file < environment variables < CLI overrides.

Environment variables use the prefix FINTRACK_REG_ (e.g. FINTRACK_REG_N_RECORDS=1000).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields
from pathlib import Path

from .errors import ConfigError

ENV_PREFIX = "FINTRACK_REG_"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "settings.json"
VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR"}


@dataclass(frozen=True)
class Settings:
    n_records: int = 75000
    seed: int = 42
    test_size: float = 0.2
    min_records: int = 50
    max_records: int = 1_000_000
    max_input_mb: int = 200
    output_dir: str = "outputs"
    log_level: str = "INFO"

    def validate(self) -> None:
        if self.min_records < 10:
            raise ConfigError("min_records must be >= 10")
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
        if self.max_input_mb <= 0:
            raise ConfigError("max_input_mb must be > 0")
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

    settings = Settings(**data)
    settings.validate()
    return settings
