"""Load project settings with explicit validation."""
from pathlib import Path
import yaml


def load_settings(path: str | Path = "config/settings.yaml") -> dict:
    settings_path = Path(path)
    if not settings_path.is_file():
        raise FileNotFoundError(f"Settings file not found: {settings_path}")
    with settings_path.open("r", encoding="utf-8") as handle:
        settings = yaml.safe_load(handle) or {}
    required = {"records", "seed", "output_csv", "report_json", "batch_size"}
    missing = required.difference(settings)
    if missing:
        raise ValueError(f"Missing settings: {', '.join(sorted(missing))}")
    if int(settings["records"]) <= 0 or int(settings["batch_size"]) <= 0:
        raise ValueError("records and batch_size must be positive")
    return settings
