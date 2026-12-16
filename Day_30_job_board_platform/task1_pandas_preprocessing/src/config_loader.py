import json
import os
from pathlib import Path
from typing import Any, Dict
from .exceptions import ConfigValidationError, SecurityViolationError


def resolve_safe_path(base_dir: Path, target_path: str) -> Path:
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / target_path).resolve()
    if base_resolved != candidate and base_resolved not in candidate.parents:
        raise SecurityViolationError(f"Path traversal blocked: {target_path}")
    return candidate


def load_settings(config_path: Path, project_root: Path) -> Dict[str, Any]:
    safe_cfg = resolve_safe_path(project_root, str(config_path))
    if not safe_cfg.exists():
        raise ConfigValidationError(f"Config file not found: {safe_cfg}")
    try:
        with safe_cfg.open("r", encoding="utf-8") as f:
            cfg = json.load(f)
    except json.JSONDecodeError as exc:
        raise ConfigValidationError(f"Invalid JSON config: {exc}") from exc

    if not isinstance(cfg, dict):
        raise ConfigValidationError("Configuration root must be a JSON object.")

    env_records = os.getenv("JOBBOARD_NUM_RECORDS")
    if env_records is not None:
        try:
            cfg["data"]["num_records"] = int(env_records)
        except ValueError as exc:
            raise ConfigValidationError("JOBBOARD_NUM_RECORDS must be an integer") from exc

    split = cfg.get("split", {})
    ratio_sum = round(
        float(split.get("train_ratio", 0))
        + float(split.get("val_ratio", 0))
        + float(split.get("test_ratio", 0)),
        6,
    )
    if ratio_sum != 1.0:
        raise ConfigValidationError(f"Split ratios must sum to 1.0, got {ratio_sum}")
    return cfg
