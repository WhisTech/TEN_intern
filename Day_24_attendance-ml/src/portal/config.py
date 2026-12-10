"""Settings live OUTSIDE the code: environment variables (PORTAL_*), see .env.example."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Mapping

from .errors import ConfigError

# Hub ids look like "org/name" or "name". Anything else (URLs, "..", spaces) is rejected.
_MODEL_ID = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}(/[A-Za-z0-9][\w.-]{0,95})?$")


@dataclass(frozen=True)
class Settings:
    records: int = 60_000
    max_records: int = 1_000_000
    seed: int = 42
    # MLP
    epochs: int = 3
    batch_size: int = 256
    lr: float = 1e-3
    hidden: str = "128,64"
    dropout: float = 0.1
    use_synthetic: bool = False
    # Transformer
    gen_backend: str = "hf"  # "hf" = HuggingFace pipeline, "stub" = offline template (tests/CI)
    hf_model: str = "distilgpt2"
    hf_revision: str = "main"
    hf_offline: bool = False
    max_new_tokens: int = 30
    gen_batch_size: int = 8
    bucket_size: int = 5  # attendance % is rounded to this step -> fewer unique prompts
    device: str = "auto"  # auto | cpu | cuda
    # Paths
    data_dir: str = "data"
    output_dir: str = "reports"

    @property
    def hidden_sizes(self) -> tuple[int, ...]:
        return tuple(int(x) for x in self.hidden.split(","))

    @property
    def out_path(self) -> Path:
        return Path(self.output_dir)


def _int(name: str, raw: str, lo: int, hi: int) -> int:
    try:
        val = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from None
    if not lo <= val <= hi:
        raise ConfigError(f"{name} must be between {lo} and {hi}, got {val}")
    return val


def _float(name: str, raw: str, lo: float, hi: float) -> float:
    try:
        val = float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from None
    if not lo <= val <= hi:
        raise ConfigError(f"{name} must be between {lo} and {hi}, got {val}")
    return val


def _bool(name: str, raw: str) -> bool:
    low = raw.strip().lower()
    if low in {"1", "true", "yes", "on"}:
        return True
    if low in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{name} must be true/false, got {raw!r}")


def _choice(name: str, raw: str, allowed: set[str]) -> str:
    if raw not in allowed:
        raise ConfigError(f"{name} must be one of {sorted(allowed)}, got {raw!r}")
    return raw


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build validated Settings from PORTAL_* variables. Unset variables keep defaults."""
    env = os.environ if env is None else env
    get = lambda key: env.get(f"PORTAL_{key.upper()}")  # noqa: E731
    d = Settings()
    kw: dict = {}

    if (v := get("records")) is not None:
        kw["records"] = _int("PORTAL_RECORDS", v, 1, 10_000_000)
    if (v := get("max_records")) is not None:
        kw["max_records"] = _int("PORTAL_MAX_RECORDS", v, 1, 10_000_000)
    if (v := get("seed")) is not None:
        kw["seed"] = _int("PORTAL_SEED", v, 0, 2**31 - 1)
    if (v := get("epochs")) is not None:
        kw["epochs"] = _int("PORTAL_EPOCHS", v, 1, 200)
    if (v := get("batch_size")) is not None:
        kw["batch_size"] = _int("PORTAL_BATCH_SIZE", v, 1, 65_536)
    if (v := get("lr")) is not None:
        kw["lr"] = _float("PORTAL_LR", v, 1e-6, 1.0)
    if (v := get("dropout")) is not None:
        kw["dropout"] = _float("PORTAL_DROPOUT", v, 0.0, 0.9)
    if (v := get("hidden")) is not None:
        if not re.fullmatch(r"\d{1,4}(,\d{1,4}){0,4}", v) or any(int(x) == 0 for x in v.split(",")):
            raise ConfigError(f"PORTAL_HIDDEN must look like '128,64' (1-5 positive ints), got {v!r}")
        kw["hidden"] = v
    if (v := get("use_synthetic")) is not None:
        kw["use_synthetic"] = _bool("PORTAL_USE_SYNTHETIC", v)
    if (v := get("gen_backend")) is not None:
        kw["gen_backend"] = _choice("PORTAL_GEN_BACKEND", v, {"hf", "stub"})
    if (v := get("hf_model")) is not None:
        # Local directories are allowed too; hub ids must match a strict pattern.
        if not (_MODEL_ID.fullmatch(v) or Path(v).is_dir()):
            raise ConfigError(f"PORTAL_HF_MODEL is not a valid hub id or local directory: {v!r}")
        kw["hf_model"] = v
    if (v := get("hf_revision")) is not None:
        if not re.fullmatch(r"[\w./-]{1,64}", v):
            raise ConfigError(f"PORTAL_HF_REVISION has invalid characters: {v!r}")
        kw["hf_revision"] = v
    if (v := get("hf_offline")) is not None:
        kw["hf_offline"] = _bool("PORTAL_HF_OFFLINE", v)
    if (v := get("max_new_tokens")) is not None:
        kw["max_new_tokens"] = _int("PORTAL_MAX_NEW_TOKENS", v, 1, 256)
    if (v := get("gen_batch_size")) is not None:
        kw["gen_batch_size"] = _int("PORTAL_GEN_BATCH_SIZE", v, 1, 512)
    if (v := get("bucket_size")) is not None:
        kw["bucket_size"] = _int("PORTAL_BUCKET_SIZE", v, 1, 50)
    if (v := get("device")) is not None:
        kw["device"] = _choice("PORTAL_DEVICE", v, {"auto", "cpu", "cuda"})
    if (v := get("data_dir")) is not None:
        kw["data_dir"] = v
    if (v := get("output_dir")) is not None:
        kw["output_dir"] = v

    settings = Settings(**{**{f.name: getattr(d, f.name) for f in fields(d)}, **kw})
    if settings.records > settings.max_records:
        raise ConfigError(f"PORTAL_RECORDS ({settings.records}) exceeds PORTAL_MAX_RECORDS ({settings.max_records})")
    return settings
