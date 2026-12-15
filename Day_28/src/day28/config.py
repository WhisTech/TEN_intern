from pathlib import Path
import yaml


def load_config(path):
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML configuration: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Configuration root must be a YAML mapping.")
    mnist, transformer = data.get("mnist"), data.get("transformers")
    if not isinstance(mnist, dict) or not isinstance(transformer, dict):
        raise ValueError("Configuration must contain mnist and transformers mappings.")
    for key in ("training_records", "batch_size", "epochs"):
        value = mnist.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"mnist.{key} must be a positive integer.")
    lr = mnist.get("learning_rate")
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or lr <= 0:
        raise ValueError("mnist.learning_rate must be positive.")
    if not isinstance(transformer.get("model_name"), str) or not transformer["model_name"].strip():
        raise ValueError("transformers.model_name must be a non-empty string.")
    return data
