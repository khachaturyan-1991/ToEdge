import yaml
from pathlib import Path


def load_config(path: str) -> dict:
    """Load a YAML configuration file and return a dict."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_config(config: dict, path: str) -> None:
    """Write the given config dict back to a YAML file nicely formatted."""
    config_path = Path(path)
    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
