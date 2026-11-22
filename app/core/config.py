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
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)


def get_nested(d: dict, dotted_key: str):
    """Retrieve a value from a nested dict using a dotted key."""
    current = d
    for k in dotted_key.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(k)
    return current


def set_nested(d: dict, dotted_key: str, value) -> None:
    """Set a value in a nested dict using a dotted key."""
    keys = dotted_key.split(".")
    current = d
    for k in keys[:-1]:
        current = current.setdefault(k, {})
    current[keys[-1]] = value
