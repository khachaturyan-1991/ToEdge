import os
from pathlib import Path
import tempfile
from threading import Lock

import yaml

_CONFIG_WRITE_LOCK = Lock()


def load_config(path: str) -> dict:
    """Load a YAML configuration file and return a dict."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_config(config: dict, path: str) -> None:
    """Atomically write the config dict to a YAML file via a temp file + os.replace."""
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with _CONFIG_WRITE_LOCK:
        fd, tmp_name = tempfile.mkstemp(
            dir=str(config_path.parent),
            prefix=f".{config_path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                yaml.safe_dump(config, f, sort_keys=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, config_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise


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
