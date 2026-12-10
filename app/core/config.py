from __future__ import annotations

import os
from pathlib import Path
import tempfile
from threading import Lock

import yaml

_CONFIG_WRITE_LOCK = Lock()
CURRENT_SCHEMA_VERSION = 1

DICT_SECTIONS: frozenset[str] = frozenset({
    "model",
    "calibration",
    "quantization",
    "output",
    "target",
    "hardware",
    "optimize",
    "compile",
    "parser",
    "inputs",
    "outputs",
    "project",
    "profile",
    "analytics",
})


class ConfigConflictError(RuntimeError):
    """Raised when saving a config whose on-disk mtime/revision changed since it was loaded."""


def validate_config_schema(data: object, source: str = "<config>") -> dict:
    """
    Validate that `data` is a dictionary with well-typed top-level sections and scalar fields.
    Returns the validated dictionary or raises `ValueError`.
    """
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(
            f"Invalid configuration in {source}: expected a YAML mapping (dict), got {type(data).__name__}."
        )

    for key, val in data.items():
        if key in DICT_SECTIONS and val is not None and not isinstance(val, dict):
            raise ValueError(
                f"Invalid configuration in {source}: section '{key}' must be a mapping (dict), got {type(val).__name__}."
            )

    quant = data.get("quantization")
    if isinstance(quant, dict):
        for bw_key in ("weights_bitwidth", "act_bitwidth", "float_bitwidth"):
            bw_val = quant.get(bw_key)
            if bw_val is not None and (isinstance(bw_val, bool) or not isinstance(bw_val, int) or bw_val <= 0):
                raise ValueError(
                    f"Invalid configuration in {source}: 'quantization.{bw_key}' must be a positive integer, got {bw_val!r}."
                )

    cal = data.get("calibration")
    if isinstance(cal, dict):
        num_samples = cal.get("num_samples")
        if num_samples is not None and (
            isinstance(num_samples, bool) or not isinstance(num_samples, (int, float)) or int(num_samples) <= 0
        ):
            raise ValueError(
                f"Invalid configuration in {source}: 'calibration.num_samples' must be a positive number, got {num_samples!r}."
            )

    return data


def load_config(path: str) -> dict:
    """Load and validate a YAML configuration file and return a dict."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return validate_config_schema(raw, source=str(path))


def save_config(
    config: dict,
    path: str,
    *,
    expected_mtime_ns: int | None = None,
    merge_key: str | None = None,
) -> int:
    """
    Atomically write the validated config dict to a YAML file via a temp file + `os.replace`.

    - If `expected_mtime_ns` is provided and differs from the file's current `st_mtime_ns`:
      - When `merge_key` is set, reloads the latest on-disk config, applies `merge_key` from `config`,
        updates `config` in-place, and writes the merged dict so concurrent single-field edits do not clobber each other.
      - When `merge_key` is None, raises `ConfigConflictError`.
    - Returns the new `st_mtime_ns` of the saved file.
    """
    validate_config_schema(config, source=str(path))
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with _CONFIG_WRITE_LOCK:
        if expected_mtime_ns is not None and config_path.is_file():
            current_mtime_ns = config_path.stat().st_mtime_ns
            if current_mtime_ns != expected_mtime_ns:
                if merge_key:
                    try:
                        with config_path.open("r", encoding="utf-8") as existing_f:
                            latest = validate_config_schema(yaml.safe_load(existing_f), source=str(path))
                        new_val = get_nested(config, merge_key)
                        set_nested(latest, merge_key, new_val)
                        config.clear()
                        config.update(latest)
                    except Exception:
                        pass
                else:
                    raise ConfigConflictError(
                        f"Configuration file {path} was modified by another session "
                        f"(expected mtime_ns={expected_mtime_ns}, actual={current_mtime_ns})."
                    )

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
            return config_path.stat().st_mtime_ns
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise


def get_nested(d: dict, dotted_key: str):
    """Retrieve a value from a nested dict using a dotted key."""
    if not isinstance(d, dict):
        return None
    current = d
    for k in dotted_key.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(k)
    return current


def set_nested(d: dict, dotted_key: str, value) -> None:
    """Set a value in a nested dict using a dotted key, coercing non-dict intermediate nodes to dicts."""
    if not isinstance(d, dict):
        raise ValueError(f"Expected dict in set_nested, got {type(d).__name__}.")
    keys = [k for k in dotted_key.split(".") if k]
    if not keys:
        return
    current = d
    for k in keys[:-1]:
        nxt = current.get(k)
        if not isinstance(nxt, dict):
            nxt = {}
            current[k] = nxt
        current = nxt
    current[keys[-1]] = value
