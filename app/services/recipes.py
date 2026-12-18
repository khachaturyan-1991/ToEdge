"""Exportable/importable conversion recipes for workspaces and history runs."""
from __future__ import annotations

import copy
import json
from typing import Any

import yaml

from app.core.config import get_nested, load_config, save_config, set_nested
from app.core.workspace_paths import is_approved_artifact_path
from app.services.workspace import Workspace, field_value
from app.vendors import get_vendor_adapter
from app.vendors.base import VendorAdapter

RECIPE_VERSION = 1

EXCLUDED_RECIPE_KEYS: frozenset[str] = frozenset(
    {
        "model.path",
        "model.inputs",
        "calibration.directory",
        "inputs.onnx",
        "inputs.calibration.path",
        "output._base_directory",
        "output.directory",
    }
)
_EXCLUDED_FIELD_TYPES: frozenset[str] = frozenset({"folder", "analytics_panel"})


def _jsonable(value: object) -> object:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)


def allowed_recipe_keys(adapter: VendorAdapter) -> set[str]:
    """Return the set of declarative config_fields keys permitted in a recipe for `adapter`."""
    return {
        f["key"]
        for f in adapter.config_fields
        if f.get("key")
        and f["key"] not in EXCLUDED_RECIPE_KEYS
        and f.get("type") not in _EXCLUDED_FIELD_TYPES
    }


def build_recipe(adapter: VendorAdapter, config: dict) -> dict[str, Any]:
    """Build a sanitized, portable recipe dict from `config` for `adapter`."""
    cfg = config if isinstance(config, dict) else {}
    docker_version = str(cfg.get("docker_version") or "").strip() or adapter.default_image_version()

    settings: dict[str, Any] = {}
    for fdef in adapter.config_fields:
        key = fdef.get("key")
        if not key or key in EXCLUDED_RECIPE_KEYS or fdef.get("type") in _EXCLUDED_FIELD_TYPES:
            continue
        val = field_value(adapter, cfg, fdef, docker_version)
        settings[key] = _jsonable(val)

    recipe: dict[str, Any] = {
        "recipe_version": RECIPE_VERSION,
        "vendor": adapter.slug,
    }
    if docker_version:
        recipe["docker_version"] = docker_version
    recipe["settings"] = settings
    return recipe


def dump_recipe_yaml(recipe: dict[str, Any]) -> str:
    """Serialize a recipe dict to clean YAML."""
    return yaml.safe_dump(recipe, sort_keys=False, allow_unicode=True)


def parse_recipe_bytes(raw: bytes) -> dict[str, Any]:
    """Parse uploaded YAML or JSON recipe bytes into a dict."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Recipe file must be UTF-8 encoded YAML or JSON.") from exc
    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid recipe YAML/JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Recipe must be a YAML/JSON object.")
    return parsed


def _flatten_settings(raw_settings: dict[str, Any], allowed: set[str], prefix: str = "") -> dict[str, Any]:
    """Accept flat dotted keys or nested dicts and flatten into `{dotted_key: value}`."""
    flat: dict[str, Any] = {}
    for k, v in raw_settings.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError("Recipe settings keys must be non-empty strings.")
        full = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict) and full not in allowed:
            flat.update(_flatten_settings(v, allowed, prefix=full))
        else:
            flat[full] = v
    return flat


def validate_and_merge_recipe(
    adapter: VendorAdapter,
    current_config: dict,
    recipe: dict[str, Any],
) -> dict:
    """Validate `recipe` against `adapter` and merge into a copy of `current_config` without touching local paths."""
    if recipe.get("recipe_version") != RECIPE_VERSION:
        raise ValueError(f"Unsupported recipe_version: {recipe.get('recipe_version')!r} (expected {RECIPE_VERSION}).")

    vendor = str(recipe.get("vendor") or "").strip().lower()
    if vendor != adapter.slug:
        raise ValueError(f"Recipe is for vendor '{vendor or 'unknown'}', expected '{adapter.slug}'.")

    allowed_extra = {"recipe_version", "vendor", "docker_version", "settings"}
    unknown_top = set(recipe.keys()) - allowed_extra
    if unknown_top:
        raise ValueError(f"Unknown top-level recipe field(s): {', '.join(sorted(unknown_top))}.")

    merged = copy.deepcopy(current_config) if isinstance(current_config, dict) else {}

    if "docker_version" in recipe and recipe["docker_version"] is not None:
        dv = str(recipe["docker_version"]).strip()
        supported_fn = getattr(adapter, "supported_image_versions", None)
        avail = list(supported_fn()) if callable(supported_fn) else []
        if avail and dv and dv not in avail and dv != adapter.default_image_version():
            raise ValueError(f"Unsupported docker_version '{dv}' for {adapter.slug} (available: {', '.join(avail)}).")
        if dv:
            merged["docker_version"] = dv

    raw_settings = recipe.get("settings")
    if raw_settings is None:
        raw_settings = {}
    if not isinstance(raw_settings, dict):
        raise ValueError("Recipe 'settings' must be a mapping.")

    allowed = allowed_recipe_keys(adapter)
    flat_settings = _flatten_settings(raw_settings, allowed)
    for key, val in flat_settings.items():
        if key in EXCLUDED_RECIPE_KEYS or key not in allowed:
            raise ValueError(f"Disallowed or unknown recipe setting: '{key}'.")
        set_nested(merged, key, copy.deepcopy(val))

    err = adapter.config_error(merged)
    if err:
        raise ValueError(err)

    return merged


def apply_recipe(ws: Workspace, raw: bytes | dict[str, Any]) -> Workspace:
    """Validate and apply a recipe to `ws`, saving `config.yaml` atomically while preserving local paths."""
    recipe = parse_recipe_bytes(raw) if isinstance(raw, (bytes, bytearray)) else raw
    if not isinstance(recipe, dict):
        raise ValueError("Recipe must be a mapping.")
    merged = validate_and_merge_recipe(ws.adapter, ws.config, recipe)
    ws.config.clear()
    ws.config.update(merged)
    ws.docker_version = str(ws.config.get("docker_version") or "").strip() or ws.adapter.default_image_version()
    ws.config_mtime_ns = save_config(
        ws.config,
        ws.config_path,
        expected_mtime_ns=ws.config_mtime_ns,
    )
    return ws


def _legacy_job_config_path(rec: dict):
    """Locate `output/.jobs/<run_id>/config.yaml` for a history row that predates `recipe_json`."""
    run_id = str(rec.get("id") or "").strip()
    vendor_slug = str(rec.get("vendor_slug") or "").strip()
    if not run_id or not vendor_slug or "/" in run_id or "\\" in run_id or ".." in run_id:
        return None
    adapter = get_vendor_adapter(vendor_slug)
    if adapter is None:
        return None
    candidate = adapter.cmon_dir / "output" / ".jobs" / run_id / "config.yaml"
    try:
        if (
            candidate.is_file()
            and not candidate.is_symlink()
            and is_approved_artifact_path(candidate, extra_roots=(adapter.cmon_dir,))
        ):
            return candidate
    except OSError:
        return None
    return None


def has_history_recipe(rec: dict) -> bool:
    """Return True if a recipe is stored in `recipe_json` or recoverable from the run's job snapshot."""
    if isinstance(rec.get("recipe_json"), str) and rec["recipe_json"].strip():
        return True
    return _legacy_job_config_path(rec) is not None


def resolve_history_recipe(rec: dict) -> dict[str, Any] | None:
    """Return the parsed recipe dict for a history record, falling back to its job snapshot config."""
    raw_recipe = rec.get("recipe_json")
    if isinstance(raw_recipe, str) and raw_recipe.strip():
        try:
            parsed = json.loads(raw_recipe)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, TypeError):
            pass
    cfg_path = _legacy_job_config_path(rec)
    if cfg_path is None:
        return None
    adapter = get_vendor_adapter(str(rec.get("vendor_slug") or ""))
    if adapter is None:
        return None
    try:
        cfg = load_config(str(cfg_path))
        return build_recipe(adapter, cfg)
    except Exception:
        return None
