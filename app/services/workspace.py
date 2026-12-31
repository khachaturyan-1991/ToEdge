"""
Vendor workspace rules without any UI code.

These functions hold the decisions the vendor page used to make inside its closures: which
SDK version is active, which fields are visible or missing, and whether an export may start.
Both the classic NiceGUI page and the `/api/v1` JSON API call them, so the two UIs cannot drift.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import json

from app.core.config import get_nested, load_config, save_config, set_nested
from app.core.docker_runner import check_vendor_image, list_installed_vendor_versions
from app.core.history_db import PROJECT_ROOT
from app.core.image_builder import is_supported_sdk_version
from app.core.model_inputs import inspect_inputs, local_model_path
from app.vendors.base import VendorAdapter

DEFAULT_HAILO_MODEL_SCRIPT = PROJECT_ROOT / "vendor_containers" / "hailo" / "cmon" / "model_script.alls"


@dataclass
class Workspace:
    """A vendor's active configuration together with the SDK version it resolves to."""

    adapter: VendorAdapter
    config: dict
    config_path: str
    docker_version: str
    version_options: list[str]
    installed_versions: list[str]
    load_warning: str | None = None
    config_mtime_ns: int | None = None
    notices: list[str] = field(default_factory=list)


def open_workspace(adapter: VendorAdapter, *, persist: bool = True) -> Workspace:
    """
    Load the vendor's active config (falling back to its template) and pin the SDK version.

    The saved `docker_version` is kept when that version is installed, otherwise the newest
    installed version is selected. Version-dependent defaults are applied and, with
    `persist=True`, written back so the worker sees the same config the UI shows.
    """
    config_path = str(adapter.active_config_path)
    load_warning: str | None = None
    try:
        config = load_config(config_path)
    except FileNotFoundError:
        config = load_config(str(adapter.config_template_path))
    except ValueError as exc:
        load_warning = f"Active config was malformed ({exc}); loaded default template."
        config = load_config(str(adapter.config_template_path))

    installed = list_installed_vendor_versions(adapter.image_repo())
    saved_ver = str(config.get("docker_version") or "").strip()
    if installed:
        active_ver = saved_ver if saved_ver in installed else installed[0]
        version_options = list(installed)
    else:
        active_ver = saved_ver or adapter.default_image_version()
        version_options = [active_ver]

    if saved_ver != active_ver and installed:
        config["docker_version"] = active_ver
    else:
        config.setdefault("docker_version", active_ver)
    adapter.apply_config_defaults(config, docker_version=active_ver)
    adapter.on_docker_version_change(config, active_ver)

    ws = Workspace(
        adapter=adapter,
        config=config,
        config_path=config_path,
        docker_version=active_ver,
        version_options=version_options,
        installed_versions=list(installed),
        load_warning=load_warning,
    )
    if persist:
        ws.config_mtime_ns = save_config(config, config_path)
    return ws


def image_notice(ws: Workspace) -> str | None:
    """Return a warning about the selected SDK image (missing or outside the tested baseline)."""
    cfg_for_img = ws.config if ws.config.get("docker_version") or not ws.docker_version else {**ws.config, "docker_version": ws.docker_version}
    target_image = ws.adapter.resolve_docker_image(cfg_for_img)
    image_warning = check_vendor_image(target_image)
    if image_warning:
        return image_warning
    if not is_supported_sdk_version(ws.adapter.slug, ws.docker_version):
        return (
            f"Experimental SDK version '{ws.docker_version}' selected for {ws.adapter.name} "
            "(outside the tested baseline)."
        )
    return None


def field_value(adapter: VendorAdapter, config: dict, fdef: dict, docker_version: str | None) -> object:
    """Return a field's configured value, or its (version-aware) default when it was never set."""
    key = fdef["key"]
    value = get_nested(config, key)
    if value is None and not adapter._has_explicit_key(config, key):
        value = adapter.default_for_field(fdef, docker_version=docker_version)
    return value


def _matches(actual: object, expected: object) -> bool:
    if isinstance(expected, (list, tuple, set, frozenset)):
        return actual in expected
    return actual == expected


def _eval_rule(config: dict, rule: object, *, mode: str) -> bool:
    if callable(rule):
        return bool(rule(config))
    if isinstance(rule, (tuple, list)) and len(rule) == 2 and isinstance(rule[0], str):
        return _matches(get_nested(config, rule[0]), rule[1])
    if isinstance(rule, (tuple, list)) and all(
        callable(r) or (isinstance(r, (tuple, list)) and len(r) == 2 and isinstance(r[0], str)) for r in rule
    ):
        checks = (
            bool(r(config)) if callable(r) else _matches(get_nested(config, r[0]), r[1])
            for r in rule
        )
        return all(checks) if mode == "all" else any(checks)
    return mode == "all"


def is_field_visible(config: dict, fdef: dict) -> bool:
    """Evaluate a field's `visible_when=(key, expected)` or list of rules (AND) against `config`."""
    rule = fdef.get("visible_when")
    if rule is None:
        return True
    return _eval_rule(config, rule, mode="all")


def is_field_disabled(config: dict, fdef: dict) -> bool:
    """Evaluate a field's `disabled_when=(key, expected)` or list of rules (OR) against `config`."""
    rule = fdef.get("disabled_when")
    if rule is None:
        return False
    return _eval_rule(config, rule, mode="any")


def field_warning(config: dict, fdef: dict) -> str | None:
    """Evaluate a field's `warning_when=(key, expected, message)` rule or callable against `config`."""
    rule = fdef.get("warning_when")
    if callable(rule):
        msg = rule(config)
        return str(msg) if msg else None
    if isinstance(rule, (tuple, list)) and len(rule) == 3 and _matches(get_nested(config, rule[0]), rule[1]):
        return str(rule[2])
    return None


def missing_required_labels(adapter: VendorAdapter, config: dict, docker_version: str | None) -> list[str]:
    """Labels of required fields that are empty (optional fields are skipped)."""
    missing: list[str] = []
    for fdef in adapter.config_fields:
        if fdef.get("optional") and not fdef.get("required", False):
            continue
        value = field_value(adapter, config, fdef, docker_version)
        if value is None or (isinstance(value, str) and not value.strip()):
            missing.append(fdef["label"])
    return missing


def has_required_model_script(adapter: VendorAdapter, config: dict) -> bool:
    """True unless the vendor needs a `.alls` model script and the configured one is missing or empty."""
    if not any(f.get("key") == "optimize.model_script" for f in adapter.config_fields):
        return True
    raw_script = str(get_nested(config, "optimize.model_script") or "").strip()
    if not raw_script:
        return True
    try:
        script_path = local_model_path(adapter.cmon_dir, raw_script)
    except ValueError:
        return False
    if script_path.is_file() and script_path.stat().st_size > 0:
        return True
    if raw_script == "model_script.alls":
        return DEFAULT_HAILO_MODEL_SCRIPT.is_file() and DEFAULT_HAILO_MODEL_SCRIPT.stat().st_size > 0
    return False


def configured_model_path(config: dict) -> str:
    return str((config.get("model") or {}).get("path") or "").strip()


def model_error(adapter: VendorAdapter, config: dict) -> str | None:
    """
    Validate the configured model's inputs for this vendor.

    Uses the inputs stored in the config, or inspects the file (cached by file metadata) when
    they are missing. Returns None when there is no model yet; that case is a readiness reason.
    """
    model_path = configured_model_path(config)
    if not model_path:
        return None
    inputs = (config.get("model") or {}).get("inputs") or []
    if not inputs:
        try:
            inputs = inspect_inputs(local_model_path(adapter.cmon_dir, model_path))
        except Exception as exc:  # invalid or unreadable model
            return f"Model inspection failed: {exc}"
    return adapter.input_error(inputs)


def export_block_reason(
    adapter: VendorAdapter,
    config: dict,
    docker_version: str | None,
    current_model_error: str | None,
    image_check: Callable[[str], str | None] | None = None,
) -> str | None:
    """Return the first reason an export cannot start, or None when it is ready.

    ``image_check`` defaults to :func:`check_vendor_image`; callers with their own
    (patchable) reference pass it so both interfaces judge readiness identically.
    """
    current_path = configured_model_path(config)
    if not current_path:
        return "Upload an ONNX model to enable export."
    try:
        model_file = local_model_path(adapter.cmon_dir, current_path)
    except ValueError as exc:
        return str(exc)
    if not model_file.is_file():
        return f"Configured ONNX model not found: {current_path}"
    if current_model_error:
        return current_model_error
    missing = missing_required_labels(adapter, config, docker_version)
    if missing:
        return f"Required fields needed: {', '.join(missing)}"
    cfg_err = adapter.config_error(config)
    if cfg_err:
        return cfg_err
    if not has_required_model_script(adapter, config):
        return "Upload a Hailo model script (.alls) to enable export."
    selected_ver = str(config.get("docker_version") or "").strip() or docker_version
    cfg_for_img = config if config.get("docker_version") or not selected_ver else {**config, "docker_version": selected_ver}
    target_image = adapter.resolve_docker_image(cfg_for_img)
    return (image_check or check_vendor_image)(target_image)


def coerce_field_value(value: object) -> object:
    """Text inputs carry JSON lists as strings (e.g. `[0.5, 0.5, 0.5]`); decode those."""
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return value
    return value


def apply_field_change(ws: Workspace, key: str, value: object) -> dict[str, object]:
    changes = _stage_field_change(ws, key, value)
    ws.config_mtime_ns = save_config(
        ws.config, ws.config_path, expected_mtime_ns=ws.config_mtime_ns,
        merge_key=key if len(changes) == 1 else None,
    )
    return changes


def apply_upload_fields(ws: Workspace, values: dict[str, object]) -> None:
    """Save file selection and parsed dependent settings together or fail the upload."""
    for key, value in values.items():
        _stage_field_change(ws, key, value)
    ws.config_mtime_ns = save_config(ws.config, ws.config_path, expected_mtime_ns=ws.config_mtime_ns)


def _stage_field_change(ws: Workspace, key: str, value: object) -> dict[str, object]:
    """
    Set `key` in the workspace config, run the field's dependent updates in memory.

    Returns every key that changed (including dependents) mapped to its new value. Raises
    `KeyError` for unknown keys so the API never writes arbitrary paths into the config.
    """
    adapter = ws.adapter
    fields_by_key = {f["key"]: f for f in adapter.config_fields}
    if key != "docker_version" and key not in fields_by_key:
        raise KeyError(key)

    changes: dict[str, object] = {}

    def _set(k: str, v: object) -> None:
        set_nested(ws.config, k, v)
        changes[k] = v

    new_value = coerce_field_value(value)
    _set(key, new_value)
    if key == "docker_version":
        chosen = str(new_value or "").strip() or ws.docker_version
        if ws.installed_versions and chosen not in ws.installed_versions:
            raise ValueError(f"SDK version '{chosen}' is not installed.")
        ws.docker_version = chosen
        for dep_key, (_allowed, selected) in adapter.on_docker_version_change(ws.config, chosen).items():
            _set(dep_key, selected)
    else:
        side_fn = fields_by_key[key].get("on_change_updates")
        if callable(side_fn):
            for extra_key, extra_val in (side_fn(new_value) or {}).items():
                if extra_key != key:
                    _set(extra_key, extra_val)

    return changes


def serialize_fields(ws: Workspace) -> list[dict]:
    """Describe the vendor's config fields, with resolved values, options, visibility and warnings."""
    adapter, config = ws.adapter, ws.config
    template = adapter.load_template_defaults()
    out: list[dict] = []
    for fdef in adapter.config_fields:
        ftype = fdef["type"]
        value = _jsonable(field_value(adapter, config, fdef, ws.docker_version))
        default = _jsonable(adapter.default_for_field(fdef, template_cfg=template, docker_version=ws.docker_version))
        options_fn = fdef.get("options_for_version")
        options = list(options_fn(ws.docker_version)) if callable(options_fn) else list(fdef.get("options") or [])
        option_labels = fdef.get("option_labels") or {}
        level_labels = fdef.get("level_labels") or {}
        entry = {
            "key": fdef["key"],
            "label": fdef["label"],
            "type": ftype,
            "help": fdef.get("help") or "",
            "section": fdef.get("section", "General"),
            "advanced": bool(fdef.get("advanced", False)),
            "required": not (fdef.get("optional") and not fdef.get("required", False)),
            "options": [
                {"value": opt, "label": str(option_labels.get(opt, opt))}
                for opt in options
            ],
            "min": fdef.get("min"),
            "max": fdef.get("max"),
            "step": fdef.get("step"),
            "level_labels": {str(k): str(v) for k, v in level_labels.items()},
            "accept": fdef.get("accept"),
            "placeholder": fdef.get("placeholder"),
            "value": value,
            "default": default,
            "modified": ftype not in _NON_RESETTABLE_TYPES and not _same_value(value, default),
            "visible": is_field_visible(config, fdef),
            "disabled": is_field_disabled(config, fdef),
            "warning": field_warning(config, fdef),
        }
        if ftype == "checkbox":
            entry["checked_value"] = fdef.get("checked_value", True)
            entry["unchecked_value"] = fdef.get("unchecked_value", False)
        out.append(entry)
    return out


# Uploads and panels have no meaningful "default" to reset to.
_NON_RESETTABLE_TYPES = frozenset({"file", "folder", "analytics_panel"})


def _same_value(a: object, b: object) -> bool:
    """Equality for config values: empty equals unset, and 8 equals 8.0."""
    if a in (None, "") and b in (None, ""):
        return True
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return float(a) == float(b)
    return a == b


def _jsonable(value: object) -> object:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)


def count_modified_advanced(ws: Workspace) -> int:
    """Number of advanced fields that differ from their defaults."""
    try:
        return int(ws.adapter.count_modified_advanced_fields(ws.config))
    except Exception:
        return 0
