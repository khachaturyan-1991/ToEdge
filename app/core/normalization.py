"""Shared RGB [0, 255]-scale input normalization presets, parsing, and validation."""

from __future__ import annotations

import json
import math

import numpy as np

DEFAULT_NORMALIZATION_PRESET = "zero_one"

NORMALIZATION_PRESETS: dict[str, tuple[list[float], list[float]] | None] = {
    "zero_one": ([0.0, 0.0, 0.0], [255.0, 255.0, 255.0]),
    "imagenet": ([123.675, 116.28, 103.53], [58.395, 57.12, 57.375]),
    "neg_one_one": ([127.5, 127.5, 127.5], [127.5, 127.5, 127.5]),
    "caffe": ([123.675, 116.28, 103.53], [1.0, 1.0, 1.0]),
    "clip": ([122.771, 116.746, 104.094], [68.501, 66.632, 70.323]),
    "none": None,
    "custom": None,
}

NORMALIZATION_PRESET_LABELS: dict[str, str] = {
    "zero_one": "[0, 1] — YOLO",
    "imagenet": "ImageNet — PyTorch/timm",
    "neg_one_one": "[-1, 1] — MobileNet/TF/ViT",
    "caffe": "Mean-only — Caffe/VGG/SSD",
    "clip": "CLIP / OpenCLIP",
    "none": "None — no on-chip normalization",
    "custom": "Custom",
}


def parse_rgb_float_triplet(value: object) -> list[float] | None:
    """
    Parse an RGB `[v0, v1, v2]` triplet (3-element list/tuple, JSON array string,
    or comma-separated string) into 3 finite floats, or return `None` if invalid.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        if s.startswith("["):
            try:
                loaded = json.loads(s)
            except (json.JSONDecodeError, ValueError):
                return None
            if not isinstance(loaded, list):
                return None
            items: list[object] = loaded
        else:
            items = [part.strip() for part in s.split(",")]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return None

    if len(items) != 3:
        return None

    parsed: list[float] = []
    for item in items:
        if isinstance(item, bool) or item is None:
            return None
        if isinstance(item, str) and not item.strip():
            return None
        try:
            fval = float(item)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fval):
            return None
        parsed.append(fval)
    return parsed


def match_normalization_preset(
    mean: object,
    std: object,
    tol: float = 1e-3,
) -> str:
    """Return the matching preset key for `(mean, std)` within `tol`, or `'custom'`."""
    parsed_mean = parse_rgb_float_triplet(mean)
    parsed_std = parse_rgb_float_triplet(std)
    if parsed_mean is None or parsed_std is None:
        return "custom"

    for preset_key, preset_vals in NORMALIZATION_PRESETS.items():
        if preset_vals is None:
            continue
        p_mean, p_std = preset_vals
        if all(abs(a - b) <= tol for a, b in zip(parsed_mean, p_mean)) and all(
            abs(a - b) <= tol for a, b in zip(parsed_std, p_std)
        ):
            return preset_key
    return "custom"


def validate_normalization_config(norm_cfg: dict | None) -> str | None:
    """
    Validate an `optimize.normalization` / `calibration.normalization` dict.
    Returns an actionable error message string when invalid, or `None` when valid.
    """
    if norm_cfg is None:
        return None
    if not isinstance(norm_cfg, dict):
        return "Input normalization configuration must be a YAML mapping (dict)."

    raw_preset = norm_cfg.get("preset")
    preset = (
        str(raw_preset if raw_preset is not None else DEFAULT_NORMALIZATION_PRESET).strip()
        or DEFAULT_NORMALIZATION_PRESET
    )
    if preset not in NORMALIZATION_PRESETS:
        return (
            f"Unsupported input normalization preset '{preset}' "
            f"(expected one of {', '.join(NORMALIZATION_PRESETS)})."
        )

    if preset == "custom":
        parsed_mean = parse_rgb_float_triplet(norm_cfg.get("mean"))
        if parsed_mean is None:
            return (
                "Custom input normalization requires 'mean' to contain 3 finite numbers "
                "(e.g. [123.675, 116.28, 103.53])."
            )
        parsed_std = parse_rgb_float_triplet(norm_cfg.get("std"))
        if parsed_std is None:
            return (
                "Custom input normalization requires 'std' to contain 3 finite numbers > 0 "
                "(e.g. [58.395, 57.12, 57.375])."
            )
        if any(v <= 0.0 for v in parsed_std):
            return "Custom input normalization requires every 'std' value to be > 0."

    return None


def resolve_normalization_params(
    norm_cfg: dict | None,
) -> tuple[str, list[float] | None, list[float] | None]:
    """
    Resolve `(preset, mean, std)` from `norm_cfg` (defaulting to `'zero_one'` when omitted).

    - Returns `('none', None, None)` when `preset == 'none'`.
    - Returns `(preset, [m0, m1, m2], [s0, s1, s2])` otherwise.
    - Raises `ValueError` if `norm_cfg` is invalid.
    """
    err = validate_normalization_config(norm_cfg)
    if err is not None:
        raise ValueError(err)

    cfg = norm_cfg or {}
    raw_preset = cfg.get("preset")
    preset = (
        str(raw_preset if raw_preset is not None else DEFAULT_NORMALIZATION_PRESET).strip()
        or DEFAULT_NORMALIZATION_PRESET
    )
    if preset == "none":
        return "none", None, None

    if preset == "custom":
        parsed_mean = parse_rgb_float_triplet(cfg.get("mean"))
        parsed_std = parse_rgb_float_triplet(cfg.get("std"))
        assert parsed_mean is not None and parsed_std is not None
        return "custom", list(parsed_mean), list(parsed_std)

    preset_vals = NORMALIZATION_PRESETS[preset]
    assert preset_vals is not None
    return preset, list(preset_vals[0]), list(preset_vals[1])


def apply_normalization(
    arr: np.ndarray,
    norm_cfg: dict | None = None,
    *,
    color_format: str = "rgb",
) -> np.ndarray:
    """
    Apply `norm_cfg` (`(x - mean) / std` on `[0, 255]` scale) to a channels-last `(..., 3)` array.

    - For `preset == "none"`, returns `arr.astype(np.float32)` in `[0, 255]` without dividing by `255.0`.
    - When `color_format == "bgr"`, reorders RGB-labeled `mean` and `std` to BGR before normalizing.
    - When `norm_cfg` is `None` or empty, defaults to `zero_one` (`x / 255.0`).
    """
    preset, mean, std = resolve_normalization_params(norm_cfg)
    arr_f = np.asarray(arr, dtype=np.float32)
    if preset == "none" or mean is None or std is None:
        return np.ascontiguousarray(arr_f, dtype=np.float32)

    if str(color_format or "rgb").strip().lower() == "bgr":
        mean = list(reversed(mean))
        std = list(reversed(std))

    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray((arr_f - mean_arr) / std_arr, dtype=np.float32)


def normalization_config_fields(
    prefix: str,
    none_warning: str,
    *,
    section: str = "Calibration",
    icon: str = "tune",
    advanced: bool = True,
) -> list[dict]:
    """
    Build the 3 UI field descriptors for `<prefix>.preset`, `<prefix>.mean`,
    and `<prefix>.std`.
    """
    clean_prefix = prefix.strip().rstrip(".")
    preset_key = f"{clean_prefix}.preset"
    mean_key = f"{clean_prefix}.mean"
    std_key = f"{clean_prefix}.std"

    def _on_preset_change(selected: object) -> dict[str, object]:
        key = str(selected or "").strip()
        preset_vals = NORMALIZATION_PRESETS.get(key)
        if preset_vals is not None:
            return {
                mean_key: list(preset_vals[0]),
                std_key: list(preset_vals[1]),
            }
        if key == "none":
            return {
                mean_key: [],
                std_key: [],
            }
        return {}

    return [
        {
            "key": preset_key,
            "label": "Input Normalization",
            "type": "select",
            "options": list(NORMALIZATION_PRESETS.keys()),
            "option_labels": dict(NORMALIZATION_PRESET_LABELS),
            "default": DEFAULT_NORMALIZATION_PRESET,
            "required": False,
            "advanced": advanced,
            "warning_when": (preset_key, "none", none_warning),
            "on_change_updates": _on_preset_change,
            "help": "RGB [0, 255]-scale input normalization applied during model compilation.",
            "section": section,
            "icon": icon,
        },
        {
            "key": mean_key,
            "label": "Normalization Mean (RGB)",
            "type": "text",
            "default": [0.0, 0.0, 0.0],
            "optional": True,
            "required": False,
            "advanced": advanced,
            "visible_when": (preset_key, "custom"),
            "help": "3 RGB channel means on [0, 255] scale (e.g. [123.675, 116.28, 103.53]).",
            "section": section,
            "icon": icon,
        },
        {
            "key": std_key,
            "label": "Normalization Std (RGB)",
            "type": "text",
            "default": [255.0, 255.0, 255.0],
            "optional": True,
            "required": False,
            "advanced": advanced,
            "visible_when": (preset_key, "custom"),
            "help": "3 positive RGB channel standard deviations on [0, 255] scale (e.g. [58.395, 57.12, 57.375]).",
            "section": section,
            "icon": icon,
        },
    ]
