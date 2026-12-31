"""Hailo (Dataflow Compiler) vendor adapter."""

import json
import math
import os
import re
from pathlib import Path

from app.core.calibration_pipeline import CalibrationFormat
from app.core.model_inputs import validate_single_input
from app.core.normalization import (
    NORMALIZATION_PRESET_LABELS as HAILO_NORMALIZATION_LABELS,
    NORMALIZATION_PRESETS as HAILO_NORMALIZATION_PRESETS,
    match_normalization_preset,
    normalization_config_fields,
    parse_rgb_float_triplet,
    validate_normalization_config,
)
from app.core.workspace_paths import resolve_cmon_path
from app.vendors.base import VendorAdapter

OPTIMIZATION_LEVEL_LABELS: dict[int, str] = {
    0: "0: Equalization",
    1: "1: +Bias Correction",
    2: "2: +Finetune (≥1024 imgs)",
    3: "3: +AdaRound (≥256 imgs)",
    4: "4: +AdaRound Max (≥1024 imgs)",
}

COMPRESSION_LEVEL_LABELS: dict[int, str] = {
    0: "0: 0% 4-bit",
    1: "1: 20% 4-bit",
    2: "2: 40% 4-bit",
    3: "3: 60% 4-bit",
    4: "4: 80% 4-bit",
    5: "5: 100% 4-bit",
}

HAILO_CHIPS_DFC_3: list[str] = ["hailo8", "hailo8l", "hailo8r"]
HAILO_CHIPS_DFC_5: list[str] = ["hailo10h", "hailo15h", "hailo15l"]
_PREFLIGHT_CACHE: dict[str, dict] = {}

HAILO_NORMALIZATION_NONE_WARNING = (
    "Calibration data stays uint8 [0, 255]. "
    "Only use None if your ONNX model handles raw [0, 255] input internally."
)


def resolve_effective_hailo_optimization(
    requested_level: int,
    dataset_size: int | None,
    gpu_available: bool,
) -> dict[str, object]:
    """
    Evaluate documented Hailo DFC optimization_level constraints against runtime mode
    and calibration dataset size. Kept in sync with `vendor_containers/hailo/cmon/app/converter.py`.
    """
    req = max(0, min(4, int(requested_level)))
    ds = int(dataset_size) if dataset_size is not None else None
    exec_mode = "gpu" if gpu_available else "cpu"
    eff = req
    reasons: list[str] = []

    if req in (2, 4):
        if ds is not None and ds < 1024:
            if gpu_available:
                eff = min(eff, 1)
                reasons.append(
                    f"optimization_level={req} requires >= 1024 calibration images (got {ds}); "
                    f"GPU mode caps effective level to {eff}."
                )
            else:
                eff = 0
                reasons.append(
                    f"optimization_level={req} requires >= 1024 calibration images (got {ds}) "
                    "and GPU acceleration; CPU-only mode defaults effective level to 0."
                )
        elif not gpu_available:
            eff = 0
            reasons.append(
                f"optimization_level={req} recommends GPU acceleration; "
                "CPU-only mode defaults effective level to 0 (or very long runtime)."
            )
    elif req == 3:
        if ds is not None and ds < 256:
            if gpu_available:
                eff = min(eff, 1)
                reasons.append(
                    f"optimization_level=3 requires >= 256 calibration images (got {ds}); "
                    f"GPU mode caps effective level to {eff}."
                )
            else:
                eff = 0
                reasons.append(
                    f"optimization_level=3 requires >= 256 calibration images (got {ds}) "
                    "and GPU acceleration; CPU-only mode defaults effective level to 0."
                )
        elif not gpu_available:
            reasons.append(
                "Running optimization_level=3 in CPU-only mode (GPU recommended for faster AdaRound)."
            )
    elif req == 1 and not gpu_available:
        reasons.append("Running optimization_level=1 in CPU-only mode.")

    differs = (eff != req) or bool(reasons and (
        (req in (2, 4) and ((ds is not None and ds < 1024) or not gpu_available))
        or (req == 3 and ((ds is not None and ds < 256) or not gpu_available))
    ))
    return {
        "requested_optimization_level": req,
        "effective_optimization_level": eff,
        "execution_mode": exec_mode,
        "dataset_size": ds,
        "differs": differs,
        "reasons": reasons,
    }


def _validate_positive_int(value: object, field_key: str) -> str | None:
    """Validate that `value` (if present) represents an integer >= 1."""
    if value is None:
        return None
    if isinstance(value, bool):
        return f"Hailo '{field_key}' must be an integer >= 1, got {value!r}."
    if isinstance(value, int):
        if value < 1:
            return f"Hailo '{field_key}' must be an integer >= 1, got {value}."
        return None
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer() or int(value) < 1:
            return f"Hailo '{field_key}' must be an integer >= 1, got {value!r}."
        return None
    if isinstance(value, str):
        s = value.strip()
        if not s or not re.fullmatch(r"[+-]?\d+", s) or int(s) < 1:
            return f"Hailo '{field_key}' must be an integer >= 1, got {value!r}."
        return None
    return f"Hailo '{field_key}' must be an integer >= 1, got {value!r}."


def supported_hailo_chips(sdk_version: str | None = None) -> list[str]:
    """
    Return compatible Hailo target chip architectures (`hardware.hw_arch`) for a given Hailo DFC version.

    - DFC 3.x -> Hailo-8 family: ['hailo8', 'hailo8l', 'hailo8r']
    - DFC 5.x (default) -> Hailo-10 / Hailo-15 family: ['hailo10h', 'hailo15h', 'hailo15l']
    """
    raw = str(sdk_version or "").strip()
    if ":" in raw:
        raw = raw.split(":", 1)[1].strip()
    raw = raw.lstrip("vV")
    match = re.match(r"^(\d+)", raw)
    if match:
        major = int(match.group(1))
        if major == 3:
            return list(HAILO_CHIPS_DFC_3)
        if major == 4:
            return ["hailo15h", "hailo15l", *HAILO_CHIPS_DFC_3]
        if major >= 5:
            return list(HAILO_CHIPS_DFC_5)
    return list(HAILO_CHIPS_DFC_5)


_NORM_MODES = ("ui", "script")

_NORM_LHS_RE = re.compile(
    r"^[ \t]*(?:[A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*\s*=\s*)?$"
)


def _strip_alls_comments(text: str) -> str:
    """Replace `# ...` comments outside string literals with spaces to preserve offsets."""
    out: list[str] = []
    i = 0
    n = len(text)
    quote: str | None = None
    while i < n:
        ch = text[i]
        if quote is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "#":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _split_top_level_args(text: str, start: int, end: int) -> list[tuple[int, int, str]]:
    """Split `text[start:end]` on top-level commas, respecting quotes, comments, and brackets."""
    args: list[tuple[int, int, str]] = []
    seg_start = start
    depth = 0
    quote: str | None = None
    i = start
    while i < end:
        ch = text[i]
        if quote is not None:
            if ch == "\\" and i + 1 < end:
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch == "#":
            while i < end and text[i] != "\n":
                i += 1
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}" and depth > 0:
            depth -= 1
        elif ch == "," and depth == 0:
            raw_seg = text[seg_start:i]
            lpad = len(raw_seg) - len(raw_seg.lstrip())
            rpad = len(raw_seg) - len(raw_seg.rstrip())
            a_s = seg_start + lpad
            a_e = i - rpad
            if a_s <= a_e:
                args.append((a_s, a_e, text[a_s:a_e]))
            seg_start = i + 1
        i += 1
    raw_seg = text[seg_start:end]
    lpad = len(raw_seg) - len(raw_seg.lstrip())
    rpad = len(raw_seg) - len(raw_seg.rstrip())
    a_s = seg_start + lpad
    a_e = end - rpad
    if a_s < a_e:
        args.append((a_s, a_e, text[a_s:a_e]))
    return args


def _parse_numeric_triplet_expr(expr: str) -> list[float] | None:
    """Parse a literal `[v0, v1, v2]` or `(v0, v1, v2)` numeric triplet."""
    s = _strip_alls_comments(expr).strip()
    if len(s) < 2 or s[0] not in "[(" or s[-1] not in "])":
        return None
    parts = [p.strip() for p in s[1:-1].split(",")]
    if len(parts) != 3:
        return None
    out: list[float] = []
    for p in parts:
        try:
            fval = float(p)
        except ValueError:
            return None
        if not math.isfinite(fval):
            return None
        out.append(fval)
    return out


def find_alls_normalization_statements(script_text: str) -> list[dict]:
    """
    Comment-aware, balanced-parenthesis scanner for active `normalization(...)` calls.
    Kept in sync with `vendor_containers/hailo/cmon/app/converter.py`.
    """
    if not script_text:
        return []
    stmts: list[dict] = []
    n = len(script_text)
    i = 0
    quote: str | None = None
    while i < n:
        ch = script_text[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch == "#":
            while i < n and script_text[i] != "\n":
                i += 1
            continue
        if script_text.startswith("normalization", i):
            prev_ch = script_text[i - 1] if i > 0 else ""
            after_pos = i + len("normalization")
            next_ch = script_text[after_pos] if after_pos < n else ""
            if (prev_ch.isalnum() or prev_ch == "_") or (next_ch.isalnum() or next_ch == "_"):
                i += 1
                continue
            j = after_pos
            while j < n and script_text[j] in " \t":
                j += 1
            if j >= n or script_text[j] != "(":
                i = after_pos
                continue
            open_idx = j
            depth = 1
            k = open_idx + 1
            inner_quote: str | None = None
            while k < n and depth > 0:
                ck = script_text[k]
                if inner_quote is not None:
                    if ck == "\\" and k + 1 < n:
                        k += 2
                        continue
                    if ck == inner_quote:
                        inner_quote = None
                    k += 1
                    continue
                if ck in ("'", '"'):
                    inner_quote = ck
                    k += 1
                    continue
                if ck == "#":
                    while k < n and script_text[k] != "\n":
                        k += 1
                    continue
                if ck == "(":
                    depth += 1
                elif ck == ")":
                    depth -= 1
                k += 1
            if depth != 0:
                i = after_pos
                continue
            close_idx = k - 1
            line_start = script_text.rfind("\n", 0, i) + 1
            before_norm = script_text[line_start:i]
            if _NORM_LHS_RE.match(before_norm):
                stmt_start = line_start
                prefix = before_norm
            else:
                stmt_start = i
                prefix = ""
            end_idx = close_idx + 1
            t = end_idx
            while t < n and script_text[t] in " \t":
                t += 1
            if t < n and script_text[t] == "#":
                while t < n and script_text[t] != "\n":
                    t += 1
                end_idx = t
            else:
                end_idx = t
            args = _split_top_level_args(script_text, open_idx + 1, close_idx)
            mean = _parse_numeric_triplet_expr(args[0][2]) if len(args) >= 1 else None
            std = _parse_numeric_triplet_expr(args[1][2]) if len(args) >= 2 else None
            has_extra_args = len(args) > 2
            is_multi_lhs = "," in prefix
            stmts.append(
                {
                    "start": stmt_start,
                    "end": end_idx,
                    "open_idx": open_idx,
                    "close_idx": close_idx,
                    "prefix": prefix,
                    "args": args,
                    "mean": mean,
                    "std": std,
                    "has_extra_args": has_extra_args,
                    "is_multi_lhs": is_multi_lhs,
                    "is_complex": has_extra_args or is_multi_lhs or mean is None or std is None,
                }
            )
            i = end_idx
            continue
        i += 1
    return stmts


def _parse_triplet_for_alls(raw: object, label: str) -> list[float]:
    if isinstance(raw, str):
        s = raw.strip()
        items: list[object] = json.loads(s) if s.startswith("[") else [p.strip() for p in s.split(",")]
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        raise ValueError(f"Hailo normalization '{label}' must contain 3 finite numbers.")
    if not isinstance(items, list) or len(items) != 3:
        raise ValueError(f"Hailo normalization '{label}' must contain 3 finite numbers.")
    out: list[float] = []
    for item in items:
        if isinstance(item, bool) or item is None:
            raise ValueError(f"Hailo normalization '{label}' contains invalid value {item!r}.")
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError(f"Hailo normalization '{label}' values must be finite.")
        out.append(fval)
    return out


def patch_alls_normalization(script_text: str, norm_cfg: dict | None) -> str:
    """
    Statement-aware in-memory patcher for `normalization(...)` calls in `.alls` scripts.
    Kept in sync with `vendor_containers/hailo/cmon/app/converter.py`.
    """
    if norm_cfg is None or not isinstance(norm_cfg, dict):
        return script_text

    raw_mode = norm_cfg.get("mode")
    mode = str(raw_mode if raw_mode is not None else "ui").strip().lower() or "ui"
    if mode not in _NORM_MODES:
        raise ValueError(f"Unsupported Hailo normalization mode '{mode}' (expected 'ui' or 'script').")
    if mode == "script":
        return script_text

    raw_preset = norm_cfg.get("preset")
    preset = str(raw_preset if raw_preset is not None else "zero_one").strip() or "zero_one"
    if preset not in HAILO_NORMALIZATION_PRESETS:
        raise ValueError(f"Unsupported Hailo normalization preset '{preset}'.")

    stmts = find_alls_normalization_statements(script_text)
    if len(stmts) > 1:
        raise ValueError(
            f"Conflict: uploaded .alls script contains {len(stmts)} active normalization(...) "
            "statements, which cannot be managed by UI normalization mode. "
            "Switch normalization mode to 'Preserve uploaded .alls script' or simplify the .alls file."
        )

    if preset == "none":
        if not stmts:
            return script_text.strip()
        stmt = stmts[0]
        s_idx, e_idx = stmt["start"], stmt["end"]
        if e_idx < len(script_text) and script_text[e_idx] == "\n":
            e_idx += 1
        elif s_idx > 0 and script_text[s_idx - 1] == "\n":
            s_idx -= 1
        return (script_text[:s_idx] + script_text[e_idx:]).strip()

    if preset == "custom":
        mean = _parse_triplet_for_alls(norm_cfg.get("mean"), "mean")
        std = _parse_triplet_for_alls(norm_cfg.get("std"), "std")
        if any(v <= 0.0 for v in std):
            raise ValueError("Hailo custom normalization 'std' values must all be > 0.")
    else:
        vals = HAILO_NORMALIZATION_PRESETS[preset]
        assert vals is not None
        mean, std = list(vals[0]), list(vals[1])

    fmt_mean = f"[{', '.join(f'{v:g}' if v.is_integer() and v != 0 else str(float(v)) for v in mean)}]"
    fmt_std = f"[{', '.join(f'{v:g}' if v.is_integer() and v != 0 else str(float(v)) for v in std)}]"

    if not stmts:
        header = f"normalization1 = normalization({fmt_mean}, {fmt_std})"
        stripped = script_text.strip()
        return f"{header}\n{stripped}" if stripped else header

    stmt = stmts[0]
    args = stmt["args"]
    if len(args) >= 2:
        a0_s, a0_e, _ = args[0]
        a1_s, a1_e, _ = args[1]
        patched = (
            script_text[:a0_s]
            + fmt_mean
            + script_text[a0_e:a1_s]
            + fmt_std
            + script_text[a1_e:]
        )
        return patched.strip()

    return (
        script_text[: stmt["open_idx"] + 1]
        + f"{fmt_mean}, {fmt_std}"
        + script_text[stmt["close_idx"] :]
    ).strip()


def patch_alls_layer_overrides(script_text: str, overrides: list[str] | str | None) -> str:
    """
    Append each non-empty `.alls` override line in memory if an identical active
    (non-commented) line is not already present. Kept in sync with `converter.py`.
    """
    if not overrides:
        return script_text
    if isinstance(overrides, str):
        candidate_lines = [ln.strip() for ln in overrides.splitlines() if ln.strip()]
    elif isinstance(overrides, list):
        candidate_lines = [str(ln).strip() for ln in overrides if isinstance(ln, str) and ln.strip()]
    else:
        return script_text

    if not candidate_lines:
        return script_text

    lines = script_text.splitlines() if script_text else []
    active_existing = {
        line.split("#", 1)[0].strip()
        for line in lines
        if line.strip() and not line.lstrip().startswith("#")
    }
    for ov in candidate_lines:
        if ov not in active_existing:
            lines.append(ov)
            active_existing.add(ov)

    return "\n".join(lines).strip()


HAILO_INPUT_CONVERSION_MODES: tuple[str, ...] = (
    "none",
    "bgr_to_rgb",
    "rgb_to_bgr",
    "yuv_to_rgb",
    "yuv_full_range_to_rgb",
    "yuv709_to_rgb",
    "yuv_to_bgr",
    "nv12_to_rgb",
    "yuy2_to_rgb",
)

HAILO_INPUT_CONVERSION_LABELS: dict[str, str] = {
    "none": "None (RGB)",
    **{m: m for m in HAILO_INPUT_CONVERSION_MODES if m != "none"},
}

HAILO_RESIZE_METHODS: tuple[str, ...] = ("bilinear", "nearest_neighbor")
HAILO_RESIZE_ENGINES: tuple[str, ...] = ("nn_core", "cpu")


def _find_active_alls_call(script_text: str, func_name: str) -> tuple[int, int] | None:
    """Find the (start, end) span of the first active (non-commented) `func_name(...)` statement."""
    if not script_text:
        return None
    n = len(script_text)
    i = 0
    quote: str | None = None
    while i < n:
        ch = script_text[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch == "#":
            while i < n and script_text[i] != "\n":
                i += 1
            continue
        if script_text.startswith(func_name, i):
            prev_ch = script_text[i - 1] if i > 0 else ""
            after_pos = i + len(func_name)
            next_ch = script_text[after_pos] if after_pos < n else ""
            if (prev_ch.isalnum() or prev_ch == "_") or (next_ch.isalnum() or next_ch == "_"):
                i += 1
                continue
            j = after_pos
            while j < n and script_text[j] in " \t":
                j += 1
            if j >= n or script_text[j] != "(":
                i = after_pos
                continue
            open_idx = j
            depth = 1
            k = open_idx + 1
            inner_quote: str | None = None
            while k < n and depth > 0:
                ck = script_text[k]
                if inner_quote is not None:
                    if ck == "\\" and k + 1 < n:
                        k += 2
                        continue
                    if ck == inner_quote:
                        inner_quote = None
                    k += 1
                    continue
                if ck in ("'", '"'):
                    inner_quote = ck
                    k += 1
                    continue
                if ck == "#":
                    while k < n and script_text[k] != "\n":
                        k += 1
                    continue
                if ck == "(":
                    depth += 1
                elif ck == ")":
                    depth -= 1
                k += 1
            if depth != 0:
                i = after_pos
                continue
            close_idx = k - 1
            line_start = script_text.rfind("\n", 0, i) + 1
            before = script_text[line_start:i]
            stmt_start = line_start if _NORM_LHS_RE.match(before) else i
            return stmt_start, close_idx + 1
        i += 1
    return None


def _validate_positive_int_dim(raw: object, label: str) -> str | None:
    if raw is None or raw == "":
        return f"Hailo '{label}' is required and must be a positive integer when resize is enabled."
    if isinstance(raw, bool) or isinstance(raw, float):
        return f"Hailo '{label}' must be a positive integer (got {raw!r})."
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return f"Hailo '{label}' must be a positive integer (got {raw!r})."
    if not isinstance(raw, int) and str(raw).strip() != str(val):
        return f"Hailo '{label}' must be a positive integer (got {raw!r})."
    if val < 1:
        return f"Hailo '{label}' must be >= 1 (got {raw!r})."
    return None


def validate_hailo_input_conversion_config(ic_cfg: dict | None) -> str | None:
    """Validate optional Hailo `optimize.input_conversion` config."""
    if ic_cfg is None:
        return None
    if not isinstance(ic_cfg, dict):
        return "Hailo 'optimize.input_conversion' configuration must be a YAML mapping (dict)."
    raw_mode = ic_cfg.get("mode")
    mode = str(raw_mode if raw_mode is not None else "none").strip() or "none"
    if mode not in HAILO_INPUT_CONVERSION_MODES:
        return (
            f"Unsupported Hailo input_conversion mode '{mode}' "
            f"(expected one of: {', '.join(HAILO_INPUT_CONVERSION_MODES)})."
        )
    return None


def validate_hailo_resize_config(resize_cfg: dict | None) -> str | None:
    """Validate optional Hailo `optimize.resize` config."""
    if resize_cfg is None:
        return None
    if not isinstance(resize_cfg, dict):
        return "Hailo 'optimize.resize' configuration must be a YAML mapping (dict)."
    raw_enabled = resize_cfg.get("enabled")
    if raw_enabled is not None and not isinstance(raw_enabled, bool):
        return "Hailo 'optimize.resize.enabled' must be a boolean."
    if not bool(raw_enabled):
        return None
    for dim_key in ("height", "width"):
        err = _validate_positive_int_dim(resize_cfg.get(dim_key), f"optimize.resize.{dim_key}")
        if err:
            return err
    raw_method = resize_cfg.get("method")
    method = str(raw_method if raw_method is not None else "bilinear").strip() or "bilinear"
    if method not in HAILO_RESIZE_METHODS:
        return (
            f"Unsupported Hailo resize method '{method}' "
            f"(expected one of: {', '.join(HAILO_RESIZE_METHODS)})."
        )
    raw_engine = resize_cfg.get("engine")
    engine = str(raw_engine if raw_engine is not None else "nn_core").strip() or "nn_core"
    if engine not in HAILO_RESIZE_ENGINES:
        return (
            f"Unsupported Hailo resize engine '{engine}' "
            f"(expected one of: {', '.join(HAILO_RESIZE_ENGINES)})."
        )
    return None


def _resolved_resize_hw(config: dict | None) -> tuple[int, int] | None:
    resize_cfg = ((config or {}).get("optimize") or {}).get("resize")
    if not isinstance(resize_cfg, dict) or not bool(resize_cfg.get("enabled")):
        return None
    if validate_hailo_resize_config(resize_cfg) is not None:
        return None
    return int(resize_cfg["height"]), int(resize_cfg["width"])


def patch_alls_resize(script_text: str, resize_cfg: dict | None) -> str:
    """
    Statement-aware in-memory patcher for `resize(...)` calls in `.alls` scripts.
    Places `resize1 = resize(...)` after `normalization(...)` and before `input_conversion(...)`
    so Hailo DFC executes `input -> input_conversion -> resize -> normalization -> model`.
    Kept in sync with `vendor_containers/hailo/cmon/app/converter.py`.
    """
    if not isinstance(resize_cfg, dict) or not bool(resize_cfg.get("enabled")):
        return script_text
    err = validate_hailo_resize_config(resize_cfg)
    if err:
        raise ValueError(err)

    height = int(resize_cfg["height"])
    width = int(resize_cfg["width"])
    method = str(resize_cfg.get("method") or "bilinear").strip() or "bilinear"
    engine = str(resize_cfg.get("engine") or "nn_core").strip() or "nn_core"
    stmt = f"resize1 = resize(resize_shapes=[{height}, {width}], resize_method={method}, engine={engine})"

    existing = _find_active_alls_call(script_text or "", "resize")
    if existing is not None:
        s_idx, e_idx = existing
        return (script_text[:s_idx] + stmt + script_text[e_idx:]).strip()

    ic_span = _find_active_alls_call(script_text or "", "input_conversion")
    if ic_span is not None:
        ic_start, _ = ic_span
        before = script_text[:ic_start].rstrip("\n")
        after = script_text[ic_start:]
        return (f"{before}\n{stmt}\n{after}" if before else f"{stmt}\n{after}").strip()

    stripped = (script_text or "").strip()
    return f"{stripped}\n{stmt}" if stripped else stmt


def patch_alls_input_conversion(script_text: str, ic_cfg: dict | None) -> str:
    """
    Statement-aware in-memory patcher for `input_conversion(...)` calls in `.alls` scripts.
    Places `input_conversion1 = input_conversion(<mode>)` after `normalization(...)` and
    `resize(...)` so Hailo DFC executes `input -> input_conversion -> resize -> normalization -> model`.
    Kept in sync with `vendor_containers/hailo/cmon/app/converter.py`.
    """
    if not isinstance(ic_cfg, dict):
        return script_text
    err = validate_hailo_input_conversion_config(ic_cfg)
    if err:
        raise ValueError(err)
    mode = str(ic_cfg.get("mode") or "none").strip() or "none"
    if mode == "none":
        return script_text

    stmt = f"input_conversion1 = input_conversion({mode})"
    existing = _find_active_alls_call(script_text or "", "input_conversion")
    if existing is not None:
        s_idx, e_idx = existing
        return (script_text[:s_idx] + stmt + script_text[e_idx:]).strip()

    stripped = (script_text or "").strip()
    return f"{stripped}\n{stmt}" if stripped else stmt


def _find_active_alls_moc(script_text: str, sub_section: str) -> tuple[int, int] | None:
    """Find the (start, end) span of the first active `model_optimization_config(<sub_section>, ...)` call."""
    if not script_text:
        return None
    target = "model_optimization_config"
    n = len(script_text)
    i = 0
    quote: str | None = None
    while i < n:
        ch = script_text[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch == "#":
            while i < n and script_text[i] != "\n":
                i += 1
            continue
        if script_text.startswith(target, i):
            prev_ch = script_text[i - 1] if i > 0 else ""
            after_pos = i + len(target)
            next_ch = script_text[after_pos] if after_pos < n else ""
            if (prev_ch.isalnum() or prev_ch == "_") or (next_ch.isalnum() or next_ch == "_"):
                i += 1
                continue
            j = after_pos
            while j < n and script_text[j] in " \t":
                j += 1
            if j >= n or script_text[j] != "(":
                i = after_pos
                continue
            open_idx = j
            close_idx = _find_matching_paren(script_text, open_idx)
            if close_idx < 0:
                i = after_pos
                continue
            inner = _strip_alls_comments(script_text[open_idx + 1 : close_idx])
            args = _split_top_level_args(inner, 0, len(inner))
            if args and args[0][2].strip() == sub_section:
                line_start = script_text.rfind("\n", 0, i) + 1
                before = script_text[line_start:i]
                stmt_start = line_start if _NORM_LHS_RE.match(before) else i
                return stmt_start, close_idx + 1
            i = close_idx + 1
            continue
        i += 1
    return None


def _validate_non_negative_int(raw: object, label: str) -> str | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool) or isinstance(raw, float):
        return f"Hailo '{label}' must be an integer >= 0 (got {raw!r})."
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return f"Hailo '{label}' must be an integer >= 0 (got {raw!r})."
    if not isinstance(raw, int) and str(raw).strip() != str(val):
        return f"Hailo '{label}' must be an integer >= 0 (got {raw!r})."
    if val < 0:
        return f"Hailo '{label}' must be >= 0 (got {raw!r})."
    return None


def validate_hailo_calibration_params(calib_params: dict | None) -> str | None:
    if calib_params is None:
        return None
    if not isinstance(calib_params, dict):
        return "Hailo 'optimize.calibration_params' must be a YAML mapping (dict)."
    for key in ("calibset_size", "batch_size"):
        if calib_params.get(key) is not None and calib_params.get(key) != "":
            err = _validate_positive_int_dim(calib_params.get(key), f"optimize.calibration_params.{key}")
            if err:
                return err
    return None


def validate_hailo_compression_params(
    comp_params: dict | None,
    *,
    hw_arch: str = "",
) -> str | None:
    if comp_params is None:
        return None
    if not isinstance(comp_params, dict):
        return "Hailo 'optimize.compression_params' must be a YAML mapping (dict)."
    r4_raw = comp_params.get("auto_4bit_weights_ratio", 0.0)
    r16_raw = comp_params.get("auto_16bit_weights_ratio", 0.0)
    if r4_raw is None or r4_raw == "":
        r4_raw = 0.0
    if r16_raw is None or r16_raw == "":
        r16_raw = 0.0
    for raw, label in (
        (r4_raw, "optimize.compression_params.auto_4bit_weights_ratio"),
        (r16_raw, "optimize.compression_params.auto_16bit_weights_ratio"),
    ):
        if isinstance(raw, bool):
            return f"Hailo '{label}' must be a float between 0.0 and 1.0."
        try:
            fval = float(raw)
        except (TypeError, ValueError):
            return f"Hailo '{label}' must be a float between 0.0 and 1.0."
        if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
            return f"Hailo '{label}' must be between 0.0 and 1.0 (got {raw!r})."
    r4 = float(r4_raw)
    r16 = float(r16_raw)
    if r16 not in (0.0, 1.0):
        return (
            "Hailo 'optimize.compression_params.auto_16bit_weights_ratio' must be "
            f"0.0 (Off) or 1.0 (Full 16-bit) (got {r16_raw!r})."
        )
    if r4 > 0.0 and r16 > 0.0:
        return (
            "Hailo DFC forbids combining auto_4bit_weights_ratio > 0 and "
            "auto_16bit_weights_ratio > 0. Set one of them to 0.0."
        )
    if r16 == 1.0 and hw_arch.strip().lower() == "hailo15l":
        return "Hailo-15L does not support full 16-bit weights (auto_16bit_weights_ratio=1.0)."
    return None


def validate_hailo_determinism_config(det_cfg: dict | None) -> str | None:
    if det_cfg is None:
        return None
    if not isinstance(det_cfg, dict):
        return "Hailo 'optimize.determinism' must be a YAML mapping (dict)."
    raw_enabled = det_cfg.get("enabled")
    if raw_enabled is not None and not isinstance(raw_enabled, bool):
        return "Hailo 'optimize.determinism.enabled' must be a boolean."
    if bool(raw_enabled):
        return _validate_non_negative_int(det_cfg.get("seed"), "optimize.determinism.seed")
    return None


def validate_hailo_resources_config(res_cfg: dict | None) -> str | None:
    if res_cfg is None:
        return None
    if not isinstance(res_cfg, dict):
        return "Hailo 'compile.resources' must be a YAML mapping (dict)."
    raw = res_cfg.get("max_utilization")
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        return "Hailo 'compile.resources.max_utilization' must be a float in (0.0, 1.0]."
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return "Hailo 'compile.resources.max_utilization' must be a float in (0.0, 1.0]."
    if not math.isfinite(val) or val <= 0.0 or val > 1.0:
        return f"Hailo 'compile.resources.max_utilization' must be in (0.0, 1.0] (got {raw!r})."
    return None


def _merge_alls_kwargs(call: str, changes: dict[str, str]) -> str:
    """Edit only top-level keyword values, retaining comments and nested arguments."""
    pending = changes.copy()
    start, end = call.index("(") + 1, call.rindex(")")
    args = _split_top_level_args(call, start, end)
    edits = []
    for left, right, raw in args:
        clean = _strip_alls_comments(raw)
        key, sep, value = clean.partition("=")
        if sep and key.strip() in pending:
            first = left + len(key) + 1 + len(value) - len(value.lstrip())
            edits.append((first, left + len(clean.rstrip()), pending.pop(key.strip())))
    if pending:
        added = ", ".join(f"{key}={value}" for key, value in pending.items())
        inner = _strip_alls_comments(call[start:end]).rstrip()
        prefix = ", " if inner and not inner.endswith(",") else ""
        edits.append((end, end, prefix + added))
    for left, right, replacement in reversed(edits):
        call = call[:left] + replacement + call[right:]
    return call


def patch_alls_calibration_params(script_text: str, calib_params: dict | None) -> str:
    """
    Replace or append `model_optimization_config(calibration, ...)` only when
    at least one of `calibset_size` or `batch_size` is explicitly set.
    Leaves uploaded `.alls` calibration config untouched when both are null/empty.
    """
    if not isinstance(calib_params, dict):
        return script_text
    err = validate_hailo_calibration_params(calib_params)
    if err:
        raise ValueError(err)
    cs_raw = calib_params.get("calibset_size")
    bs_raw = calib_params.get("batch_size")
    has_cs = cs_raw not in (None, "")
    has_bs = bs_raw not in (None, "")
    if not has_cs and not has_bs:
        return script_text
    parts = ["calibration"]
    if has_bs:
        parts.append(f"batch_size={int(bs_raw)}")
    if has_cs:
        parts.append(f"calibset_size={int(cs_raw)}")
    stmt = f"model_optimization_config({', '.join(parts)})"
    existing = _find_active_alls_moc(script_text or "", "calibration")
    if existing is not None:
        s_idx, e_idx = existing
        changes = {k: str(int(v)) for k, v in (("batch_size", bs_raw), ("calibset_size", cs_raw)) if v not in (None, "")}
        stmt = _merge_alls_kwargs(script_text[s_idx:e_idx], changes)
        return (script_text[:s_idx] + stmt + script_text[e_idx:]).strip()
    stripped = (script_text or "").strip()
    return f"{stripped}\n{stmt}" if stripped else stmt


def patch_alls_flavor(script_text: str, flavor: dict | None) -> str:
    """
    Replace an existing active `model_optimization_flavor(...)` call in place,
    preserving comments and surrounding lines; append only if none exists.
    Kept in sync with `vendor_containers/hailo/cmon/app/converter.py`.
    """
    if not isinstance(flavor, dict) or not flavor:
        return script_text
    optimization_level = flavor.get("optimization_level", 2)
    compression_level = flavor.get("compression_level", 1)
    stmt = (
        "model_optimization_flavor("
        f"optimization_level={optimization_level}, "
        f"compression_level={compression_level}"
        ")"
    )
    existing = _find_active_alls_call(script_text or "", "model_optimization_flavor")
    if existing is not None:
        s_idx, e_idx = existing
        changes = {"optimization_level": str(optimization_level), "compression_level": str(compression_level)}
        stmt = _merge_alls_kwargs(script_text[s_idx:e_idx], changes)
        return (script_text[:s_idx] + stmt + script_text[e_idx:]).strip()
    stripped = (script_text or "").strip()
    return f"{stripped}\n{stmt}" if stripped else stmt


def patch_alls_compression_params(script_text: str, comp_params: dict | None) -> str:
    """
    Replace or append `model_optimization_config(compression_params, ...)`.
    Zero defaults inherit uploaded ratios unless the user explicitly clears them.
    """
    if not isinstance(comp_params, dict):
        return script_text
    err = validate_hailo_compression_params(comp_params)
    if err:
        raise ValueError(err)
    r4_raw = comp_params.get("auto_4bit_weights_ratio", 0.0)
    r16_raw = comp_params.get("auto_16bit_weights_ratio", 0.0)
    r4 = float(r4_raw if r4_raw not in (None, "") else 0.0)
    r16 = float(r16_raw if r16_raw not in (None, "") else 0.0)
    existing = _find_active_alls_moc(script_text or "", "compression_params")
    if r4 == 0.0 and r16 == 0.0 and (existing is None or not comp_params.get("clear_uploaded_ratios")):
        return script_text
    stmt = (
        "model_optimization_config(compression_params, "
        f"auto_4bit_weights_ratio={r4:g}, auto_16bit_weights_ratio={r16:g})"
    )
    if existing is not None:
        s_idx, e_idx = existing
        stmt = _merge_alls_kwargs(script_text[s_idx:e_idx], {
            "auto_4bit_weights_ratio": f"{r4:g}", "auto_16bit_weights_ratio": f"{r16:g}",
        })
        return (script_text[:s_idx] + stmt + script_text[e_idx:]).strip()
    stripped = (script_text or "").strip()
    return f"{stripped}\n{stmt}" if stripped else stmt


def patch_alls_determinism(script_text: str, det_cfg: dict | None) -> str:
    """Replace or append `set_seed(seed=...)` when `optimize.determinism.enabled` is true."""
    if not isinstance(det_cfg, dict) or not bool(det_cfg.get("enabled")):
        return script_text
    err = validate_hailo_determinism_config(det_cfg)
    if err:
        raise ValueError(err)
    seed_raw = det_cfg.get("seed")
    seed = int(seed_raw if seed_raw not in (None, "") else 42)
    stmt = f"set_seed(seed={seed})"
    existing = _find_active_alls_call(script_text or "", "set_seed")
    if existing is not None:
        s_idx, e_idx = existing
        return (script_text[:s_idx] + stmt + script_text[e_idx:]).strip()
    stripped = (script_text or "").strip()
    return f"{stripped}\n{stmt}" if stripped else stmt


def extract_alls_nms_json_path(script_text: str) -> str | None:
    """Extract the first positional quoted string path from an active `nms_postprocess(...)` call."""
    span = _find_active_alls_call(script_text or "", "nms_postprocess")
    if span is None:
        return None
    s_idx, e_idx = span
    call_text = script_text[s_idx:e_idx]
    open_idx = call_text.find("(")
    close_idx = call_text.rfind(")")
    if open_idx < 0 or close_idx <= open_idx:
        return None
    args = _split_top_level_args(call_text, open_idx + 1, close_idx)
    if not args:
        return None
    first = args[0][2].strip()
    if len(first) >= 2 and first[0] in ("'", '"') and first[-1] == first[0]:
        candidate = first[1:-1].strip()
        if candidate:
            return candidate
    return None


def _on_input_conversion_mode_change(val: object) -> dict[str, object]:
    """Keep calibration color_format aligned with optimize.input_conversion.mode."""
    mode = str(val or "").strip().lower()
    if mode == "bgr_to_rgb":
        return {"calibration.preprocessing.color_format": "bgr"}
    return {"calibration.preprocessing.color_format": "rgb"}


def _bgr_to_rgb_color_warning(config: dict) -> str | None:
    opt_cfg = (config or {}).get("optimize") or {}
    ic_cfg = opt_cfg.get("input_conversion") if isinstance(opt_cfg, dict) else None
    mode = str((ic_cfg or {}).get("mode") or "").strip().lower() if isinstance(ic_cfg, dict) else ""
    cal_cfg = (config or {}).get("calibration") or {}
    prep_cfg = cal_cfg.get("preprocessing") if isinstance(cal_cfg, dict) else None
    color_fmt = str((prep_cfg or {}).get("color_format") or "rgb").strip().lower() if isinstance(prep_cfg, dict) else "rgb"
    if mode == "bgr_to_rgb" and color_fmt != "bgr":
        return (
            "input_conversion(bgr_to_rgb) with RGB calibration swaps R/B channels "
            "during quantization. Set Color Format to BGR."
        )
    return None


HAILO_NMS_META_ARCHS: tuple[str, ...] = (
    "yolov8",
    "yolov5",
    "yolov5_seg",
    "yolov6",
    "yolox",
    "ssd",
    "centernet",
    "damoyolo",
)


def _validate_nms_threshold(raw: object, label: str) -> str | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        return f"Hailo '{label}' must be a float between 0.0 and 1.0."
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return f"Hailo '{label}' must be a float between 0.0 and 1.0."
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        return f"Hailo '{label}' must be between 0.0 and 1.0 (got {raw!r})."
    return None


def _validate_nms_classes(raw: object) -> str | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool) or isinstance(raw, float):
        return f"Hailo 'optimize.nms.classes' must be an integer >= 1 (got {raw!r})."
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return f"Hailo 'optimize.nms.classes' must be an integer >= 1 (got {raw!r})."
    if str(raw).strip() != str(val) and not isinstance(raw, int):
        return f"Hailo 'optimize.nms.classes' must be an integer >= 1 (got {raw!r})."
    if val < 1:
        return f"Hailo 'optimize.nms.classes' must be >= 1 (got {raw!r})."
    return None


def validate_hailo_nms_config(nms_cfg: dict | None) -> str | None:
    """Validate optional Hailo NMS post-processing config (`optimize.nms`)."""
    if nms_cfg is None:
        return None
    if not isinstance(nms_cfg, dict):
        return "Hailo 'optimize.nms' configuration must be a YAML mapping (dict)."
    raw_arch = nms_cfg.get("meta_arch")
    if raw_arch is not None and str(raw_arch).strip() != "":
        meta_arch = str(raw_arch).strip()
        if meta_arch not in HAILO_NMS_META_ARCHS:
            return (
                f"Unsupported Hailo NMS meta_arch '{meta_arch}' "
                f"(expected one of: {', '.join(HAILO_NMS_META_ARCHS)})."
            )
    classes_err = _validate_nms_classes(nms_cfg.get("classes"))
    if classes_err:
        return classes_err
    raw_decode = nms_cfg.get("bbox_decoding_only")
    if raw_decode is not None and not isinstance(raw_decode, bool):
        return "Hailo 'optimize.nms.bbox_decoding_only' must be a boolean."
    if bool(raw_decode):
        return None
    for key in ("nms_scores_th", "nms_iou_th"):
        err = _validate_nms_threshold(nms_cfg.get(key), f"optimize.nms.{key}")
        if err:
            return err
    return None


def build_nms_config_payload(nms_cfg: dict | None) -> dict[str, float] | None:
    """Build optional `nms_config.json` threshold payload; omits values when unset or bbox_decoding_only=True."""
    if not isinstance(nms_cfg, dict):
        return None
    meta_arch = str(nms_cfg.get("meta_arch") or "").strip()
    if not meta_arch or bool(nms_cfg.get("bbox_decoding_only")):
        return None
    payload: dict[str, float] = {}
    for key in ("nms_scores_th", "nms_iou_th"):
        raw = nms_cfg.get(key)
        if raw is not None and raw != "":
            payload[key] = float(raw)
    return payload or None


def _has_nms_config_json(config: dict) -> bool:
    nms_cfg = ((config or {}).get("optimize") or {}).get("nms")
    return isinstance(nms_cfg, dict) and bool(str(nms_cfg.get("config_json") or "").strip())


def validate_nms_config_json_file(path: Path) -> str | None:
    """Validate that an NMS config JSON file exists, is non-empty, and parses to a JSON object."""
    if path.suffix.lower() != ".json":
        return f"NMS config file must have a .json extension (got '{path.name}')."
    if not path.is_file():
        return f"NMS config JSON file not found: '{path.name}'."
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        return f"Could not read NMS config JSON '{path.name}': {exc}"
    if not raw.strip():
        return f"NMS config JSON '{path.name}' is empty."
    try:
        data = json.loads(raw)
    except ValueError as exc:
        return f"Invalid JSON syntax in '{path.name}': {exc}"
    if not isinstance(data, dict):
        return f"NMS config JSON '{path.name}' must contain a top-level JSON object ({{...}})."
    return None


def patch_alls_nms_postprocess(
    script_text: str,
    nms_cfg: dict | None,
    *,
    config_json_path: str | Path | None = None,
) -> str:
    """
    Replace an existing active `nms_postprocess(...)` call in place, or append one,
    when `optimize.nms.meta_arch` is set. Preserves comments and surrounding lines.
    When `config_json_path` (or `nms_cfg["config_json"]`) is set, omits inline
    `nms_scores_th`, `nms_iou_th`, `classes`, and `image_dims` (DFC forbids mixing them).
    Kept in sync with `converter.py`.
    """
    if not isinstance(nms_cfg, dict):
        return script_text
    meta_arch = str(nms_cfg.get("meta_arch") or "").strip()
    if not meta_arch:
        return script_text
    err = validate_hailo_nms_config(nms_cfg)
    if err:
        raise ValueError(err)

    bbox_decoding_only = bool(nms_cfg.get("bbox_decoding_only"))
    raw_json = str(config_json_path).strip() if config_json_path is not None else str(nms_cfg.get("config_json") or "").strip()
    if raw_json:
        parts = [f'"{raw_json}"', f"meta_arch={meta_arch}", "engine=cpu"]
        if bbox_decoding_only:
            parts.append("bbox_decoding_only=True")
        line = f"nms_postprocess({', '.join(parts)})"
    else:
        raw_classes = nms_cfg.get("classes")
        classes_part = f"classes={int(raw_classes)}" if raw_classes is not None and raw_classes != "" else None
        if bbox_decoding_only:
            parts = [f"meta_arch={meta_arch}", "engine=cpu", "bbox_decoding_only=True"]
            if classes_part:
                parts.append(classes_part)
            line = f"nms_postprocess({', '.join(parts)})"
        else:
            parts = [f"meta_arch={meta_arch}", "engine=cpu"]
            for key in ("nms_scores_th", "nms_iou_th"):
                raw = nms_cfg.get(key)
                if raw is not None and raw != "":
                    parts.append(f"{key}={float(raw):g}")
            if classes_part:
                parts.append(classes_part)
            line = f"nms_postprocess({', '.join(parts)})"

    existing = _find_active_alls_call(script_text or "", "nms_postprocess")
    if existing is not None:
        s_idx, e_idx = existing
        return (script_text[:s_idx] + line + script_text[e_idx:]).strip()

    stripped = (script_text or "").strip()
    return f"{stripped}\n{line}" if stripped else line


COMPILE_STAGE_DIRECTIVES: tuple[str, ...] = (
    "allocator_param",
    "platform_param",
    "performance_param",
    "resources_param",
)


def _find_matching_paren(text: str, open_idx: int) -> int:
    """Return the index just past the matching `)` for `text[open_idx] == '('`, or -1."""
    n = len(text)
    depth = 0
    quote: str | None = None
    k = open_idx
    while k < n:
        c = text[k]
        if quote is not None:
            if c == "\\" and k + 1 < n:
                k += 2
                continue
            if c == quote:
                quote = None
            k += 1
            continue
        if c in ("'", '"'):
            quote = c
            k += 1
            continue
        if c == "#":
            while k < n and text[k] != "\n":
                k += 1
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return k + 1
        k += 1
    return -1


def extract_alls_compile_directives(script_text: str) -> list[dict]:
    """
    Comment-aware, balanced-parenthesis scanner for active compile-stage `.alls`
    directives (`allocator_param`, `platform_param`, `performance_param`, `resources_param`).
    Kept in sync with `vendor_containers/hailo/cmon/app/converter.py`.
    """
    if not script_text:
        return []
    stmts: list[dict] = []
    n = len(script_text)
    i = 0
    quote: str | None = None
    while i < n:
        ch = script_text[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch == "#":
            while i < n and script_text[i] != "\n":
                i += 1
            continue
        matched_name = None
        for dname in COMPILE_STAGE_DIRECTIVES:
            if script_text.startswith(dname, i):
                prev_ch = script_text[i - 1] if i > 0 else ""
                after_pos = i + len(dname)
                next_ch = script_text[after_pos] if after_pos < n else ""
                if not (prev_ch.isalnum() or prev_ch == "_") and not (next_ch.isalnum() or next_ch == "_"):
                    matched_name = dname
                    break
        if matched_name is not None:
            j = i + len(matched_name)
            while j < n and script_text[j] in " \t":
                j += 1
            if j < n and script_text[j] == "(":
                close_idx = _find_matching_paren(script_text, j)
                if close_idx != -1:
                    line_start = script_text.rfind("\n", 0, i) + 1
                    stmt_text = script_text[line_start:close_idx].strip()
                    stmts.append(
                        {
                            "name": matched_name,
                            "statement": stmt_text,
                            "args_text": script_text[j + 1 : close_idx].strip(),
                        }
                    )
                    i = close_idx
                    continue
        i += 1
    return stmts


def _uploaded_performance_level(directives: list[dict]) -> str | None:
    for directive in reversed(directives):
        if directive["name"] != "performance_param":
            continue
        args = _strip_alls_comments(directive["args_text"]).rstrip().removesuffix(")")
        for _, _, arg in _split_top_level_args(args, 0, len(args)):
            key, _, value = arg.partition("=")
            if key.strip() == "compiler_optimization_level":
                return value.strip().strip("'\"")
    return None


def reconcile_hailo_compile_script(
    uploaded_script: str,
    compile_cfg: dict | None = None,
) -> dict[str, object]:
    """
    Preserve compile-stage directives from `uploaded_script` and reconcile with UI
    `compile.compiler_optimization_level`. Explicit uploaded `performance_param(...)`
    directives take precedence over the UI default.
    """
    cfg = compile_cfg if isinstance(compile_cfg, dict) else {}
    raw_level = cfg.get("compiler_optimization_level")
    ui_level = str(raw_level).strip() if raw_level is not None and str(raw_level).strip() != "" else None

    directives = extract_alls_compile_directives(uploaded_script)
    preserved_lines = [d["statement"] for d in directives]
    has_uploaded_perf = any(d["name"] == "performance_param" for d in directives)

    if has_uploaded_perf:
        performance_source = "uploaded_script"
    elif ui_level is not None:
        preserved_lines.append(f"performance_param(compiler_optimization_level={ui_level})")
        performance_source = "ui_config"
    else:
        performance_source = "none"

    resources_cfg = cfg.get("resources")
    effective_level = _uploaded_performance_level(directives) if has_uploaded_perf else ui_level
    is_perf_flow = effective_level in ("2", "max")
    if is_perf_flow:
        preserved_lines = [
            line for line in preserved_lines if not re.match(r"^\s*resources_param\s*\(", line)
        ]
    elif isinstance(resources_cfg, dict) and resources_cfg.get("max_utilization") not in (None, ""):
        res_err = validate_hailo_resources_config(resources_cfg)
        if res_err:
            raise ValueError(res_err)
        max_util = float(resources_cfg["max_utilization"])
        res_stmt = f"resources_param(max_utilization={max_util:g})"
        replaced = False
        for idx, line in enumerate(preserved_lines):
            if re.match(r"^\s*resources_param\s*\(", line):
                preserved_lines[idx] = _merge_alls_kwargs(line, {"max_utilization": f"{max_util:g}"})
                replaced = True
                break
        if not replaced:
            preserved_lines.append(res_stmt)

    compile_script = ("\n".join(preserved_lines) + "\n") if preserved_lines else ""
    return {
        "compile_script": compile_script,
        "directives": [d["statement"] for d in directives],
        "performance_source": performance_source,
        "ui_compiler_optimization_level": ui_level,
        "effective_compiler_optimization_level": effective_level,
    }


_HAILO15L_ALLOWED_16BIT_LAYER_TYPES = frozenset({
    "conv",
    "convolution",
    "depthwise",
    "dw_conv",
    "fc",
    "fully_connected",
    "ew_add",
    "ew_mult",
    "matmul",
})

_HAILO15L_DISALLOWED_LAYER_KEYWORDS = frozenset({
    "input_layer",
    "output_layer",
    "const",
    "constant",
    "softmax",
    "argmax",
    "nms",
    "reshape",
    "transpose",
    "concat",
    "split",
    "pooling",
    "avgpool",
    "maxpool",
    "resize",
    "normalization",
})


def _extract_alls_calls_for_validation(
    script_text: str,
    func_names: tuple[str, ...],
) -> list[tuple[str, str]]:
    """Comment-aware scanner returning `(func_name, inner_args_text)` for matching `.alls` calls."""
    if not script_text:
        return []
    calls: list[tuple[str, str]] = []
    n = len(script_text)
    i = 0
    quote: str | None = None
    while i < n:
        ch = script_text[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch == "#":
            while i < n and script_text[i] != "\n":
                i += 1
            continue
        matched = None
        for fname in func_names:
            if script_text.startswith(fname, i):
                prev_ch = script_text[i - 1] if i > 0 else ""
                after_pos = i + len(fname)
                next_ch = script_text[after_pos] if after_pos < n else ""
                if not (prev_ch.isalnum() or prev_ch == "_") and not (next_ch.isalnum() or next_ch == "_"):
                    matched = fname
                    break
        if matched is not None:
            j = i + len(matched)
            while j < n and script_text[j] in " \t":
                j += 1
            if j < n and script_text[j] == "(":
                close_idx = _find_matching_paren(script_text, j)
                if close_idx != -1:
                    calls.append((matched, script_text[j + 1 : close_idx - 1]))
                    i = close_idx
                    continue
        i += 1
    return calls


def _parse_alls_target_layers(raw_expr: str) -> list[str]:
    """Parse layer target(s) from a `quantization_param` first arg or `layer(s)=...` kwarg."""
    expr = raw_expr.strip()
    if expr.startswith("[") and expr.endswith("]"):
        expr = expr[1:-1].strip()
    if not expr:
        return []
    targets: list[str] = []
    for part in expr.split(","):
        cleaned = part.strip().strip("'\"")
        if cleaned:
            targets.append(cleaned)
    return targets


def _is_disallowed_hailo15l_layer_name(layer_name: str) -> bool:
    short = layer_name.rsplit("/", 1)[-1].strip().lower()
    if not short or short == "*":
        return True
    for kw in _HAILO15L_DISALLOWED_LAYER_KEYWORDS:
        if short == kw or re.match(rf"^{re.escape(kw)}(?:[0-9_/-]|$)", short):
            return True
    return False


def validate_hailo15l_script(
    script_text: str,
    hw_arch: str | None,
    hn_layers: dict | None = None,
) -> str | None:
    """
    Validate Hailo-15L `.alls` / layer-override restrictions when `hw_arch == "hailo15l"`:
    - No `precision_mode=a16_w16`.
    - No bilinear `resize(...)` with `pixels_mode=half_pixels`.
    - `precision_mode=a16_w8` / `a16_w4` requires non-empty `quantization_groups` and
      must target allowed compute layers (no wildcards or disallowed layer types/names).
    Kept in sync with `vendor_containers/hailo/cmon/app/converter.py`.
    """
    if str(hw_arch or "").strip().lower() != "hailo15l":
        return None
    if not script_text or not script_text.strip():
        return None

    cleaned_full = _strip_alls_comments(script_text)
    if re.search(r"\bprecision_mode\s*=\s*a16_w16\b", cleaned_full):
        return (
            "Hailo-15L does not support 16-bit (precision_mode=a16_w16) quantization overrides."
        )

    for fname, inner in _extract_alls_calls_for_validation(
        script_text,
        ("quantization_param", "resize"),
    ):
        args_clean = _strip_alls_comments(inner)
        if fname == "resize":
            if re.search(r"\bbilinear\b", args_clean) and re.search(
                r"\bpixels_mode\s*=\s*half_pixels\b", args_clean
            ):
                return "Hailo-15L does not support bilinear resize with pixels_mode=half_pixels."
            continue

        pm_match = re.search(r"\bprecision_mode\s*=\s*(a16_w8|a16_w4)\b", args_clean)
        if not pm_match:
            continue
        pmode = pm_match.group(1)
        arg_parts = [seg.strip() for _, _, seg in _split_top_level_args(args_clean, 0, len(args_clean))]
        kwargs_map: dict[str, str] = {}
        pos_args: list[str] = []
        for seg in arg_parts:
            if "=" in seg:
                k, v = seg.split("=", 1)
                kwargs_map[k.strip()] = v.strip()
            elif seg:
                pos_args.append(seg)

        qgroups_val = kwargs_map.get("quantization_groups")
        qgroups_empty = (
            qgroups_val is None
            or not _parse_alls_target_layers(qgroups_val)
            or qgroups_val.strip().lower() == "none"
        )
        if qgroups_empty:
            return (
                f"Hailo-15L requires explicit non-empty quantization_groups when using "
                f"precision_mode={pmode}."
            )

        raw_targets = kwargs_map.get("layers") or kwargs_map.get("layer") or (pos_args[0] if pos_args else "")
        targets = _parse_alls_target_layers(raw_targets)
        if not targets:
            return (
                f"Hailo-15L restricts precision_mode={pmode} to explicit allowed layers "
                "(target layer missing)."
            )
        for target in targets:
            if target == "*" or _is_disallowed_hailo15l_layer_name(target):
                return (
                    f"Hailo-15L does not allow precision_mode={pmode} on disallowed layer "
                    f"or wildcard '{target}'."
                )
            if isinstance(hn_layers, dict) and hn_layers:
                linfo = hn_layers.get(target)
                if linfo is None:
                    for hk, hv in hn_layers.items():
                        if str(hk).rsplit("/", 1)[-1].strip() == target.rsplit("/", 1)[-1].strip():
                            linfo = hv
                            break
                if isinstance(linfo, dict):
                    ltype = str(linfo.get("layer_type") or linfo.get("type") or "").strip().lower()
                    if ltype and ltype not in _HAILO15L_ALLOWED_16BIT_LAYER_TYPES:
                        return (
                            f"Hailo-15L does not allow precision_mode={pmode} on layer "
                            f"'{target}' (layer type '{ltype}' is restricted)."
                        )

    return None


def parse_alls_normalization(alls_path: Path) -> tuple[list[float], list[float]] | None:
    """Extract `(mean, std)` when the `.alls` file has a single simple `normalization(...)` call."""
    if not alls_path.is_file():
        return None
    try:
        raw_text = alls_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    stmts = find_alls_normalization_statements(raw_text)
    if len(stmts) != 1:
        return None
    stmt = stmts[0]
    if stmt["mean"] is None or stmt["std"] is None:
        return None
    return stmt["mean"], stmt["std"]


def parse_alls_flavor(alls_path: Path) -> dict[str, int]:
    """Extract optimization_level (0..4) and compression_level (0..5) from model_optimization_flavor(...) in a .alls file."""
    if not alls_path.is_file():
        return {}
    try:
        raw_text = alls_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}

    cleaned_lines = [
        line.split("#", 1)[0]
        for line in raw_text.splitlines()
        if not line.lstrip().startswith("#")
    ]
    cleaned_text = "\n".join(cleaned_lines)

    result: dict[str, int] = {}
    for match in re.finditer(r"model_optimization_flavor\s*\(([^)]*)\)", cleaned_text):
        args_str = match.group(1)
        opt_match = re.search(r"\boptimization_level\s*=\s*(-?\d+)", args_str)
        if opt_match:
            result["optimization_level"] = max(0, min(4, int(opt_match.group(1))))
        comp_match = re.search(r"\bcompression_level\s*=\s*(-?\d+)", args_str)
        if comp_match:
            result["compression_level"] = max(0, min(5, int(comp_match.group(1))))
    return result


class HailoAdapter(VendorAdapter):
    """Adapter for the Hailo Dataflow Compiler conversion container."""

    @property
    def name(self) -> str:
        return "Hailo DFC"

    @property
    def card_title(self) -> str:
        return "Hailo"

    @property
    def slug(self) -> str:
        return "hailo"

    @property
    def description(self) -> str:
        return "Dataflow Compiler — HEF"

    @property
    def icon(self) -> str:
        return "developer_board"

    @property
    def export_hint(self) -> str:
        return "Exports Hailo .har, .hef, and companion artifacts into the configured output directory."

    @property
    def calibration_format(self) -> CalibrationFormat:
        return "stacked_nhwc_uint8"

    @property
    def max_calibration_samples(self) -> int:
        return 1024

    @property
    def config_fields(self) -> list[dict]:
        return [
            {
                "key": "hardware.hw_arch",
                "label": "Target Chip Architecture",
                "type": "select",
                "options": list(HAILO_CHIPS_DFC_5),
                "default": HAILO_CHIPS_DFC_5[0],
                "options_for_version": supported_hailo_chips,
                "required": True,
                "advanced": False,
                "help": "Target Hailo NPU architecture compatible with the selected Hailo DFC container version.",
                "section": "Hardware",
                "icon": "memory",
            },
            self.calibration_folder_field(
                "Optional folder of .png, .jpg, or .jpeg calibration images (synthetic calibration data is generated automatically if no folder is uploaded)."
            ),
            *[
                {**f, "warning_when": _bgr_to_rgb_color_warning}
                if f["key"] == "calibration.preprocessing.color_format"
                else f
                for f in self.preprocessing_config_fields()
            ],
            {
                "key": "optimize.normalization.mode",
                "label": "Insert normalization from UI",
                "type": "checkbox",
                "default": "ui",
                "checked_value": "ui",
                "unchecked_value": "script",
                "required": False,
                "advanced": True,
                "help": (
                    "When checked, ToEdge patches normalization(...) in memory from UI presets; "
                    "when unchecked, uploaded .alls normalization commands are preserved untouched."
                ),
                "section": "Optimization",
                "icon": "tune",
            },
            *[
                {**f, "visible_when": ("optimize.normalization.mode", "ui")}
                if f["key"] == "optimize.normalization.preset"
                else {**f, "visible_when": [("optimize.normalization.mode", "ui"), f["visible_when"]]}
                if "visible_when" in f
                else f
                for f in normalization_config_fields(
                    "optimize.normalization",
                    none_warning=HAILO_NORMALIZATION_NONE_WARNING,
                    section="Optimization",
                    icon="tune",
                    advanced=True,
                )
            ],
            {
                "key": "analytics.data_count",
                "label": "Noise Analysis Sample Count",
                "type": "number",
                "default": 64,
                "required": False,
                "advanced": False,
                "help": (
                    "Recommended: >= 64 representative samples (100-200 practical upper range), "
                    "preferably separate from the calibration set. Runs below 64 samples are labeled "
                    "as limited diagnostics. Note: noise analysis is a diagnostic tool, not a "
                    "substitute for labeled task-accuracy evaluation."
                ),
                "section": "Analytics",
                "icon": "analytics",
            },
            {
                "key": "analytics.dataset_directory",
                "label": "Analysis Dataset Folder",
                "type": "text",
                "default": "",
                "optional": True,
                "required": False,
                "advanced": False,
                "help": "Optional separate analysis dataset folder under cmon/ (e.g. analytics_data) — defaults to calibration set if empty.",
                "section": "Analytics",
                "icon": "analytics",
            },
            {
                "key": "analytics.batch_size",
                "label": "Analysis Batch Size",
                "type": "number",
                "default": 2,
                "required": False,
                "advanced": False,
                "help": "Batch size for noise analysis.",
                "section": "Analytics",
                "icon": "analytics",
            },
            {
                "key": "analytics.action",
                "type": "analytics_panel",
                "section": "Analytics",
                "icon": "analytics",
                "label": "Layer Noise & Sensitivity Analysis",
                "optional": True,
                "required": False,
                "advanced": False,
                "help": (
                    "Runs Parse → Optimize → analyze-noise and generates the interactive Hailo Profiler HTML report "
                    "(SNR, weight/activation histograms) without compiling a .hef."
                ),
            },
            {
                "key": "optimize.model_script",
                "label": "Model Script (.alls)",
                "type": "file",
                "accept": ".alls",
                "dest": "model_script.alls",
                "default": "model_script.alls",
                "optional": True,
                "required": False,
                "advanced": True,
                "on_upload": self.apply_alls_flavor,
                "help": "Upload a Hailo model script (.alls) for optimization and quantization (default script applies standard [0, 255] RGB normalization).",
                "section": "Calibration",
                "icon": "description",
            },
            {
                "key": "optimize.flavor.optimization_level",
                "label": "Optimization Level",
                "type": "slider",
                "min": 0,
                "max": 4,
                "step": 1,
                "default": 2,
                "required": False,
                "advanced": True,
                "level_labels": OPTIMIZATION_LEVEL_LABELS,
                "help": "Controls quantization effort and required calibration dataset size (0–4).",
                "section": "Calibration",
                "icon": "tune",
            },
            {
                "key": "optimize.flavor.compression_level",
                "label": "Compression Level",
                "type": "slider",
                "min": 0,
                "max": 5,
                "step": 1,
                "default": 1,
                "required": False,
                "advanced": True,
                "level_labels": COMPRESSION_LEVEL_LABELS,
                "help": "Controls percentage of weights compressed from 8-bit to 4-bit (0–5).",
                "section": "Calibration",
                "icon": "compress",
            },
            {
                "key": "optimize.layer_overrides",
                "label": "Per-Layer .alls Overrides",
                "type": "text",
                "default": [],
                "optional": True,
                "required": False,
                "advanced": True,
                "help": "Optional list of .alls override commands (e.g. quantization_param(layer, precision_mode=a16_w16)) applied in memory.",
                "section": "Calibration",
                "icon": "tune",
            },
            {
                "key": "parser.end_node_names",
                "label": "End Node Names",
                "type": "text",
                "default": [],
                "optional": True,
                "required": False,
                "advanced": True,
                "help": "Optional JSON list or comma-separated output node names (leave empty to use model outputs).",
                "section": "Parser",
                "icon": "account_tree",
            },
            {
                "key": "compile.compiler_optimization_level",
                "label": "Compiler Optimization Level",
                "disabled_when": lambda cfg: self._performance_override(cfg) is not None,
                "warning_when": lambda cfg: (
                    f"Uploaded performance_param controls this level ({level})."
                    if (level := self._performance_override(cfg)) else None
                ),
                "type": "select",
                "options": ["0", "1", "2", "max"],
                "default": "max",
                "required": False,
                "advanced": True,
                "help": "Compiler search effort (0=first feasible, 1=default, 2/max=exhaustive search for max FPS).",
                "section": "Compile",
                "icon": "speed",
            },
            {
                "key": "compile.resources.max_utilization",
                "label": "Max Resource Utilization",
                "type": "number",
                "min": 0.01,
                "max": 1.0,
                "step": 0.05,
                "default": None,
                "optional": True,
                "required": False,
                "advanced": True,
                "visible_when": lambda cfg: (
                    self._performance_override(cfg) or str((cfg.get("compile") or {}).get("compiler_optimization_level"))
                ) in ("0", "1") or (
                    ((cfg.get("compile") or {}).get("resources") or {}).get("max_utilization") not in (None, "")
                ),
                "help": "Resource utilization cap in (0.0, 1.0]. Leave blank for Auto (Performance Flow level 2/max requires Auto).",
                "section": "Compile",
                "icon": "speed",
            },
            {
                "key": "optimize.calibration_params.calibset_size",
                "label": "Calibset Size",
                "type": "number",
                "min": 1,
                "step": 1,
                "default": None,
                "optional": True,
                "required": False,
                "advanced": True,
                "help": "Optional override for calibration images per optimization step. Leave blank to keep .alls / DFC default.",
                "section": "Calibration Params",
                "icon": "tune",
            },
            {
                "key": "optimize.calibration_params.batch_size",
                "label": "Calibration Batch Size",
                "type": "number",
                "min": 1,
                "step": 1,
                "default": None,
                "optional": True,
                "required": False,
                "advanced": True,
                "help": "Optional override for calibration batch size. Leave blank to keep .alls / DFC default.",
                "section": "Calibration Params",
                "icon": "tune",
            },
            {
                "key": "optimize.compression_params.clear_uploaded_ratios",
                "label": "Clear uploaded ratios when both UI ratios are zero",
                "type": "checkbox",
                "default": False,
                "advanced": True,
                "required": False,
                "help": "Leave off to preserve script ratios at zero defaults. A nonzero UI ratio overrides both script ratios.",
                "section": "Compression Params",
                "icon": "compress",
            },
            {
                "key": "optimize.compression_params.auto_4bit_weights_ratio",
                "label": "Auto 4-bit Weights Ratio",
                "type": "number",
                "min": 0.0,
                "max": 1.0,
                "step": 0.05,
                "default": 0.0,
                "required": False,
                "advanced": True,
                "help": "Fraction of weights compressed to 4-bit (0.0–1.0; cannot be combined with 16-bit ratio > 0).",
                "section": "Compression Params",
                "icon": "compress",
            },
            {
                "key": "optimize.compression_params.auto_16bit_weights_ratio",
                "label": "Auto 16-bit Weights Ratio",
                "type": "select",
                "options": [0.0, 1.0],
                "option_labels": {0.0: "Zero (inherit when both are zero)", 1.0: "Full 16-bit (1.0)"},
                "default": 0.0,
                "required": False,
                "advanced": True,
                "help": "Global 16-bit weights ratio (requires 4-bit ratio == 0.0; unsupported on hailo15l).",
                "section": "Compression Params",
                "icon": "compress",
            },
            {
                "key": "optimize.determinism.enabled",
                "label": "Deterministic Optimization",
                "type": "checkbox",
                "default": False,
                "optional": True,
                "required": False,
                "advanced": True,
                "help": "Enables TF determinism; reduces optimization speed",
                "section": "Determinism",
                "icon": "tune",
            },
            {
                "key": "optimize.determinism.seed",
                "label": "Random Seed",
                "type": "number",
                "min": 0,
                "step": 1,
                "default": 42,
                "required": False,
                "advanced": True,
                "visible_when": ("optimize.determinism.enabled", True),
                "help": "Integer seed >= 0 passed to set_seed(seed=...) when determinism is enabled.",
                "section": "Determinism",
                "icon": "tune",
            },
            {
                "key": "optimize.input_conversion.mode",
                "label": "Input Conversion",
                "type": "select",
                "options": list(HAILO_INPUT_CONVERSION_MODES),
                "option_labels": HAILO_INPUT_CONVERSION_LABELS,
                "default": "none",
                "optional": True,
                "required": False,
                "advanced": True,
                "on_change_updates": _on_input_conversion_mode_change,
                "warning_when": _bgr_to_rgb_color_warning,
                "help": "Optional on-chip color-space conversion inserted immediately after the input layer.",
                "section": "Input Modifications",
                "icon": "tune",
            },
            {
                "key": "optimize.resize.enabled",
                "label": "Enable on-chip / CPU input resize",
                "type": "checkbox",
                "default": False,
                "optional": True,
                "required": False,
                "advanced": True,
                "help": "Insert a Hailo resize(...) layer before normalization; calibration data will use the configured height/width.",
                "section": "Input Modifications",
                "icon": "tune",
            },
            {
                "key": "optimize.resize.height",
                "label": "Resize Input Height",
                "type": "number",
                "min": 1,
                "step": 1,
                "default": None,
                "optional": True,
                "required": False,
                "advanced": True,
                "visible_when": ("optimize.resize.enabled", True),
                "help": "Source input height before resize (positive integer).",
                "section": "Input Modifications",
                "icon": "tune",
            },
            {
                "key": "optimize.resize.width",
                "label": "Resize Input Width",
                "type": "number",
                "min": 1,
                "step": 1,
                "default": None,
                "optional": True,
                "required": False,
                "advanced": True,
                "visible_when": ("optimize.resize.enabled", True),
                "help": "Source input width before resize (positive integer).",
                "section": "Input Modifications",
                "icon": "tune",
            },
            {
                "key": "optimize.resize.method",
                "label": "Resize Method",
                "type": "select",
                "options": list(HAILO_RESIZE_METHODS),
                "default": "bilinear",
                "optional": True,
                "required": False,
                "advanced": True,
                "visible_when": ("optimize.resize.enabled", True),
                "help": "Interpolation method for Hailo input resize.",
                "section": "Input Modifications",
                "icon": "tune",
            },
            {
                "key": "optimize.resize.engine",
                "label": "Resize Engine",
                "type": "select",
                "options": list(HAILO_RESIZE_ENGINES),
                "default": "nn_core",
                "optional": True,
                "required": False,
                "advanced": True,
                "visible_when": ("optimize.resize.enabled", True),
                "help": "Execution engine for Hailo input resize (nn_core or cpu).",
                "section": "Input Modifications",
                "icon": "tune",
            },
            {
                "key": "optimize.nms.meta_arch",
                "label": "NMS Meta Architecture",
                "type": "select",
                "options": ["", *HAILO_NMS_META_ARCHS],
                "option_labels": {"": "None (Disabled)", **{a: a for a in HAILO_NMS_META_ARCHS}},
                "default": "",
                "optional": True,
                "required": False,
                "advanced": True,
                "warning_when": self._nms_json_replacement_warning,
                "help": "Select the detector head architecture to enable Hailo NMS post-processing.",
                "section": "NMS Post-Processing",
                "icon": "tune",
            },
            {
                "key": "optimize.nms.config_json",
                "label": "NMS Config JSON",
                "type": "file",
                "accept": ".json",
                "dest": "nms_config.json",
                "default": "",
                "optional": True,
                "required": False,
                "advanced": True,
                "visible_when": ("optimize.nms.meta_arch", list(HAILO_NMS_META_ARCHS)),
                "help": "Optional Hailo NMS post-processing config JSON. When attached, inline score/IoU/classes thresholds are disabled and read from this file.",
                "section": "NMS Post-Processing",
                "icon": "description",
            },
            {
                "key": "optimize.nms.bbox_decoding_only",
                "label": "BBox Decoding Only",
                "type": "checkbox",
                "default": False,
                "optional": True,
                "required": False,
                "advanced": True,
                "disabled_when": ("optimize.nms.meta_arch", ("", None)),
                "on_change_updates": lambda val: (
                    {"optimize.nms.nms_scores_th": None, "optimize.nms.nms_iou_th": None} if val else {}
                ),
                "help": "Decode bounding boxes only and skip NMS filtering (disables NMS threshold settings).",
                "section": "NMS Post-Processing",
                "icon": "tune",
            },
            {
                "key": "optimize.nms.nms_scores_th",
                "label": "NMS Score Threshold",
                "type": "number",
                "min": 0.0,
                "max": 1.0,
                "step": 0.001,
                "placeholder": "0.2",
                "default": None,
                "optional": True,
                "required": False,
                "advanced": True,
                "disabled_when": [
                    ("optimize.nms.meta_arch", ("", None)),
                    ("optimize.nms.bbox_decoding_only", True),
                    _has_nms_config_json,
                ],
                "help": "Minimum confidence score to keep a detection (0.0–1.0).",
                "section": "NMS Post-Processing",
                "icon": "tune",
            },
            {
                "key": "optimize.nms.nms_iou_th",
                "label": "NMS IoU Threshold",
                "type": "number",
                "min": 0.0,
                "max": 1.0,
                "step": 0.01,
                "placeholder": "0.7",
                "default": None,
                "optional": True,
                "required": False,
                "advanced": True,
                "disabled_when": [
                    ("optimize.nms.meta_arch", ("", None)),
                    ("optimize.nms.bbox_decoding_only", True),
                    _has_nms_config_json,
                ],
                "help": "Intersection-over-Union threshold for suppressing overlapping boxes (0.0–1.0).",
                "section": "NMS Post-Processing",
                "icon": "tune",
            },
            {
                "key": "optimize.nms.classes",
                "label": "Classes",
                "type": "number",
                "min": 1,
                "step": 1,
                "default": None,
                "optional": True,
                "required": False,
                "advanced": True,
                "disabled_when": [
                    ("optimize.nms.meta_arch", ("", None)),
                    ("optimize.nms.bbox_decoding_only", True),
                    _has_nms_config_json,
                ],
                "help": "Number of classes. Leave blank to auto-detect or use the DFC default (80).",
                "section": "NMS Post-Processing",
                "icon": "tune",
            },
            *self.output_fields(),
        ]

    def config_error(self, config: dict) -> str | None:
        path_err = self.path_config_error(config)
        if path_err:
            return path_err
        prep_err = self.preprocessing_config_error(config)
        if prep_err:
            return prep_err
        hw_cfg = (config or {}).get("hardware") or {}
        hw_arch = str(hw_cfg.get("hw_arch") or "").strip()
        if not hw_arch:
            return "Select a Hailo target chip architecture (hardware.hw_arch) before exporting."
        allowed_all = set(HAILO_CHIPS_DFC_3) | set(HAILO_CHIPS_DFC_5)
        if hw_arch not in allowed_all:
            return f"Unsupported Hailo target chip architecture '{hw_arch}'."
        compile_cfg = (config or {}).get("compile") or {}
        comp_lvl = compile_cfg.get("compiler_optimization_level")
        if comp_lvl is not None and str(comp_lvl).strip() != "":
            if str(comp_lvl).strip() not in ("0", "1", "2", "max"):
                return (
                    f"Unsupported Hailo compiler_optimization_level '{comp_lvl}' "
                    "(expected '0', '1', '2', or 'max')."
                )
        if isinstance(compile_cfg, dict) and "resources" in compile_cfg:
            res_cfg = compile_cfg.get("resources")
            res_err = validate_hailo_resources_config(res_cfg)
            if res_err:
                return res_err
            if (
                isinstance(res_cfg, dict)
                and res_cfg.get("max_utilization") not in (None, "")
                and (self._performance_override(config) or str(comp_lvl or "").strip()) in ("2", "max")
            ):
                return "Performance Flow (level 2/max) requires automatic resource utilization."
        opt_cfg = (config or {}).get("optimize") or {}
        if isinstance(opt_cfg, dict) and "calibration_params" in opt_cfg:
            cp_err = validate_hailo_calibration_params(opt_cfg.get("calibration_params"))
            if cp_err:
                return cp_err
        if isinstance(opt_cfg, dict) and "compression_params" in opt_cfg:
            comp_err = validate_hailo_compression_params(opt_cfg.get("compression_params"), hw_arch=hw_arch)
            if comp_err:
                return comp_err
        if isinstance(opt_cfg, dict) and "determinism" in opt_cfg:
            det_err = validate_hailo_determinism_config(opt_cfg.get("determinism"))
            if det_err:
                return det_err
        if isinstance(opt_cfg, dict) and "normalization" in opt_cfg:
            norm_cfg = opt_cfg.get("normalization")
            if isinstance(norm_cfg, dict) and norm_cfg.get("mode") is not None:
                mode_val = str(norm_cfg.get("mode") or "").strip().lower()
                if mode_val not in _NORM_MODES:
                    return (
                        f"Unsupported Hailo normalization mode '{norm_cfg.get('mode')}' "
                        "(expected 'ui' or 'script')."
                    )
            else:
                mode_val = "ui"
            norm_err = validate_normalization_config(norm_cfg)
            if norm_err:
                return norm_err
            if mode_val == "ui":
                raw_script = str(opt_cfg.get("model_script") or "").strip()
                if raw_script:
                    try:
                        alls_path = resolve_cmon_path(self.cmon_dir, raw_script)
                    except ValueError:
                        alls_path = None
                    if alls_path is not None and alls_path.is_file():
                        try:
                            script_text = alls_path.read_text(encoding="utf-8", errors="replace")
                        except OSError:
                            script_text = ""
                        stmts = find_alls_normalization_statements(script_text)
                        if len(stmts) > 1:
                            return (
                                f"Conflict: uploaded .alls script contains {len(stmts)} active "
                                "normalization(...) statements. Switch Normalization Ownership to "
                                "'Preserve uploaded .alls script' or simplify the .alls file."
                            )
        if isinstance(opt_cfg, dict) and "layer_overrides" in opt_cfg:
            raw_overrides = opt_cfg.get("layer_overrides")
            if raw_overrides is not None:
                if isinstance(raw_overrides, str):
                    override_lines = [ln.strip() for ln in raw_overrides.splitlines() if ln.strip()]
                elif isinstance(raw_overrides, list):
                    if not all(isinstance(item, str) for item in raw_overrides):
                        return "Hailo 'optimize.layer_overrides' must be a list of strings."
                    override_lines = [item.strip() for item in raw_overrides if item.strip()]
                else:
                    return "Hailo 'optimize.layer_overrides' must be a list of strings or a newline-separated string."
                for line in override_lines:
                    if "\x00" in line or "\n" in line or "\r" in line:
                        return "Hailo 'optimize.layer_overrides' contains invalid control characters."
                    if any(ch in line for ch in (";", "`", "$")):
                        return f"Invalid Hailo .alls override syntax (unsafe character): {line!r}"
                    if line.count("(") != line.count(")"):
                        return f"Malformed Hailo .alls override (unbalanced parentheses): {line!r}"
                    if not re.fullmatch(
                        r"[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^;`$]*\)|=\s*[A-Za-z_][A-Za-z0-9_]*\s*\([^;`$]*\))\s*",
                        line,
                    ):
                        return f"Invalid Hailo .alls override syntax: {line!r}"

        if hw_arch == "hailo15l":
            combined_parts: list[str] = []
            for section_key in ("optimize", "compile"):
                sec = (config or {}).get(section_key)
                if not isinstance(sec, dict):
                    continue
                raw_script = str(sec.get("model_script") or "").strip()
                if raw_script:
                    try:
                        alls_path = resolve_cmon_path(self.cmon_dir, raw_script)
                    except ValueError:
                        alls_path = None
                    if alls_path is not None and alls_path.is_file():
                        try:
                            combined_parts.append(alls_path.read_text(encoding="utf-8", errors="replace"))
                        except OSError:
                            pass
            if isinstance(opt_cfg, dict) and opt_cfg.get("layer_overrides"):
                raw_ov = opt_cfg.get("layer_overrides")
                if isinstance(raw_ov, str):
                    combined_parts.append(raw_ov)
                elif isinstance(raw_ov, list):
                    combined_parts.extend(str(item) for item in raw_ov if isinstance(item, str))
            if combined_parts:
                h15l_err = validate_hailo15l_script("\n".join(combined_parts), hw_arch=hw_arch)
                if h15l_err:
                    return h15l_err
        if isinstance(opt_cfg, dict) and "input_conversion" in opt_cfg:
            ic_err = validate_hailo_input_conversion_config(opt_cfg.get("input_conversion"))
            if ic_err:
                return ic_err
        if isinstance(opt_cfg, dict) and "resize" in opt_cfg:
            resize_err = validate_hailo_resize_config(opt_cfg.get("resize"))
            if resize_err:
                return resize_err
        if isinstance(opt_cfg, dict) and "nms" in opt_cfg:
            nms_err = validate_hailo_nms_config(opt_cfg.get("nms"))
            if nms_err:
                return nms_err
        nms_cfg = opt_cfg.get("nms") if isinstance(opt_cfg, dict) else None
        raw_cfg_json = str((nms_cfg or {}).get("config_json") or "").strip() if isinstance(nms_cfg, dict) else ""
        if raw_cfg_json:
            try:
                resolved_cfg_json = resolve_cmon_path(self.cmon_dir, raw_cfg_json)
            except ValueError as exc:
                return f"Invalid NMS config JSON path '{raw_cfg_json}': {exc}"
            json_err = validate_nms_config_json_file(resolved_cfg_json)
            if json_err:
                return json_err
        meta_arch = str((nms_cfg or {}).get("meta_arch") or "").strip() if isinstance(nms_cfg, dict) else ""
        if not meta_arch:
            json_rel = extract_alls_nms_json_path(self._read_uploaded_alls_text(config))
            if json_rel:
                try:
                    resolved_json = resolve_cmon_path(self.cmon_dir, json_rel)
                except ValueError:
                    return (
                        f"Uploaded .alls references nms_postprocess('{json_rel}', ...) outside "
                        "the Hailo cmon workspace. Place the JSON file inside "
                        "vendor_containers/hailo/cmon/ or configure NMS Meta-Architecture in the UI."
                    )
                if not resolved_json.is_file():
                    return (
                        f"Uploaded .alls references missing NMS config JSON '{json_rel}'. "
                        "Place the file in vendor_containers/hailo/cmon/ or configure "
                        "NMS Meta-Architecture in the UI instead."
                    )
        analytics_cfg = (config or {}).get("analytics")
        if analytics_cfg is not None:
            if not isinstance(analytics_cfg, dict):
                return "Hailo 'analytics' configuration must be a YAML mapping (dict)."
            dc_err = _validate_positive_int(analytics_cfg.get("data_count"), "analytics.data_count")
            if dc_err:
                return dc_err
            bs_err = _validate_positive_int(analytics_cfg.get("batch_size"), "analytics.batch_size")
            if bs_err:
                return bs_err
        return None

    def sync_config_with_inputs(self, config: dict, model_path: str, inputs: list[dict]) -> dict:
        updated = super().sync_config_with_inputs(config, model_path, inputs)
        if isinstance(updated.get("inputs"), dict):
            updated["inputs"]["onnx"] = model_path
        norm_inputs = (updated.get("model") or {}).get("inputs") or []
        for inp in norm_inputs:
            if not isinstance(inp, dict) or inp.get("layout"):
                continue
            shape = inp.get("shape")
            if (
                isinstance(shape, list)
                and len(shape) == 4
                and all(type(d) is int and d > 0 for d in shape)
                and shape[1] != shape[3]
            ):
                if shape[1] == 3:
                    inp["layout"] = "NCHW"
                elif shape[3] == 3:
                    inp["layout"] = "NHWC"

        if isinstance(updated.get("parser"), dict):
            parser_cfg = updated["parser"]
            all_static_concrete = bool(norm_inputs) and all(
                isinstance(inp, dict)
                and inp.get("name")
                and isinstance(inp.get("shape"), list)
                and inp["shape"]
                and all(type(d) is int and d > 0 for d in inp["shape"])
                for inp in norm_inputs
            )
            if len(norm_inputs) == 1:
                inp = norm_inputs[0]
                if not parser_cfg.get("start_node_names") and inp.get("name"):
                    parser_cfg["start_node_names"] = [inp["name"]]
                if all_static_concrete:
                    parser_cfg["net_input_shapes"] = {inp["name"]: inp["shape"]}
                else:
                    parser_cfg.pop("net_input_shapes", None)
            elif len(norm_inputs) > 1:
                if all_static_concrete:
                    parser_cfg["net_input_shapes"] = {
                        inp["name"]: inp["shape"] for inp in norm_inputs
                    }
                else:
                    parser_cfg.pop("net_input_shapes", None)
        return updated

    def on_model_uploaded(self, config: dict, model_profile: dict | None) -> dict[str, object]:
        """Set default `compression_level` (0 if < 20M params, else 1) unless explicitly set in config or `.alls`."""
        if not isinstance(model_profile, dict):
            return {}
        opt_cfg = (config or {}).get("optimize")
        if isinstance(opt_cfg, dict):
            flavor_cfg = opt_cfg.get("flavor")
            if isinstance(flavor_cfg, dict) and flavor_cfg.get("compression_level") is not None:
                return {}
        prof = model_profile.get("profile") if isinstance(model_profile.get("profile"), dict) else model_profile
        params = prof.get("params") if isinstance(prof, dict) else None
        total_params = params.get("total_params") if isinstance(params, dict) else None
        if isinstance(total_params, bool) or not isinstance(total_params, (int, float)):
            return {}

        raw_script = str(((config or {}).get("optimize") or {}).get("model_script") or "model_script.alls").strip()
        if raw_script:
            try:
                alls_path = resolve_cmon_path(self.cmon_dir, raw_script)
            except ValueError:
                alls_path = None
            if alls_path is not None and alls_path.is_file():
                flavor = parse_alls_flavor(alls_path)
                if "compression_level" in flavor:
                    return {}

        default_comp = 0 if int(total_params) < 20_000_000 else 1
        return {"optimize.flavor.compression_level": default_comp}

    def prepare_calibration(self, config: dict, dest_dir: Path | None = None) -> int:
        if isinstance(config.get("inputs"), dict) and isinstance(config["inputs"].get("calibration"), dict):
            config["inputs"]["calibration"]["path"] = "calibration/data.npy"
        resize_hw = _resolved_resize_hw(config)
        if resize_hw is None:
            return super().prepare_calibration(config, dest_dir=dest_dir)
        from app.core.calibration_pipeline import (
            DEFAULT_PREPROCESSING_CONFIG,
            generate_calibration_dataset,
            resolve_target_hw_dtype_and_layout,
        )

        cal_dir = dest_dir or (self.cmon_dir / "calibration")
        images_dir = cal_dir / "images"
        _, _, dtype, layout = resolve_target_hw_dtype_and_layout(config, self.cmon_dir)
        cal_cfg = (config or {}).get("calibration") or {}
        prep_cfg = cal_cfg.get("preprocessing") if isinstance(cal_cfg, dict) else None
        prep = prep_cfg if isinstance(prep_cfg, dict) else {}
        norm_cfg = cal_cfg.get("normalization") if isinstance(cal_cfg, dict) else None
        return generate_calibration_dataset(
            images_dir=images_dir,
            output_dir=cal_dir,
            target_h=resize_hw[0],
            target_w=resize_hw[1],
            dtype=dtype,
            fmt=self.calibration_format,
            max_samples=self.max_calibration_samples,
            overwrite=True,
            layout=layout,
            use_cache=True,
            resize_strategy=str(prep.get("resize_strategy") or DEFAULT_PREPROCESSING_CONFIG["resize_strategy"]),
            interpolation=str(prep.get("interpolation") or DEFAULT_PREPROCESSING_CONFIG["interpolation"]),
            pad_value=int(prep["pad_value"]) if prep.get("pad_value") is not None else int(DEFAULT_PREPROCESSING_CONFIG["pad_value"]),
            pad_position=str(prep.get("pad_position") or DEFAULT_PREPROCESSING_CONFIG["pad_position"]),
            color_format=str(prep.get("color_format") or DEFAULT_PREPROCESSING_CONFIG["color_format"]),
            normalization=norm_cfg if isinstance(norm_cfg, dict) else None,
        )

    def prepare_synthetic_calibration(
        self,
        config: dict,
        dest_dir: Path | None = None,
        inputs: list[dict] | None = None,
        seed: int = 42,
    ) -> int:
        if isinstance(config.get("inputs"), dict) and isinstance(config["inputs"].get("calibration"), dict):
            config["inputs"]["calibration"]["path"] = "calibration/data.npy"
        resize_hw = _resolved_resize_hw(config)
        if resize_hw is not None and not inputs:
            from app.core.model_inputs import extract_shape_hw_and_layout, inspect_inputs

            model_cfg = (config or {}).get("model") or {}
            raw_inputs = list(model_cfg["inputs"]) if model_cfg.get("inputs") else []
            if not raw_inputs and model_cfg.get("path"):
                model_file = resolve_cmon_path(self.cmon_dir, str(model_cfg["path"]))
                raw_inputs = inspect_inputs(model_file)
            if raw_inputs:
                inp = dict(raw_inputs[0])
                shape = list(inp.get("shape") or [])
                try:
                    _, _, layout = extract_shape_hw_and_layout(shape)
                except ValueError:
                    layout = "NCHW"
                if len(shape) == 4:
                    if layout == "NHWC":
                        shape[1], shape[2] = resize_hw[0], resize_hw[1]
                    else:
                        shape[2], shape[3] = resize_hw[0], resize_hw[1]
                    inp["shape"] = shape
                    inputs = [inp, *raw_inputs[1:]]
        return super().prepare_synthetic_calibration(config, dest_dir=dest_dir, inputs=inputs, seed=seed)

    def docker_image(self) -> str:
        return os.environ.get("HAILO_IMAGE") or "hailo-local:5.3"

    def docker_command(self, config_path: Path) -> list[str]:
        return ["python3", "-m", "app.convert", "--config", str(config_path)]

    @property
    def supports_analytics(self) -> bool:
        return True

    def analytics_docker_command(self, config_path: Path) -> list[str]:
        return [*self.docker_command(config_path), "--analyze-only"]

    def _analytics_output_file(self, config: dict | None, filename: str) -> Path:
        out_cfg = (config or {}).get("output")
        raw_dir = "output/"
        if isinstance(out_cfg, dict) and str(out_cfg.get("directory") or "").strip():
            raw_dir = str(out_cfg["directory"]).strip()
        out_dir = resolve_cmon_path(self.cmon_dir, raw_dir)
        return resolve_cmon_path(self.cmon_dir, out_dir / filename)

    def analytics_report_path(self, config: dict) -> Path:
        return self._analytics_output_file(config, "analytics_report.html")

    def analytics_summary_path(self, config: dict) -> Path:
        return self._analytics_output_file(config, "analytics_summary.json")

    def suggest_analytics_overrides(self, summary: dict | None, config: dict) -> dict:
        """
        Suggest 16-bit (`precision_mode=a16_w16`) `.alls` overrides for `< 10 dB` layers
        when supported by the target `hardware.hw_arch`. Never auto-applies overrides.
        - `coverage_status == "unavailable"`: returns `{}` (cannot suggest overrides).
        - `coverage_status == "partial"`: suggests overrides for flagged layers with a partial-coverage note.
        """
        if not isinstance(summary, dict):
            return {}
        coverage_status = str(summary.get("coverage_status") or "").strip().lower()
        if coverage_status == "unavailable":
            return {}
        raw_low = summary.get("low_snr_layers")
        if not isinstance(raw_low, list) or not raw_low:
            return {}

        hw_arch = str(((config or {}).get("hardware") or {}).get("hw_arch") or "").strip().lower()
        if hw_arch == "hailo15l":
            return {
                "target_key": "optimize.layer_overrides",
                "lines": [],
                "note": "16-bit (a16_w16) overrides are not supported on Hailo-15L.",
            }

        unsupported_types = {"input_layer", "output_layer", "const", "constant"}
        lines: list[str] = []
        seen_names: set[str] = set()
        for item in raw_low:
            if not isinstance(item, dict):
                continue
            raw_name = str(item.get("name") or "").strip()
            lname = raw_name.rsplit("/", 1)[-1].strip() if raw_name else ""
            if not lname or lname in seen_names:
                continue
            ltype = str(item.get("layer_type") or "unknown").strip().lower()
            if ltype in unsupported_types:
                continue
            seen_names.add(lname)
            lines.append(f"quantization_param({lname}, precision_mode=a16_w16)")

        if not lines:
            return {}
        note: str | None = None
        if coverage_status == "partial":
            note = (
                "SNR analysis coverage was partial; overrides are suggested only for "
                "flagged layers in the analyzed subset."
            )
        return {
            "target_key": "optimize.layer_overrides",
            "lines": lines,
            "note": note,
        }

    @property
    def supports_preflight(self) -> bool:
        return True

    def run_preflight(self, force_refresh: bool = False, config: dict | None = None) -> dict | None:
        """
        Execute `python3 -m app.main --preflight` inside the Hailo worker container for the SDK
        version selected in `config`, caching the JSON result keyed by image digest (or tag).
        """
        from app.core.docker_runner import (
            DockerRunner,
            inspect_image_provenance,
            is_docker_gpu_available,
        )

        image = self.resolve_docker_image(config)
        cache_key = image
        try:
            prov = inspect_image_provenance(image)
            if isinstance(prov, dict):
                digests = prov.get("repo_digests")
                if isinstance(digests, list) and digests:
                    cache_key = str(digests[0])
                elif prov.get("image_id"):
                    cache_key = str(prov["image_id"])
        except Exception:
            pass

        if not force_refresh and cache_key in _PREFLIGHT_CACHE:
            return dict(_PREFLIGHT_CACHE[cache_key])

        runner = None
        cid = None
        try:
            runner = DockerRunner()
            use_gpu = is_docker_gpu_available(getattr(runner, "client", None))
            # The SDK image ships only the DFC wheel, so mount the worker package read-only.
            cid = runner.run_container(
                image,
                command=["python3", "-m", "app.main", "--preflight"],
                volumes={str(self.cmon_dir / "app"): {"bind": "/workspace/cmon/app", "mode": "ro"}},
                working_dir="/workspace/cmon",
                use_gpu=use_gpu,
            )
            chunks = [
                c.decode("utf-8", errors="replace") if isinstance(c, (bytes, bytearray)) else str(c)
                for c in runner.stream_logs(cid)
            ]
            runner.wait(cid, timeout=30)
            raw_out = "".join(chunks).strip()
            for line in reversed(raw_out.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    parsed = json.loads(line)
                    if isinstance(parsed, dict):
                        _PREFLIGHT_CACHE[cache_key] = dict(parsed)
                        return parsed
            return None
        except Exception:
            return None
        finally:
            if runner is not None:
                if cid is not None:
                    try:
                        runner.remove(cid)
                    except Exception:
                        pass
                try:
                    runner.close()
                except Exception:
                    pass

    def evaluate_effective_settings(
        self,
        config: dict,
        preflight: dict | None,
        dataset_size: int | None,
    ) -> dict | None:
        flavor = ((config or {}).get("optimize") or {}).get("flavor") or {}
        raw_req = flavor.get("optimization_level", 2)
        try:
            req_level = int(raw_req)
        except (TypeError, ValueError):
            req_level = 2
        gpu_avail = bool((preflight or {}).get("gpu_available")) if isinstance(preflight, dict) else False
        return resolve_effective_hailo_optimization(
            requested_level=req_level,
            dataset_size=dataset_size,
            gpu_available=gpu_avail,
        )

    def _compile_source(self, config: dict) -> str:
        compile_cfg = config.get("compile") or {}
        if compile_cfg.get("model_script"):
            return self._read_uploaded_alls_text({"optimize": compile_cfg})
        return self._read_uploaded_alls_text(config)

    def _performance_override(self, config: dict) -> str | None:
        directives = extract_alls_compile_directives(self._compile_source(config))
        if any(d["name"] == "performance_param" for d in directives):
            return _uploaded_performance_level(directives) or "script default"
        return None

    def _read_uploaded_alls_text(self, config: dict | None) -> str:
        opt_cfg = (config or {}).get("optimize") or {}
        if not isinstance(opt_cfg, dict):
            return ""
        raw_script = str(opt_cfg.get("model_script") or "").strip()
        if not raw_script:
            return ""
        try:
            alls_path = resolve_cmon_path(self.cmon_dir, raw_script)
        except ValueError:
            return ""
        if not alls_path.is_file():
            return ""
        try:
            return alls_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def _nms_json_replacement_warning(self, config: dict) -> str | None:
        opt_cfg = (config or {}).get("optimize") or {}
        nms_cfg = opt_cfg.get("nms") if isinstance(opt_cfg, dict) else None
        raw_cfg_json = str((nms_cfg or {}).get("config_json") or "").strip() if isinstance(nms_cfg, dict) else ""
        if raw_cfg_json:
            try:
                resolved_cfg_json = resolve_cmon_path(self.cmon_dir, raw_cfg_json)
            except ValueError as exc:
                return f"Invalid NMS config JSON path '{raw_cfg_json}': {exc}"
            json_err = validate_nms_config_json_file(resolved_cfg_json)
            if json_err:
                return json_err
        meta_arch = str((nms_cfg or {}).get("meta_arch") or "").strip() if isinstance(nms_cfg, dict) else ""
        if not meta_arch:
            return None
        json_rel = extract_alls_nms_json_path(self._read_uploaded_alls_text(config))
        if not json_rel:
            return None
        return (
            f'UI NMS settings will replace the uploaded .alls JSON-backed nms_postprocess("{json_rel}", ...) '
            "call, dropping custom anchors/layer bindings from that JSON "
            "(DFC does not allow mixing a JSON path with inline NMS arguments)."
        )

    def build_effective_script(self, config: dict) -> dict | None:
        """
        Build the effective `.alls` script matching `converter.py`'s runtime pipeline
        (normalization + layer_overrides + model_optimization_flavor) without mutating disk.
        """
        opt_cfg = (config or {}).get("optimize") or {}
        if not isinstance(opt_cfg, dict):
            opt_cfg = {}

        uploaded_text = ""
        model_script_path = str(opt_cfg.get("model_script") or "").strip()
        if model_script_path:
            try:
                resolved_script = resolve_cmon_path(self.cmon_dir, model_script_path)
            except ValueError:
                resolved_script = None
            if resolved_script is not None and resolved_script.is_file():
                try:
                    uploaded_text = resolved_script.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    uploaded_text = ""

        base_script = uploaded_text.strip()
        if "normalization" in opt_cfg and opt_cfg.get("normalization") is not None:
            base_script = patch_alls_normalization(base_script, opt_cfg.get("normalization"))

        if opt_cfg.get("resize"):
            base_script = patch_alls_resize(base_script, opt_cfg.get("resize"))

        if opt_cfg.get("input_conversion"):
            base_script = patch_alls_input_conversion(base_script, opt_cfg.get("input_conversion"))

        if opt_cfg.get("layer_overrides"):
            base_script = patch_alls_layer_overrides(base_script, opt_cfg.get("layer_overrides"))

        if opt_cfg.get("calibration_params"):
            base_script = patch_alls_calibration_params(base_script, opt_cfg.get("calibration_params"))

        if opt_cfg.get("compression_params"):
            base_script = patch_alls_compression_params(base_script, opt_cfg.get("compression_params"))

        if opt_cfg.get("determinism"):
            base_script = patch_alls_determinism(base_script, opt_cfg.get("determinism"))

        if opt_cfg.get("nms"):
            nms_cfg = opt_cfg.get("nms")
            cfg_json_path: str | None = None
            if isinstance(nms_cfg, dict):
                raw_json = str(nms_cfg.get("config_json") or "").strip()
                if raw_json:
                    try:
                        resolved_json = resolve_cmon_path(self.cmon_dir, raw_json)
                        rel_json = resolved_json.resolve().relative_to(self.cmon_dir.resolve()).as_posix()
                        cfg_json_path = f"/workspace/cmon/{rel_json}"
                    except ValueError:
                        cfg_json_path = raw_json
            base_script = patch_alls_nms_postprocess(base_script, nms_cfg, config_json_path=cfg_json_path)

        flavor = opt_cfg.get("flavor") or {}
        if isinstance(flavor, dict) and flavor:
            base_script = patch_alls_flavor(base_script, flavor)

        effective_text = (base_script + "\n") if base_script else ""
        compile_reconciled = reconcile_hailo_compile_script(
            self._compile_source(config),
            (config or {}).get("compile") if isinstance(config, dict) else None,
        )
        return {
            "uploaded_text": uploaded_text,
            "effective_text": effective_text,
            "changed": effective_text.strip() != uploaded_text.strip(),
            "filename": "effective_model_script.alls",
            "compile_script": compile_reconciled["compile_script"],
            "compile_directives": compile_reconciled["directives"],
            "compile_performance_source": compile_reconciled["performance_source"],
        }

    def apply_alls_flavor(self, alls_path: Path) -> dict[str, object]:
        """
        Return config key updates parsed from an uploaded `.alls` script:
        - `optimization_level` and `compression_level` from `model_optimization_flavor(...)`
        - Automatically sets `optimize.normalization.mode = "script"` if the script contains
          multiple normalization calls, extra args, multi-input LHS, or custom values.
        """
        parsed = parse_alls_flavor(alls_path)
        updates: dict[str, object] = {}
        if "optimization_level" in parsed:
            updates["optimize.flavor.optimization_level"] = parsed["optimization_level"]
        if "compression_level" in parsed:
            updates["optimize.flavor.compression_level"] = parsed["compression_level"]

        if alls_path.is_file():
            try:
                raw_text = alls_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                raw_text = ""
            stmts = find_alls_normalization_statements(raw_text)
            if len(stmts) > 1 or (len(stmts) == 1 and stmts[0]["is_complex"]):
                updates["optimize.normalization.mode"] = "script"
            elif len(stmts) == 1:
                mean, std = stmts[0]["mean"], stmts[0]["std"]
                preset = match_normalization_preset(mean, std)
                if preset == "custom":
                    updates["optimize.normalization.mode"] = "script"
                else:
                    updates["optimize.normalization.mode"] = "ui"
                    updates["optimize.normalization.preset"] = preset
                    updates["optimize.normalization.mean"] = mean
                    updates["optimize.normalization.std"] = std
        return updates

    def input_error(self, inputs: list[dict]) -> str | None:
        return validate_single_input(inputs, vendor_label="Hailo", require_4d_rgb=True)

    def summarize_settings(self, config: dict) -> str:
        cfg = config or {}
        parts: list[str] = []
        hw_arch = (cfg.get("hardware", {}) or {}).get("hw_arch")
        if hw_arch:
            parts.append(str(hw_arch))
        flavor = (cfg.get("optimize", {}) or {}).get("flavor", {}) or {}
        opt_lvl = flavor.get("optimization_level")
        comp_lvl = flavor.get("compression_level")
        if opt_lvl is not None or comp_lvl is not None:
            parts.append(
                f"Opt {opt_lvl if opt_lvl is not None else 2} / Comp {comp_lvl if comp_lvl is not None else 1}"
            )
        nms_arch = str(((cfg.get("optimize", {}) or {}).get("nms", {}) or {}).get("meta_arch") or "").strip()
        if nms_arch:
            parts.append(f"NMS {nms_arch}")
        return " · ".join(parts) if parts else "Default"

    def artifact_candidates(
        self,
        out_dir: Path,
        out_name: str,
        config: dict,
    ) -> tuple[list[Path], list[Path]]:
        primary = [out_dir / f"{out_name}.hef"]
        companion: list[Path] = [
            out_dir / f"{out_name}.compiled.har",
            out_dir / f"{out_name}.optimized.har",
            out_dir / f"{out_name}.parsed.har",
            out_dir / "effective_compile_script.alls",
            out_dir / "effective_model_script.alls",
            out_dir / "config.yaml",
        ]
        seen = {p.name for p in companion}
        default_auto = out_dir / f"{out_name}.auto.alls"
        companion.append(default_auto)
        seen.add(default_auto.name)
        if out_dir.is_dir():
            for auto_path in sorted(out_dir.glob("*.auto.alls")):
                if auto_path.is_file() and auto_path.name not in seen:
                    companion.append(auto_path)
                    seen.add(auto_path.name)
        return primary, companion

    def format_artifact_name(self, out_name: str, existing_primary: list[Path]) -> str:
        if existing_primary:
            return existing_primary[0].name
        return f"{out_name}.hef"
