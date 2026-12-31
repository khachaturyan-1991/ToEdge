from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import inspect
import json
import math
import os
import platform
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile

os.environ["LC_ALL"] = "C"
os.environ["LANG"] = "C"
os.environ["LANGUAGE"] = "C"
os.environ.setdefault("USER", "root")

import numpy as np
import yaml
import onnx
try:
    import tensorflow as tf
except ImportError:  # pragma: no cover - allows importing helper functions outside Hailo container
    tf = None  # type: ignore[assignment]
try:
    from hailo_sdk_client import ClientRunner
    from hailo_sdk_common.paths_manager.paths import SDKPaths
except ImportError:  # pragma: no cover - allows importing helper functions outside Hailo container
    ClientRunner = None  # type: ignore[assignment,misc]
    SDKPaths = None  # type: ignore[assignment,misc]
try:
    from hailo_sdk_client.exposed_definitions import Dims
except ImportError:  # pragma: no cover - older SDK versions or host unit tests
    Dims = None  # type: ignore[assignment,misc]

ROOT = Path(__file__).resolve().parent.parent


def _read_linux_ram_gb() -> tuple[float, float]:
    """Read `(ram_total_gb, ram_available_gb)` from `/proc/meminfo` (or OS fallback)."""
    total_kb = 0.0
    avail_kb = 0.0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("MemTotal:"):
                    total_kb = float(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = float(line.split()[1])
        except Exception:
            pass
    if total_kb > 0.0:
        return round(total_kb / (1024.0 * 1024.0), 2), round(avail_kb / (1024.0 * 1024.0), 2)
    return 0.0, 0.0


def _detect_hailo_sdk_version() -> str | None:
    try:
        import importlib.metadata as _md

        for pkg in ("hailo-dataflow-compiler", "hailo_dataflow_compiler"):
            try:
                return str(_md.version(pkg))
            except Exception:
                continue
    except Exception:
        pass
    try:
        import hailo_sdk_client as _hsc

        ver = getattr(_hsc, "__version__", None)
        if ver:
            return str(ver)
    except Exception:
        pass
    return None


def resolve_effective_hailo_optimization(
    requested_level: int,
    dataset_size: int | None,
    gpu_available: bool,
) -> dict[str, object]:
    """
    Evaluate documented Hailo DFC optimization_level constraints against runtime mode
    and calibration dataset size. Kept in sync with `app/vendors/hailo.py`.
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


def collect_hailo_preflight() -> dict[str, object]:
    """Probe the Hailo worker runtime environment and return a JSON-serializable dict."""
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    hailo_sdk_version = _detect_hailo_sdk_version()
    tf_version = str(getattr(tf, "__version__", "")) if tf is not None else None
    if tf_version == "":
        tf_version = None
    arch = platform.machine()
    ram_total_gb, ram_available_gb = _read_linux_ram_gb()

    tf_gpus: list[str] = []
    if tf is not None:
        try:
            cfg_mod = getattr(tf, "config", None)
            list_fn = getattr(cfg_mod, "list_physical_devices", None)
            if callable(list_fn):
                for dev in list_fn("GPU") or ():
                    tf_gpus.append(str(getattr(dev, "name", dev)))
        except Exception:
            tf_gpus = []

    gpu_available = bool(tf_gpus)
    warnings: list[str] = []
    if arch.lower() not in ("x86_64", "amd64"):
        warnings.append(f"Non-x86_64 architecture detected ({arch}); Hailo DFC targets x86_64 Linux.")
    if ram_total_gb > 0.0 and ram_total_gb < 16.0:
        warnings.append(f"Low system RAM ({ram_total_gb:.1f} GB < 16 GB minimum required by Hailo DFC).")
    elif ram_total_gb > 0.0 and ram_total_gb < 32.0:
        warnings.append(f"RAM is {ram_total_gb:.1f} GB (32 GB+ recommended for Hailo DFC optimization).")
    if not gpu_available:
        warnings.append("No TensorFlow-visible GPU detected; running in CPU-only mode.")

    return {
        "python_version": python_version,
        "hailo_sdk_version": hailo_sdk_version,
        "tensorflow_version": tf_version,
        "arch": arch,
        "ram_total_gb": ram_total_gb,
        "ram_available_gb": ram_available_gb,
        "tf_gpus": tf_gpus,
        "gpu_available": gpu_available,
        "execution_mode": "gpu" if gpu_available else "cpu",
        "warnings": warnings,
    }


def _coerce_positive_float(val: object) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fval = float(val)
        return fval if fval > 0 else None
    if isinstance(val, str):
        cleaned = val.strip().lower().replace("fps", "").replace("ms", "").strip()
        try:
            fval = float(cleaned)
            return fval if fval > 0 else None
        except ValueError:
            return None
    return None


def _coerce_latency_ms(val: object, key_name: str = "") -> float | None:
    """Coerce a Hailo latency field to milliseconds, honoring explicit `_us` / `_sec` / `_s` unit suffixes."""
    k_lower = str(key_name or "").lower()
    if isinstance(val, str):
        s_lower = val.strip().lower()
        if s_lower.endswith("us"):
            raw = _coerce_positive_float(s_lower[:-2].strip())
            return (raw / 1000.0) if raw is not None else None
        if s_lower.endswith("ms"):
            return _coerce_positive_float(s_lower[:-2].strip())
        if s_lower.endswith("s") and not s_lower.endswith("fps"):
            raw = _coerce_positive_float(s_lower[:-1].strip())
            return (raw * 1000.0) if raw is not None else None
    num = _coerce_positive_float(val)
    if num is None:
        return None
    if k_lower.endswith("_us") or "microsecond" in k_lower:
        return num / 1000.0
    if k_lower.endswith("_sec") or k_lower.endswith("_s"):
        return num * 1000.0
    return num


def _search_metric_keys(obj: object, candidate_keys: tuple[str, ...], *, is_latency: bool = False) -> float | None:
    """Search known Hailo DFC profiler summary dictionaries for an explicit metric key."""
    if isinstance(obj, dict):
        lower_map = {str(k).lower(): (str(k), v) for k, v in obj.items()}
        for key in candidate_keys:
            if key in lower_map:
                orig_k, raw_v = lower_map[key]
                coerced = (
                    _coerce_latency_ms(raw_v, orig_k)
                    if is_latency
                    else _coerce_positive_float(raw_v)
                )
                if coerced is not None:
                    return coerced
        for sec_name in ("performance", "summary", "hw_summary", "latency", "throughput", "metrics"):
            if sec_name in lower_map and isinstance(lower_map[sec_name][1], (dict, list)):
                found = _search_metric_keys(lower_map[sec_name][1], candidate_keys, is_latency=is_latency)
                if found is not None:
                    return found
        for _, raw_v in lower_map.values():
            if isinstance(raw_v, (dict, list)):
                found = _search_metric_keys(raw_v, candidate_keys, is_latency=is_latency)
                if found is not None:
                    return found
    elif isinstance(obj, list):
        for item in obj:
            found = _search_metric_keys(item, candidate_keys, is_latency=is_latency)
            if found is not None:
                return found
    return None


def extract_hailo_profile_metrics(profile_export: object) -> tuple[float | None, float | None]:
    """
    Extract `(latency_ms, fps)` from `ClientRunner.profile()` output without inventing missing values.

    `ClientRunner.profile()` returns `(summary_json, csv_table, latency_data, accuracy_data)`.
    Note: Hailo pipelined / multi-context throughput (`fps`) is NOT the reciprocal of single-frame
    `latency_ms`, so missing latency is never fabricated as `1000.0 / fps` (nor vice versa).
    """
    summary_obj: object = None
    latency_obj: object = None

    if isinstance(profile_export, (tuple, list)):
        if len(profile_export) >= 1:
            summary_obj = profile_export[0]
        if len(profile_export) >= 3:
            latency_obj = profile_export[2]
    else:
        summary_obj = profile_export

    if isinstance(summary_obj, (bytes, bytearray)):
        summary_obj = summary_obj.decode("utf-8", errors="replace")
    if isinstance(summary_obj, str):
        text = summary_obj.strip()
        if text.startswith("{") or text.startswith("["):
            try:
                summary_obj = json.loads(text)
            except json.JSONDecodeError:
                pass

    if isinstance(latency_obj, (bytes, bytearray)):
        latency_obj = latency_obj.decode("utf-8", errors="replace")
    if isinstance(latency_obj, str):
        text = latency_obj.strip()
        if text.startswith("{") or text.startswith("["):
            try:
                latency_obj = json.loads(text)
            except json.JSONDecodeError:
                pass

    fps = _search_metric_keys(
        summary_obj,
        ("fps", "hw_fps", "max_fps", "frames_per_second", "stream_fps"),
        is_latency=False,
    )
    latency_keys = (
        "latency_ms",
        "hw_latency_ms",
        "total_latency_ms",
        "batch_latency_ms",
        "latency_us",
        "hw_latency_us",
        "latency_sec",
        "latency_s",
        "hw_latency",
        "total_latency",
        "latency",
    )
    latency_ms = _search_metric_keys(summary_obj, latency_keys, is_latency=True)
    if latency_ms is None and latency_obj is not None:
        direct_lat = _coerce_latency_ms(latency_obj)
        if direct_lat is not None:
            latency_ms = direct_lat
        else:
            latency_ms = _search_metric_keys(latency_obj, latency_keys, is_latency=True)

    return latency_ms, fps


LOW_SNR_THRESHOLD_DB = 10.0

_HAILO_NORM_PRESETS: dict[str, tuple[list[float], list[float]] | None] = {
    "zero_one": ([0.0, 0.0, 0.0], [255.0, 255.0, 255.0]),
    "imagenet": ([123.675, 116.28, 103.53], [58.395, 57.12, 57.375]),
    "neg_one_one": ([127.5, 127.5, 127.5], [127.5, 127.5, 127.5]),
    "caffe": ([123.675, 116.28, 103.53], [1.0, 1.0, 1.0]),
    "clip": ([122.771, 116.746, 104.094], [68.501, 66.632, 70.323]),
    "none": None,
    "custom": None,
}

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
    Handles multiline calls, optional LHS assignment(s) (`norm1 = ...` or `n1, n2 = ...`),
    and extra positional/keyword arguments.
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
                # Unbalanced call; advance past `normalization`
                i = after_pos
                continue
            close_idx = k - 1
            # Walk back to start of line to capture optional LHS assignment(s)
            line_start = script_text.rfind("\n", 0, i) + 1
            before_norm = script_text[line_start:i]
            if _NORM_LHS_RE.match(before_norm):
                stmt_start = line_start
                prefix = before_norm
            else:
                stmt_start = i
                prefix = ""
            # Consume trailing horizontal whitespace and inline comment on the closing line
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
    Never modifies `.alls` files on disk.
    - `mode == 'script'`: return `script_text` untouched (no insert, rewrite, or strip).
    - `mode == 'ui'`:
      - >1 active `normalization(...)` statements: raise a clear conflict ValueError.
      - 1 statement & `preset != 'none'`: replace only mean/std args in place, preserving
        LHS name(s), position, multiline layout, trailing args, and comments.
      - `preset == 'none'`: cleanly remove the entire active `normalization(...)` statement.
      - 0 statements & `preset != 'none'`: prepend `normalization1 = normalization(mean, std)`.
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
    if preset not in _HAILO_NORM_PRESETS:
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
        # Also remove the single trailing newline if removing a whole line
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
        vals = _HAILO_NORM_PRESETS[preset]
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
    (non-commented) line is not already present. Never modifies `.alls` files on disk.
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


COMPILE_STAGE_DIRECTIVES: tuple[str, ...] = (
    "allocator_param",
    "platform_param",
    "performance_param",
    "resources_param",
)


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


def patch_alls_resize(script_text: str, resize_cfg: dict | None) -> str:
    """
    Statement-aware in-memory patcher for `resize(...)` calls in `.alls` scripts.
    Places `resize1 = resize(...)` after `normalization(...)` and before `input_conversion(...)`
    so Hailo DFC executes `input -> input_conversion -> resize -> normalization -> model`.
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
    Kept in sync with `app/vendors/hailo.py`.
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
    Kept in sync with `app/vendors/hailo.py`.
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


_NOISE_RESULTS_MARKER = "/layer_noise_analysis/noise_results/"
_NON_ANALYZABLE_LAYER_TYPES = frozenset({"input_layer", "output_layer", "const", "constant"})


def _extract_scalar_snr_db(val: object) -> float | None:
    """
    Extract a finite scalar float dB value from numeric scalars, 1-element lists,
    or numpy arrays (e.g. `val[0].tolist()`). For multi-element numeric arrays/lists,
    returns the worst-case `min` rather than averaging.
    """
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    if isinstance(val, np.ndarray):
        if val.size == 0:
            return None
        try:
            flat = val.reshape(-1)
            if flat.size == 1:
                raw_item = flat[0].tolist() if hasattr(flat[0], "tolist") else flat[0]
                return _extract_scalar_snr_db(raw_item)
            vals = [float(x) for x in flat.tolist() if isinstance(x, (int, float)) and not isinstance(x, bool)]
            finite_vals = [v for v in vals if math.isfinite(v)]
            return min(finite_vals) if finite_vals else None
        except Exception:
            return None
    if isinstance(val, (list, tuple)):
        if not val:
            return None
        if len(val) == 1:
            return _extract_scalar_snr_db(val[0])
        finite_vals: list[float] = []
        for item in val:
            s = _extract_scalar_snr_db(item)
            if s is not None:
                finite_vals.append(s)
        return min(finite_vals) if finite_vals else None
    return None


def _parse_noise_result_key(key: object) -> tuple[str, str] | None:
    """
    Parse documented Hailo DFC statistics key:
    `<layer.name>/layer_noise_analysis/noise_results/<output_layer>`
    Returns `(layer_name_without_scope, output_layer)` or `None`.
    """
    if not isinstance(key, str) or _NOISE_RESULTS_MARKER not in key:
        return None
    raw_layer, raw_output = key.split(_NOISE_RESULTS_MARKER, 1)
    raw_layer = raw_layer.strip()
    raw_output = raw_output.strip()
    if not raw_layer or not raw_output:
        return None
    layer_name = raw_layer.rsplit("/", 1)[-1].strip()
    out_name = raw_output.rsplit("/", 1)[-1].strip()
    if not layer_name or not out_name:
        return None
    return layer_name, out_name


def _record_per_output_snr(
    per_layer_outputs: dict[str, dict[str, float]],
    layer_name: str,
    output_layer: str,
    snr_db: float,
) -> None:
    bucket = per_layer_outputs.setdefault(layer_name, {})
    if output_layer not in bucket:
        bucket[output_layer] = snr_db
    else:
        bucket[output_layer] = min(bucket[output_layer], snr_db)


def _scan_stats_container(
    stats: object,
    hn_layer_names: list[str],
    output_layers: list[str],
    per_layer_outputs: dict[str, dict[str, float]],
) -> None:
    """Read documented `<layer>/layer_noise_analysis/noise_results/<out_layer>` entries."""
    if stats is None:
        return

    # 1. If stats exposes full keys directly (dict or Mapping-like), parse them directly
    if isinstance(stats, dict):
        for k, v in stats.items():
            parsed = _parse_noise_result_key(k)
            if parsed is not None:
                lname, out_name = parsed
                snr = _extract_scalar_snr_db(v)
                if snr is not None:
                    _record_per_output_snr(per_layer_outputs, lname, out_name, snr)

    # 2. If stats exposes `.get()` (e.g. Hailo `ModelParams` or plain dict), query documented keys
    get_fn = getattr(stats, "get", None)
    if callable(get_fn) and hn_layer_names and output_layers:
        for raw_lname in hn_layer_names:
            clean_lname = raw_lname.rsplit("/", 1)[-1].strip()
            for out_name in output_layers:
                if out_name in per_layer_outputs.get(clean_lname, {}):
                    continue
                for candidate_layer in (raw_lname, clean_lname):
                    key = f"{candidate_layer}{_NOISE_RESULTS_MARKER}{out_name}"
                    try:
                        raw_val = get_fn(key)
                    except Exception:
                        raw_val = None
                    snr = _extract_scalar_snr_db(raw_val)
                    if snr is not None:
                        _record_per_output_snr(per_layer_outputs, clean_lname, out_name, snr)
                        break


def extract_hailo_layer_snr_details(
    runner: object,
    har_path: str | Path | None = None,
    *,
    threshold_db: float = LOW_SNR_THRESHOLD_DB,
) -> dict[str, object]:
    """
    Documented Hailo DFC statistics adapter for `layer_noise_analysis/noise_results`:
    - Primary source: `runner.get_params_statistics()` (supports `.get()`-only `ModelParams` and `dict`)
      combined with `runner.get_hn_model()` / `runner.get_hn_dict()`.
    - Fallback source: `tar.gz` HAR archive read via `tarfile.open(har_path, "r:*")`.
    - Never averages SNR across output layers; flags layers by minimum (worst-case) SNR.
    - Computes explicit `coverage_status`: `"unavailable"`, `"partial"`, or `"complete"`.
    """
    hn_layer_names: list[str] = []
    seen_hn_layers: set[str] = set()
    layer_types: dict[str, str] = {}
    output_layers: list[str] = []
    seen_outputs: set[str] = set()
    per_layer_outputs: dict[str, dict[str, float]] = {}

    def _add_hn_layer(raw_name: object, raw_type: object = None, *, is_output: bool = False) -> None:
        name = str(raw_name or "").strip()
        if not name:
            return
        clean = name.rsplit("/", 1)[-1].strip()
        if name not in seen_hn_layers:
            seen_hn_layers.add(name)
            hn_layer_names.append(name)
        ltype = str(raw_type or "").strip().lower()
        if ltype and clean not in layer_types:
            layer_types[clean] = ltype
        if is_output or ltype == "output_layer":
            if clean not in seen_outputs:
                seen_outputs.add(clean)
                output_layers.append(clean)

    def _ingest_hn_dict(hn: object) -> None:
        if not isinstance(hn, dict):
            return
        layers_map = hn.get("layers")
        if isinstance(layers_map, dict):
            for lname, linfo in layers_map.items():
                ltype = None
                is_out = False
                if isinstance(linfo, dict):
                    ltype = linfo.get("layer_type") or linfo.get("type")
                    is_out = bool(linfo.get("is_output"))
                _add_hn_layer(lname, ltype, is_output=is_out)
        out_list = hn.get("output_layers")
        if isinstance(out_list, (list, tuple)):
            for o in out_list:
                clean_o = str(o).rsplit("/", 1)[-1].strip()
                if clean_o and clean_o not in seen_outputs:
                    seen_outputs.add(clean_o)
                    output_layers.append(clean_o)

    # 1. Inspect runner.get_hn_model() and runner.get_hn_dict()
    try:
        get_hn_model = getattr(runner, "get_hn_model", None)
        hn_model = get_hn_model() if callable(get_hn_model) else None
        if hn_model is not None:
            get_layers = getattr(hn_model, "get_layers", None)
            if callable(get_layers):
                layers_iter = get_layers()
                if isinstance(layers_iter, dict):
                    layers_iter = layers_iter.values()
                for layer_obj in (layers_iter or ()):
                    lname = getattr(layer_obj, "name", None)
                    ltype = getattr(layer_obj, "layer_type", None) or getattr(layer_obj, "type", None)
                    _add_hn_layer(lname, ltype)
            get_outs = getattr(hn_model, "get_output_layers", None)
            if callable(get_outs):
                for out_obj in (get_outs() or ()):
                    oname = getattr(out_obj, "name", out_obj)
                    clean_o = str(oname).rsplit("/", 1)[-1].strip()
                    if clean_o and clean_o not in seen_outputs:
                        seen_outputs.add(clean_o)
                        output_layers.append(clean_o)
    except Exception:
        pass

    try:
        get_hn_dict = getattr(runner, "get_hn_dict", None)
        _ingest_hn_dict(get_hn_dict() if callable(get_hn_dict) else None)
    except Exception:
        pass

    # 2. Primary source: runner.get_params_statistics()
    try:
        get_stats = getattr(runner, "get_params_statistics", None)
        params_stats = get_stats() if callable(get_stats) else None
        _scan_stats_container(params_stats, hn_layer_names, output_layers, per_layer_outputs)
    except Exception:
        pass

    # 3. Fallback source: tar.gz HAR archive via tarfile
    if har_path is not None and not per_layer_outputs:
        try:
            hp = Path(har_path)
            if hp.is_file() and tarfile.is_tarfile(str(hp)):
                with tarfile.open(str(hp), "r:*") as tf:
                    stats_payloads: list[dict] = []
                    for member in tf.getmembers():
                        if not member.isfile():
                            continue
                        lower_m = member.name.lower()
                        if lower_m.endswith(".hn") or lower_m.endswith(".json"):
                            fh = tf.extractfile(member)
                            if fh is None:
                                continue
                            try:
                                payload = json.loads(fh.read().decode("utf-8", errors="replace"))
                            except Exception:
                                continue
                            if not isinstance(payload, dict):
                                continue
                            if lower_m.endswith(".hn") or isinstance(payload.get("layers"), dict):
                                _ingest_hn_dict(payload)
                            else:
                                stats_payloads.append(payload)
                        elif lower_m.endswith(".npz"):
                            fh = tf.extractfile(member)
                            if fh is None:
                                continue
                            try:
                                import io as _io

                                with np.load(_io.BytesIO(fh.read()), allow_pickle=False) as npz:
                                    stats_payloads.append({k: npz[k] for k in npz.files})
                            except Exception:
                                continue
                    for payload in stats_payloads:
                        _scan_stats_container(payload, hn_layer_names, output_layers, per_layer_outputs)
        except Exception:
            pass

    # Record any output layers discovered directly from stats keys
    for out_map in per_layer_outputs.values():
        for out_name in out_map:
            if out_name not in seen_outputs:
                seen_outputs.add(out_name)
                output_layers.append(out_name)

    clean_hn_names = {n.rsplit("/", 1)[-1].strip() for n in hn_layer_names}
    total_layers = max(len(clean_hn_names), len(per_layer_outputs))
    expected_analyzable = {
        cname
        for cname in clean_hn_names
        if layer_types.get(cname, "") not in _NON_ANALYZABLE_LAYER_TYPES
    }
    expected_count = len(expected_analyzable) if expected_analyzable else total_layers
    analyzed_layers = len(per_layer_outputs)

    if analyzed_layers == 0:
        return {
            "low_snr_layers": [],
            "analyzed_layers": 0,
            "total_layers": total_layers,
            "output_layers": output_layers,
            "coverage_status": "unavailable",
            "note": (
                "Per-layer SNR values were not exposed in documented statistics format "
                "(<layer>/layer_noise_analysis/noise_results/<output_layer>); "
                "open analytics_report.html for interactive layer SNR charts."
            ),
        }

    coverage_status = "complete" if analyzed_layers >= expected_count else "partial"
    low_snr_layers: list[dict[str, object]] = []
    for lname, out_map in per_layer_outputs.items():
        if not out_map:
            continue
        worst_output, min_snr = min(out_map.items(), key=lambda kv: (kv[1], kv[0]))
        if min_snr < threshold_db:
            low_snr_layers.append(
                {
                    "name": lname,
                    "snr_db": round(float(min_snr), 2),
                    "worst_output": worst_output,
                    "per_output_snr": {k: round(float(v), 2) for k, v in sorted(out_map.items())},
                    "layer_type": layer_types.get(lname, "unknown"),
                }
            )
    low_snr_layers.sort(key=lambda item: (float(item["snr_db"]), str(item["name"])))

    note: str | None = None
    if coverage_status == "partial":
        note = (
            f"Partial SNR coverage: {analyzed_layers} of {expected_count} analyzable layers "
            "contained noise results."
        )

    return {
        "low_snr_layers": low_snr_layers,
        "analyzed_layers": analyzed_layers,
        "total_layers": total_layers,
        "output_layers": output_layers,
        "coverage_status": coverage_status,
        "note": note,
    }


def extract_hailo_layer_snr(
    runner: object,
    har_path: str | Path | None = None,
    *,
    threshold_db: float = LOW_SNR_THRESHOLD_DB,
) -> tuple[list[dict[str, object]], int, str | None]:
    """Backwards-compatible wrapper returning `(low_snr_layers, total_layers, note)`."""
    details = extract_hailo_layer_snr_details(runner, har_path=har_path, threshold_db=threshold_db)
    return (
        details["low_snr_layers"],  # type: ignore[return-value]
        int(details["total_layers"]),  # type: ignore[arg-type]
        details["note"],  # type: ignore[return-value]
    )


def _sha256_file_if_exists(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class Converter:
    def __init__(self, config: str | Path | dict):
        self._configure_sdk_path()
        if isinstance(config, dict):
            self.cfg = config
        else:
            self.cfg = self._load_yaml(config)

        self.io = None
        self._last_parsed_runner = None

    @staticmethod
    def _load_yaml(config: str | Path) -> dict:
        with open(config, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    @staticmethod
    def _configure_sdk_path() -> None:
        try:
            from hailo_sdk_common.paths_manager.paths import SDKPaths as _SDKPaths
        except ImportError:
            return

        _SDKPaths.is_release = property(lambda self: True)
        _SDKPaths.is_internal = property(lambda self: False)

    @staticmethod
    def debug_sdk_paths() -> None:
        from hailo_sdk_common.paths_manager.paths import SDKPaths

        p = SDKPaths()
        print("is_release:", p.is_release)
        print("is_internal:", p.is_internal)
        print("compiler:", p.join_hailo_tools_path("build/compiler"))

    @property
    def workdir(self) -> Path:
        raw = self.cfg.get("project", {}).get("workdir", ".")
        if raw in (".", "", "/cmon", "/workspace/cmon"):
            return ROOT
        p = Path(raw)
        return p if p.is_absolute() else ROOT / p

    def _resolve(self, path: str | Path | None) -> Path | None:
        if path is None:
            return None
        p = Path(path).expanduser()
        if p.is_absolute():
            for prefix in (Path("/workspace/cmon"), Path("/cmon")):
                try:
                    return ROOT / p.relative_to(prefix)
                except ValueError:
                    pass
            return p
        return self.workdir / p

    def _onnx_path(self) -> Path | None:
        raw = (
            self.cfg.get("model", {}).get("path")
            or self.cfg.get("inputs", {}).get("onnx")
        )
        return self._resolve(raw)

    def _output_paths(self) -> tuple[Path, Path, Path, Path]:
        """Return (output_dir, parsed_har_path, optimized_har_path, hef_path) in one directory."""
        out_cfg = self.cfg.get("output", {}) or {}
        outputs_cfg = self.cfg.get("outputs", {}) or {}

        out_dir_raw = out_cfg.get("directory")
        out_name = (out_cfg.get("name") or "").strip()

        if out_dir_raw:
            out_dir = self._resolve(out_dir_raw) or (ROOT / "output")
        elif outputs_cfg.get("hef"):
            out_dir = (self._resolve(outputs_cfg["hef"]) or (ROOT / "output" / "model.hef")).parent
        else:
            out_dir = ROOT / "output"

        if not out_name:
            if outputs_cfg.get("hef"):
                out_name = Path(outputs_cfg["hef"]).stem
            elif self.cfg.get("parser", {}).get("net_name"):
                out_name = self.cfg["parser"]["net_name"]
            else:
                out_name = "model"

        parsed_har = out_dir / f"{out_name}.parsed.har"
        optimized_har = out_dir / f"{out_name}.optimized.har"
        hef_path = out_dir / f"{out_name}.hef"
        return out_dir, parsed_har, optimized_har, hef_path

    @staticmethod
    def _read_script(path: str | Path) -> str:
        return Path(path).read_text(encoding="utf-8")

    def _extract_onnx_io(self) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
        onnx_path = self._onnx_path()
        model = onnx.load(str(onnx_path))

        def tensor_shape(value_info) -> list[int]:
            dims = []
            for dim in value_info.type.tensor_type.shape.dim:
                if dim.dim_value > 0:
                    dims.append(dim.dim_value)
                else:
                    dims.append(1)
            return dims

        inputs = {
            node.name: tensor_shape(node)
            for node in model.graph.input
        }

        outputs = {
            node.name: tensor_shape(node)
            for node in model.graph.output
        }

        return inputs, outputs

    def _make_random_calib_dataset(self, io: tuple) -> np.ndarray:
        for _, val in io[0].items():
            h, w, c = val[-3:]
        return np.random.randint(
            0,
            256,
            size=(1024, h, w, c),
            dtype=np.uint8,
        )

    def _load_calib_dataset_with_path(
        self,
        io: tuple,
        fallback_dir: Path | None = None,
    ) -> tuple[np.ndarray, Path]:
        calib_cfg = self.cfg.get("inputs", {}).get("calibration", {}) or {}
        mode = calib_cfg.get("mode", "npy")

        if mode == "npy":
            cal_dir_raw = self.cfg.get("calibration", {}).get("directory")
            candidates: list[Path] = []
            if cal_dir_raw:
                cal_dir = self._resolve(cal_dir_raw)
                if cal_dir is not None:
                    candidates.append(cal_dir / "data.npy")
                    candidates.append(cal_dir)
            if calib_cfg.get("path"):
                resolved_cfg_path = self._resolve(calib_cfg["path"])
                if resolved_cfg_path is not None:
                    candidates.append(resolved_cfg_path)
            candidates.append(ROOT / "calibration" / "data.npy")
            candidates.append(ROOT / "calibration")

            resolved = next((c for c in candidates if c.exists()), None)
            if resolved is None:
                raise FileNotFoundError(
                    "Calibration data.npy not found in calibration/. Upload calibration images first."
                )
            if resolved.is_dir():
                data_npy = resolved / "data.npy"
                if data_npy.is_file():
                    return np.load(data_npy), data_npy
                files = sorted(resolved.glob("*.npy"))
                if not files:
                    raise FileNotFoundError(f"No .npy calibration files found in {resolved}")
                arrays = [np.load(f) for f in files]
                dataset = np.concatenate(
                    [a if a.ndim == 4 else a[None] for a in arrays],
                    axis=0,
                )
                target_dir = fallback_dir or resolved
                target_dir.mkdir(parents=True, exist_ok=True)
                stacked_path = target_dir / "data.npy"
                if not stacked_path.is_file():
                    np.save(stacked_path, dataset)
                return dataset, stacked_path
            return np.load(resolved), resolved

        if mode == "random":
            dataset = self._make_random_calib_dataset(io)
            target_dir = fallback_dir or (ROOT / "output")
            target_dir.mkdir(parents=True, exist_ok=True)
            rand_path = target_dir / ".random_calib_data.npy"
            np.save(rand_path, dataset)
            return dataset, rand_path

        raise ValueError(f"Unsupported calibration mode: {mode}")

    def _load_calib_dataset(self, io: tuple) -> np.ndarray:
        dataset, _ = self._load_calib_dataset_with_path(io)
        return dataset

    @staticmethod
    def _resolve_nhwc_net_input_format(
        net_input_shapes: dict | None,
        model_inputs: list[dict] | None,
        onnx_input_shapes: dict | None = None,
        parser_cfg: dict | None = None,
        calibration_cfg: dict | None = None,
    ) -> dict[str, list] | None:
        """
        Build `net_input_format` for NHWC rank-4 inputs when `Dims` is available.

        Checks explicit layout metadata (`model.inputs[*].layout`, `parser.net_input_layout`,
        and single-input `calibration.layout`) first—which also enables non-3-channel NHWC
        (e.g., grayscale/RGBA) and square `[N, 3, 3, 3]` NHWC—then falls back to the rank-4
        heuristic (`shape[3] == 3 and shape[1] != 3`). Explicit `"NHWC"` requires rank 4.
        """
        shapes_source = (
            net_input_shapes
            if isinstance(net_input_shapes, dict) and net_input_shapes
            else onnx_input_shapes
        )
        if not isinstance(shapes_source, dict) or not shapes_source:
            return None

        explicit_layouts: dict[str, str] = {}
        cal_layout = (
            str(calibration_cfg.get("layout")).strip().upper()
            if isinstance(calibration_cfg, dict) and calibration_cfg.get("layout")
            else ""
        )
        if cal_layout in ("NHWC", "NCHW") and len(shapes_source) == 1:
            only_name = str(next(iter(shapes_source)))
            explicit_layouts[only_name] = cal_layout

        raw_parser_layout = parser_cfg.get("net_input_layout") if isinstance(parser_cfg, dict) else None
        if isinstance(raw_parser_layout, str) and raw_parser_layout.strip():
            norm_pl = raw_parser_layout.strip().upper()
            for node_name in shapes_source:
                explicit_layouts[str(node_name)] = norm_pl
        elif isinstance(raw_parser_layout, dict):
            for k, v in raw_parser_layout.items():
                if v:
                    explicit_layouts[str(k)] = str(v).strip().upper()

        for inp in model_inputs or []:
            if isinstance(inp, dict) and inp.get("name") and inp.get("layout"):
                explicit_layouts[str(inp["name"])] = str(inp["layout"]).strip().upper()

        nhwc_nodes: list[str] = []
        for node_name, shape in shapes_source.items():
            node_key = str(node_name)
            layout = explicit_layouts.get(node_key)
            if layout == "NHWC":
                if not isinstance(shape, (list, tuple)) or len(shape) != 4:
                    print(
                        f"Warning: Explicit layout 'NHWC' on input '{node_key}' ignored because "
                        f"shape {shape!r} is not rank-4.",
                        flush=True,
                    )
                    continue
                nhwc_nodes.append(node_key)
            elif layout == "NCHW":
                continue
            elif (
                isinstance(shape, (list, tuple))
                and len(shape) == 4
                and shape[3] == 3
                and shape[1] != 3
            ):
                nhwc_nodes.append(node_key)

        if not nhwc_nodes:
            return None

        if Dims is None:
            print(
                f"Warning: NHWC input(s) {nhwc_nodes} detected, but "
                "hailo_sdk_client.exposed_definitions.Dims is unavailable; omitting "
                "net_input_format (DFC may assume NCHW).",
                flush=True,
            )
            return None

        nhwc_dims = [Dims.BATCH, Dims.HEIGHT, Dims.WIDTH, Dims.CHANNELS]
        return {node_key: list(nhwc_dims) for node_key in nhwc_nodes}

    @staticmethod
    def _normalize_node_list(raw_nodes: object) -> list[str] | None:
        if isinstance(raw_nodes, str):
            return [n.strip() for n in raw_nodes.split(",") if n.strip()] or None
        if isinstance(raw_nodes, (list, tuple)):
            items = [str(n).strip() for n in raw_nodes if str(n).strip()]
            return items or None
        return None

    @staticmethod
    def _resolve_dynamic_batch_shapes(
        shapes: dict[str, list],
    ) -> tuple[dict[str, list[int]] | None, dict[str, list]]:
        """
        Resolve dynamic batch dims (axis 0 `None` or `str`) -> `1` for single- and
        multi-input graphs without invoking `int()` on dynamic spatial/channel dims.

        Non-batch dynamic dims (e.g., dynamic H/W) have no universal safe default and are
        returned in `inputs_with_dynamic_non_batch_dims` so the caller can warn and require
        explicit `parser.net_input_shapes` rather than crashing or silently guessing sizes.
        """
        dyn_non_batch = {
            name: list(dims)
            for name, dims in shapes.items()
            if not dims or any(type(d) is not int or d <= 0 for d in dims[1:])
        }
        if dyn_non_batch:
            return None, dyn_non_batch

        has_any_dyn_batch = any(
            dims[0] is None or isinstance(dims[0], str) or (type(dims[0]) is int and dims[0] <= 0)
            for dims in shapes.values()
        )
        if not has_any_dyn_batch:
            return None, {}

        resolved = {
            name: [
                1
                if (dims[0] is None or isinstance(dims[0], str) or (type(dims[0]) is int and dims[0] <= 0))
                else int(dims[0]),
                *[int(d) for d in dims[1:]],
            ]
            for name, dims in shapes.items()
        }
        return resolved, {}

    def onnx2har(
        self,
        onnx_path: str | Path | None = None,
        output_har_path: str | Path | None = None,
    ) -> Path:
        _, default_parsed_har, _, _ = self._output_paths()
        onnx_path = self._resolve(onnx_path) if onnx_path else self._onnx_path()
        output_har_path = self._resolve(output_har_path) if output_har_path else default_parsed_har

        if onnx_path is None or not onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
        if output_har_path is None:
            raise ValueError("Parsed HAR output path is not configured")

        output_har_path.parent.mkdir(parents=True, exist_ok=True)

        runner = ClientRunner(hw_arch=self.cfg.get("hardware", {}).get("hw_arch", "hailo10h"))

        parser_cfg = dict(self.cfg.get("parser", {}) or {})
        model_inputs = self.cfg.get("model", {}).get("inputs") or []
        start_nodes = self._normalize_node_list(parser_cfg.get("start_node_names"))
        net_input_shapes = parser_cfg.get("net_input_shapes") or None
        end_nodes = self._normalize_node_list(parser_cfg.get("end_node_names"))

        onnx_input_shapes: dict[str, list] = {}
        for inp in model_inputs:
            if isinstance(inp, dict) and inp.get("name") and inp.get("shape"):
                onnx_input_shapes[str(inp["name"])] = list(inp["shape"])
        if not onnx_input_shapes and isinstance(net_input_shapes, dict):
            onnx_input_shapes = {
                str(k): list(v)
                for k, v in net_input_shapes.items()
                if isinstance(v, (list, tuple))
            }

        unresolved_dyn_non_batch: dict[str, list] = {}
        if len(model_inputs) == 1:
            inp = model_inputs[0]
            if isinstance(inp, dict) and inp.get("name") and inp.get("shape"):
                raw_shape = list(inp["shape"])
                if start_nodes is None:
                    start_nodes = [inp["name"]]
                if net_input_shapes is None:
                    if raw_shape and all(type(d) is int and d > 0 for d in raw_shape):
                        net_input_shapes = {inp["name"]: raw_shape}
                    else:
                        resolved, dyn_other = self._resolve_dynamic_batch_shapes(
                            {inp["name"]: raw_shape}
                        )
                        if resolved is not None:
                            net_input_shapes = resolved
                        elif dyn_other:
                            unresolved_dyn_non_batch = dyn_other
                            print(
                                f"Warning: ONNX input '{inp['name']}' has unresolved dynamic "
                                f"non-batch dimensions {raw_shape}; leaving net_input_shapes=None. "
                                "Set parser.net_input_shapes to concrete static dimensions if parsing fails.",
                                flush=True,
                            )
        elif not net_input_shapes and len(onnx_input_shapes) > 1:
            resolved, dyn_other = self._resolve_dynamic_batch_shapes(onnx_input_shapes)
            if dyn_other:
                unresolved_dyn_non_batch = dyn_other
                print(
                    "Warning: Multi-input ONNX model has unresolved dynamic non-batch "
                    f"dimensions {dyn_other}; leaving net_input_shapes=None. Set "
                    "parser.net_input_shapes to concrete static dimensions if parsing fails.",
                    flush=True,
                )
            elif resolved is not None:
                net_input_shapes = resolved

        if not net_input_shapes or not onnx_input_shapes:
            onnx_model = onnx.load(str(onnx_path), load_external_data=False)
            initializers = {t.name for t in onnx_model.graph.initializer}
            runtime_inputs = [
                v
                for v in onnx_model.graph.input
                if v.name not in initializers and v.type.HasField("tensor_type")
            ]
            extracted_shapes: dict[str, list] = {}
            for v in runtime_inputs:
                if not v.type.tensor_type.HasField("shape"):
                    continue
                dims = [
                    d.dim_value
                    if d.WhichOneof("value") == "dim_value" and d.dim_value > 0
                    else (d.dim_param or None)
                    for d in v.type.tensor_type.shape.dim
                ]
                if dims:
                    extracted_shapes[v.name] = dims
            if not onnx_input_shapes and extracted_shapes:
                onnx_input_shapes = extracted_shapes
            if not net_input_shapes and extracted_shapes:
                resolved, dyn_other = self._resolve_dynamic_batch_shapes(extracted_shapes)
                if dyn_other:
                    unresolved_dyn_non_batch = dyn_other
                    print(
                        "Warning: ONNX input(s) have unresolved dynamic non-batch dimensions "
                        f"{dyn_other}; leaving net_input_shapes=None. Set "
                        "parser.net_input_shapes to concrete static dimensions if parsing fails.",
                        flush=True,
                    )
                elif resolved is not None:
                    net_input_shapes = resolved
                    if start_nodes is None and len(extracted_shapes) == 1:
                        start_nodes = [next(iter(extracted_shapes))]

        net_name = (
            self.cfg.get("output", {}).get("name")
            or parser_cfg.get("net_name")
            or "model"
        )
        disable_onnx_simplifier = bool(parser_cfg.get("disable_onnx_simplifier", True))
        net_input_format = self._resolve_nhwc_net_input_format(
            net_input_shapes=net_input_shapes,
            model_inputs=model_inputs,
            onnx_input_shapes=onnx_input_shapes,
            parser_cfg=parser_cfg,
            calibration_cfg=self.cfg.get("calibration") if isinstance(self.cfg, dict) else None,
        )
        translate_kwargs: dict[str, object] = {
            "start_node_names": start_nodes,
            "end_node_names": end_nodes,
            "net_input_shapes": net_input_shapes,
        }
        try:
            params = inspect.signature(runner.translate_onnx_model).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            supports_disable_simplifier = "disable_onnx_simplifier" in params or has_var_kw
            supports_net_input_format = "net_input_format" in params or has_var_kw
        except (TypeError, ValueError):
            supports_disable_simplifier = True
            supports_net_input_format = True

        optional_kwargs: dict[str, object] = {}
        if supports_disable_simplifier:
            optional_kwargs["disable_onnx_simplifier"] = disable_onnx_simplifier
        if net_input_format is not None:
            if supports_net_input_format:
                optional_kwargs["net_input_format"] = net_input_format
            else:
                print(
                    "Warning: ClientRunner.translate_onnx_model does not support "
                    f"net_input_format; omitting NHWC layout hint for {list(net_input_format.keys())} "
                    "(SDK may assume NCHW).",
                    flush=True,
                )

        while True:
            try:
                runner.translate_onnx_model(
                    str(onnx_path),
                    net_name,
                    **translate_kwargs,
                    **optional_kwargs,
                )
                break
            except TypeError as exc:
                err_msg = str(exc)
                removed = False
                for opt_key in ("net_input_format", "disable_onnx_simplifier"):
                    if opt_key in optional_kwargs and opt_key in err_msg:
                        popped_val = optional_kwargs.pop(opt_key)
                        if opt_key == "net_input_format":
                            print(
                                "Warning: ClientRunner.translate_onnx_model rejected "
                                f"net_input_format ({exc}); retrying without layout hint for "
                                f"{list(popped_val.keys()) if isinstance(popped_val, dict) else popped_val} "
                                "(SDK may assume NCHW).",
                                flush=True,
                            )
                        removed = True
                if not removed:
                    if unresolved_dyn_non_batch:
                        raise ValueError(
                            "ONNX model has unresolved dynamic non-batch dimensions "
                            f"{unresolved_dyn_non_batch}; set explicit static "
                            f"'parser.net_input_shapes'. Original parser error: {exc}"
                        ) from exc
                    raise
            except Exception as exc:
                if unresolved_dyn_non_batch:
                    raise ValueError(
                        "ONNX model has unresolved dynamic non-batch dimensions "
                        f"{unresolved_dyn_non_batch}; set explicit static "
                        f"'parser.net_input_shapes'. Original parser error: {exc}"
                    ) from exc
                raise

        runner.save_har(str(output_har_path))
        self._last_parsed_runner = runner
        return output_har_path

    def _extract_har_io(self, runner: ClientRunner):
        hn = runner.get_hn_dict()
        if not isinstance(hn, dict) or not isinstance(hn.get("layers"), dict):
            return {}, {}

        inputs = {}
        outputs = {}

        for name, layer in hn["layers"].items():
            if not isinstance(layer, dict):
                continue
            shape = layer.get("output_shapes") or layer.get("output_shape")
            if shape is None:
                continue

            if isinstance(shape[0], list):
                shape = shape[0]

            if layer.get("type") == "input_layer":
                inputs[name] = shape

            if layer.get("is_output", False):
                outputs[name] = shape

        return inputs, outputs

    def _run_optimize_stage(
        self,
        input_har_path: str | Path | None = None,
        output_har_path: str | Path | None = None,
        *,
        allow_in_memory_runner: bool = False,
    ) -> tuple[ClientRunner, Path, np.ndarray, Path]:
        output_dir, default_parsed_har, default_optimized_har, _ = self._output_paths()
        resolved_in = self._resolve(input_har_path) if input_har_path else default_parsed_har
        resolved_out = self._resolve(output_har_path) if output_har_path else default_optimized_har

        if resolved_out is None:
            raise ValueError("Output HAR path is not configured")

        if resolved_in is not None and resolved_in.is_file():
            runner = ClientRunner(har=str(resolved_in))
        elif allow_in_memory_runner and self._last_parsed_runner is not None:
            runner = self._last_parsed_runner
        else:
            raise FileNotFoundError(f"Input HAR not found: {resolved_in}")

        resolved_out.parent.mkdir(parents=True, exist_ok=True)
        io = self._extract_har_io(runner)

        opt_cfg = self.cfg.get("optimize", {}) or {}
        script_parts: list[str] = []

        base_script = ""
        model_script_path = opt_cfg.get("model_script")
        if model_script_path:
            resolved_script_path = self._resolve(model_script_path)
            if resolved_script_path is None or not resolved_script_path.is_file():
                raise FileNotFoundError(
                    f"Model script not found: {resolved_script_path}"
                )
            base_script = self._read_script(resolved_script_path).strip()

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
                    resolved_json = self._resolve(raw_json)
                    if resolved_json is None or not resolved_json.is_file():
                        raise FileNotFoundError(f"NMS config JSON not found: {resolved_json}")
                    try:
                        rel_json = resolved_json.resolve().relative_to(ROOT.resolve()).as_posix()
                        cfg_json_path = f"/workspace/cmon/{rel_json}"
                    except ValueError:
                        cfg_json_path = str(resolved_json)
            base_script = patch_alls_nms_postprocess(base_script, nms_cfg, config_json_path=cfg_json_path)

        flavor = opt_cfg.get("flavor", {})
        if flavor:
            base_script = patch_alls_flavor(base_script, flavor)

        if base_script:
            effective_script = base_script + "\n"
            hw_arch = str((self.cfg.get("hardware") or {}).get("hw_arch") or "").strip().lower()
            raw_hn = runner.get_hn_dict() if hasattr(runner, "get_hn_dict") else None
            hn_layers = raw_hn.get("layers") if isinstance(raw_hn, dict) else None
            h15l_err = validate_hailo15l_script(effective_script, hw_arch=hw_arch, hn_layers=hn_layers)
            if h15l_err:
                raise ValueError(h15l_err)
            effective_script_path = output_dir / "effective_model_script.alls"
            effective_script_path.parent.mkdir(parents=True, exist_ok=True)
            effective_script_path.write_text(effective_script, encoding="utf-8")
            runner.load_model_script(effective_script)

        calibration_dataset, calib_path = self._load_calib_dataset_with_path(io, output_dir)

        preflight = collect_hailo_preflight()
        self._last_preflight = preflight
        flavor = opt_cfg.get("flavor", {}) or {}
        req_opt_level = int(flavor.get("optimization_level", 2))
        opt_eval = resolve_effective_hailo_optimization(
            requested_level=req_opt_level,
            dataset_size=int(calibration_dataset.shape[0]),
            gpu_available=bool(preflight.get("gpu_available")),
        )
        self._last_opt_eval = opt_eval
        print(
            f"Hailo preflight: mode={preflight['execution_mode']}, "
            f"sdk={preflight['hailo_sdk_version']}, tf={preflight['tensorflow_version']}, "
            f"arch={preflight['arch']}, ram={preflight['ram_total_gb']}GB",
            flush=True,
        )
        print(
            f"Hailo optimization: requested={opt_eval['requested_optimization_level']}, "
            f"effective={opt_eval['effective_optimization_level']}, "
            f"dataset_size={opt_eval['dataset_size']}",
            flush=True,
        )
        for reason in opt_eval["reasons"]:  # type: ignore[union-attr]
            print(f"Warning: {reason}", flush=True)

        print(
            "Calibration dataset:",
            f"shape={calibration_dataset.shape},",
            f"dtype={calibration_dataset.dtype},",
            f"min={calibration_dataset.min()},",
            f"max={calibration_dataset.max()}",
        )

        runner.optimize(calibration_dataset)
        runner.save_har(str(resolved_out))
        return runner, resolved_out, calibration_dataset, calib_path

    def optimize_har(
        self,
        input_har_path: str | Path | None = None,
        output_har_path: str | Path | None = None,
    ) -> Path:
        _, resolved_out, _, _ = self._run_optimize_stage(
            input_har_path=input_har_path,
            output_har_path=output_har_path,
            allow_in_memory_runner=False,
        )
        return resolved_out

    def compile_har(
        self,
        input_har_path: str | Path | None = None,
        output_hef_path: str | Path | None = None,
    ) -> Path:
        _, _, default_optimized_har, default_hef = self._output_paths()
        input_har_path = self._resolve(input_har_path) if input_har_path else default_optimized_har
        output_hef_path = self._resolve(output_hef_path) if output_hef_path else default_hef

        if input_har_path is None or not input_har_path.is_file():
            raise FileNotFoundError(f"Optimized HAR not found: {input_har_path}")
        if output_hef_path is None:
            raise ValueError("Output HEF path is not configured")

        output_hef_path.parent.mkdir(parents=True, exist_ok=True)

        runner = ClientRunner(har=str(input_har_path))

        compile_cfg = self.cfg.get("compile", {}) or {}
        opt_cfg = self.cfg.get("optimize", {}) or {}

        base_compile_script = ""
        if compile_cfg.get("model_script"):
            resolved_compile_script = self._resolve(compile_cfg["model_script"])
            if resolved_compile_script is None or not resolved_compile_script.is_file():
                raise FileNotFoundError(f"Compile model script not found: {resolved_compile_script}")
            base_compile_script = self._read_script(resolved_compile_script)
        elif opt_cfg.get("model_script"):
            resolved_opt_script = self._resolve(opt_cfg["model_script"])
            if resolved_opt_script is not None and resolved_opt_script.is_file():
                base_compile_script = self._read_script(resolved_opt_script)

        reconciled = reconcile_hailo_compile_script(base_compile_script, compile_cfg)
        compile_script = str(reconciled["compile_script"])
        if compile_script:
            hw_arch = str((self.cfg.get("hardware") or {}).get("hw_arch") or "").strip().lower()
            h15l_err = validate_hailo15l_script(compile_script, hw_arch=hw_arch)
            if h15l_err:
                raise ValueError(h15l_err)
            compile_script_path = output_hef_path.parent / "effective_compile_script.alls"
            compile_script_path.write_text(compile_script, encoding="utf-8")
            print(
                f"Hailo compile script (performance_source={reconciled['performance_source']}):\n"
                f"{compile_script.rstrip()}",
                flush=True,
            )
            runner.load_model_script(compile_script)

        hef = runner.compile()
        output_hef_path.write_bytes(hef)
        compiled_har_path = output_hef_path.with_name(f"{output_hef_path.stem}.compiled.har")
        if hasattr(runner, "save_har"):
            try:
                runner.save_har(str(compiled_har_path))
            except Exception as exc:
                print(
                    f"Warning: Failed to save compiled HAR '{compiled_har_path}' "
                    f"({type(exc).__name__}: {exc}); keeping HEF output intact at '{output_hef_path}'.",
                    flush=True,
                )
        else:
            print(
                f"Warning: runner.save_har() is unavailable in this Hailo SDK; skipping "
                f"'{compiled_har_path.name}' while keeping HEF output intact at '{output_hef_path}'.",
                flush=True,
            )
        self.profile_har(
            har_path=input_har_path,
            hef_path=output_hef_path,
            runner=runner,
        )
        return output_hef_path

    def profile_har(
        self,
        har_path: str | Path | None = None,
        hef_path: str | Path | None = None,
        runner: ClientRunner | None = None,
    ) -> tuple[float | None, float | None]:
        """Run Hailo DFC profiler on the produced HAR/HEF and emit accurate provenance metadata."""
        scope = "model_device_only"
        scope_note = (
            "Model/device inference only — excludes camera capture, host preprocessing, "
            "host-device transfer, and post-processing."
        )
        hw_arch = str((self.cfg.get("hardware") or {}).get("hw_arch") or "hailo").strip()
        runtime_data_attempted = False
        runtime_data_used = False
        fallback_reason: str | None = None
        unavailable_reason: str | None = None
        latency_ms: float | None = None
        fps: float | None = None
        metric_source = "unavailable"

        def _clean_reason(exc_or_msg: object) -> str:
            txt = str(exc_or_msg or "").replace("\n", " ").strip()
            return txt[:240] if txt else "unknown error"

        def _emit_metrics() -> None:
            payload = {
                "latency_ms": latency_ms,
                "fps": fps,
                "source": metric_source,
                "device": hw_arch,
                "runtime": "hailo_dfc",
                "runtime_data_attempted": runtime_data_attempted,
                "runtime_data_used": runtime_data_used,
                "fallback_reason": fallback_reason,
                "unavailable_reason": unavailable_reason,
                "measurement_scope": scope,
                "measurement_scope_note": scope_note,
            }
            self._last_profile_meta = payload
            lat_token = f"{latency_ms:.4f}" if latency_ms is not None else "na"
            fps_token = f"{fps:.4f}" if fps is not None else "na"
            print(
                f"HAILO_METRICS: latency_ms={lat_token} fps={fps_token} "
                f"source={metric_source} device={hw_arch} runtime=hailo_dfc "
                f"runtime_data_attempted={str(runtime_data_attempted).lower()} "
                f"runtime_data_used={str(runtime_data_used).lower()} "
                f"measurement_scope={scope}",
                flush=True,
            )
            print(f"HAILO_METRICS_JSON: {json.dumps(payload)}", flush=True)

        try:
            active_runner = runner if runner is not None else ClientRunner(har=str(har_path))
            profile_cfg = self.cfg.get("profile", {}) or {}
            compile_cfg = self.cfg.get("compile", {}) or {}
            raw_runtime_data = profile_cfg.get("runtime_data") or compile_cfg.get("runtime_data")
            resolved_runtime_data = self._resolve(raw_runtime_data) if raw_runtime_data else None
            runtime_data_arg = (
                str(resolved_runtime_data)
                if resolved_runtime_data is not None and resolved_runtime_data.is_file()
                else None
            )
            hef_arg = (
                str(hef_path)
                if hef_path is not None and Path(hef_path).is_file()
                else None
            )

            if runtime_data_arg is not None:
                runtime_data_attempted = True
                try:
                    profile_export = active_runner.profile(
                        hef_filename=hef_arg,
                        runtime_data=runtime_data_arg,
                    )
                    lat_a, fps_a = extract_hailo_profile_metrics(profile_export)
                    if lat_a is not None or fps_a is not None:
                        latency_ms, fps = lat_a, fps_a
                        runtime_data_used = True
                        metric_source = "hardware_measured"
                    else:
                        fallback_reason = "runtime_data profile returned no latency or FPS metrics"
                except Exception as exc:
                    fallback_reason = _clean_reason(exc)

                if not runtime_data_used:
                    try:
                        fresh_runner = ClientRunner(har=str(har_path))
                        fb_export = fresh_runner.profile()
                        lat_b, fps_b = extract_hailo_profile_metrics(fb_export)
                        if lat_b is not None or fps_b is not None:
                            latency_ms, fps = lat_b, fps_b
                            metric_source = "compiler_estimate"
                        else:
                            unavailable_reason = (
                                "Fallback compiler estimate returned no latency or FPS metrics."
                            )
                    except Exception as fb_exc:
                        unavailable_reason = _clean_reason(fb_exc)
            else:
                try:
                    profile_export = active_runner.profile(
                        hef_filename=hef_arg,
                        runtime_data=None,
                    )
                    lat_c, fps_c = extract_hailo_profile_metrics(profile_export)
                    if lat_c is not None or fps_c is not None:
                        latency_ms, fps = lat_c, fps_c
                        metric_source = "compiler_estimate"
                except Exception as exc:
                    first_err = _clean_reason(exc)
                    try:
                        fresh_runner = ClientRunner(har=str(har_path))
                        fb_export = fresh_runner.profile()
                        lat_c2, fps_c2 = extract_hailo_profile_metrics(fb_export)
                        if lat_c2 is not None or fps_c2 is not None:
                            latency_ms, fps = lat_c2, fps_c2
                            metric_source = "compiler_estimate"
                        else:
                            unavailable_reason = first_err
                    except Exception as fb_exc:
                        unavailable_reason = _clean_reason(fb_exc)

                if metric_source == "unavailable" and unavailable_reason is None:
                    unavailable_reason = (
                        "FPS/latency not available without device runtime_data (e.g., multi-context model)."
                    )

            _emit_metrics()
            return latency_ms, fps
        except Exception as exc:
            unavailable_reason = _clean_reason(exc)
            _emit_metrics()
            print(f"Warning: Skipping Hailo HAR performance profiling: {exc}", flush=True)
            return None, None

    def run_pipeline(self) -> Path:
        output_dir, parsed_har, optimized_har, hef_path = self._output_paths()
        output_dir.mkdir(parents=True, exist_ok=True)
        prev_cwd = Path.cwd()
        try:
            # Run inside output_dir so all Hailo DFC sidecar files/logs are saved alongside the final HEF binary.
            os.chdir(output_dir)
            inputs = self.cfg.get("inputs", {}) or {}
            onnx_file = self._onnx_path()

            if onnx_file:
                parsed = self.onnx2har(onnx_path=onnx_file, output_har_path=parsed_har)
                optimized = self.optimize_har(input_har_path=parsed, output_har_path=optimized_har)
                return self.compile_har(input_har_path=optimized, output_hef_path=hef_path)

            if inputs.get("har"):
                optimized = self.optimize_har(
                    input_har_path=self._resolve(inputs["har"]),
                    output_har_path=optimized_har,
                )
                return self.compile_har(input_har_path=optimized, output_hef_path=hef_path)

            if inputs.get("optimized_har"):
                return self.compile_har(
                    input_har_path=self._resolve(inputs["optimized_har"]),
                    output_hef_path=hef_path,
                )

            raise ValueError("No valid input provided: expected model.path, inputs.onnx, har, or optimized_har")
        finally:
            os.chdir(prev_cwd)

    def run_analytics(self) -> Path:
        """
        Run Parse -> Optimize -> analyze_noise (skipping .hef compilation), invoke `hailo profiler`
        to generate `<output_dir>/analytics_report.html`, and atomically write `<output_dir>/analytics_summary.json`.
        """
        output_dir, parsed_har, optimized_har, _ = self._output_paths()
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "analytics_report.html"
        summary_path = output_dir / "analytics_summary.json"

        prev_cwd = Path.cwd()
        try:
            os.chdir(output_dir)
            inputs = self.cfg.get("inputs", {}) or {}
            onnx_file = self._onnx_path()

            if onnx_file:
                parsed = self.onnx2har(onnx_path=onnx_file, output_har_path=parsed_har)
                runner, optimized, calibration_dataset, calib_path = self._run_optimize_stage(
                    input_har_path=parsed,
                    output_har_path=optimized_har,
                    allow_in_memory_runner=True,
                )
            elif inputs.get("har"):
                runner, optimized, calibration_dataset, calib_path = self._run_optimize_stage(
                    input_har_path=self._resolve(inputs["har"]),
                    output_har_path=optimized_har,
                    allow_in_memory_runner=False,
                )
            elif inputs.get("optimized_har"):
                opt_in = self._resolve(inputs["optimized_har"])
                if opt_in is None or not opt_in.is_file():
                    raise FileNotFoundError(f"Optimized HAR not found: {opt_in}")
                runner = ClientRunner(har=str(opt_in))
                io = self._extract_har_io(runner)
                calibration_dataset, calib_path = self._load_calib_dataset_with_path(io, output_dir)
                optimized = opt_in
            else:
                raise ValueError(
                    "No valid input provided: expected model.path, inputs.onnx, har, or optimized_har"
                )

            analytics_cfg = self.cfg.get("analytics", {}) or {}
            raw_dc = analytics_cfg.get("data_count", 64)
            raw_bs = analytics_cfg.get("batch_size", 2)
            requested_dc = max(1, int(raw_dc if raw_dc is not None else 64))
            requested_bs = max(1, int(raw_bs if raw_bs is not None else 2))

            noise_calib_path = calib_path
            noise_dataset = calibration_dataset
            dataset_source = "reused_calibration"
            is_synthetic = False

            raw_sep_dir = str(analytics_cfg.get("dataset_directory") or "").strip()
            if raw_sep_dir:
                sep_dir = self._resolve(raw_sep_dir)
                sep_npy = (sep_dir / "data.npy") if sep_dir is not None else None
                if sep_npy is not None and sep_npy.is_file():
                    noise_calib_path = sep_npy
                    noise_dataset = np.load(str(sep_npy))
                    dataset_source = "separate"

            if dataset_source != "separate":
                cal_inp = inputs.get("calibration") if isinstance(inputs.get("calibration"), dict) else {}
                if str(cal_inp.get("mode") or "").strip().lower() == "random":
                    dataset_source = "synthetic_random"
                    is_synthetic = True
                else:
                    spec_file = calib_path.parent / ".calibration_spec.json"
                    if spec_file.is_file():
                        try:
                            spec_meta = json.loads(spec_file.read_text(encoding="utf-8"))
                            if isinstance(spec_meta, dict) and spec_meta.get("source") == "synthetic":
                                dataset_source = "synthetic_random"
                                is_synthetic = True
                        except Exception:
                            pass

            available_samples = (
                int(noise_dataset.shape[0])
                if noise_dataset.ndim >= 1 and noise_dataset.shape[0] > 0
                else 1
            )
            data_count = max(1, min(requested_dc, available_samples))
            batch_size = max(1, min(requested_bs, data_count))
            is_limited_diagnostic = data_count < 64
            diagnostic_warnings: list[str] = []
            if is_synthetic:
                diagnostic_warnings.append(
                    "Synthetic/random data used — smoke test only, not accuracy evidence."
                )
            elif dataset_source == "reused_calibration":
                diagnostic_warnings.append(
                    "Reusing calibration dataset (separate analysis set recommended)."
                )
            if is_limited_diagnostic:
                diagnostic_warnings.append(
                    f"Limited diagnostic: only {data_count}/64 recommended samples analyzed."
                )

            print(
                f"Running Hailo layer noise analysis (data_count={data_count}, batch_size={batch_size}, source={dataset_source})...",
                flush=True,
            )
            har_stem = (
                parsed_har.name[: -len(".parsed.har")]
                if parsed_har.name.endswith(".parsed.har")
                else parsed_har.stem
            )
            analytics_har = output_dir / f"{har_stem}.analytics.har"
            runner.analyze_noise(
                str(noise_calib_path),
                batch_size=batch_size,
                data_count=data_count,
            )
            runner.save_har(str(analytics_har))

            print(f"Generating Hailo Profiler HTML report at {report_path}...", flush=True)
            subprocess.run(
                ["hailo", "profiler", str(analytics_har), "--out-path", str(report_path)],
                check=True,
            )

            snr_details = extract_hailo_layer_snr_details(
                runner,
                har_path=analytics_har,
                threshold_db=LOW_SNR_THRESHOLD_DB,
            )
            low_snr_layers = snr_details["low_snr_layers"]
            total_layers = int(snr_details["total_layers"])  # type: ignore[arg-type]
            note = snr_details["note"]
            model_name = (
                str(
                    (self.cfg.get("output") or {}).get("name")
                    or (self.cfg.get("parser") or {}).get("net_name")
                    or (onnx_file.stem if onnx_file is not None else "model")
                ).strip()
                or "model"
            )
            effective_script_path = output_dir / "effective_model_script.alls"
            hw_arch = str((self.cfg.get("hardware") or {}).get("hw_arch") or "").strip() or None
            summary_payload: dict[str, object] = {
                "model_name": model_name,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "data_count": data_count,
                "requested_data_count": requested_dc,
                "effective_data_count": data_count,
                "available_samples": available_samples,
                "dataset_source": dataset_source,
                "is_synthetic": is_synthetic,
                "is_limited_diagnostic": is_limited_diagnostic,
                "diagnostic_warnings": diagnostic_warnings,
                "batch_size": batch_size,
                "report_file": report_path.name,
                "low_snr_threshold_db": LOW_SNR_THRESHOLD_DB,
                "low_snr_layers": low_snr_layers,
                "analyzed_layers": int(snr_details["analyzed_layers"]),  # type: ignore[arg-type]
                "total_layers": total_layers,
                "output_layers": snr_details["output_layers"],
                "coverage_status": snr_details["coverage_status"],
                "model_sha256": _sha256_file_if_exists(onnx_file),
                "calibration_sha256": _sha256_file_if_exists(calib_path),
                "effective_script_sha256": _sha256_file_if_exists(effective_script_path),
                "hw_arch": hw_arch,
                "preflight_env": getattr(self, "_last_preflight", None),
                "requested_settings": (
                    {
                        "optimization_level": getattr(self, "_last_opt_eval", {}).get(
                            "requested_optimization_level"
                        )
                    }
                    if getattr(self, "_last_opt_eval", None)
                    else None
                ),
                "effective_settings": getattr(self, "_last_opt_eval", None),
            }
            if note is not None:
                summary_payload["note"] = note

            fd, tmp_name = tempfile.mkstemp(
                dir=str(output_dir),
                prefix=".analytics_summary.",
                suffix=".tmp",
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(summary_payload, f, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, summary_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

            print(f"Hailo analytics summary written to {summary_path}", flush=True)
            return report_path
        finally:
            os.chdir(prev_cwd)
