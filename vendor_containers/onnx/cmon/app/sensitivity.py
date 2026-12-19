"""Vendor-agnostic ONNX quantization sensitivity analysis via AIMET-ONNX QuantAnalyzer."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import html
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable

import numpy as np
import onnx
from onnx import TensorProto
import yaml

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional outside onnx-local:1.0 container
    ort = None  # type: ignore[assignment]

try:
    from aimet_onnx.quant_analyzer import QuantAnalyzer
except ImportError:  # pragma: no cover - optional outside onnx-local:1.0 container
    QuantAnalyzer = None  # type: ignore[assignment,misc]

try:
    from aimet_common.utils import CallbackFunc
except ImportError:  # pragma: no cover
    try:
        from aimet_onnx.utils import CallbackFunc  # type: ignore[no-redef]
    except ImportError:
        CallbackFunc = None  # type: ignore[assignment,misc]

try:
    from aimet_common.defs import QuantScheme
except ImportError:  # pragma: no cover
    try:
        from aimet_onnx.defs import QuantScheme  # type: ignore[no-redef]
    except ImportError:
        QuantScheme = None  # type: ignore[assignment,misc]

LOW_SNR_THRESHOLD_DB = 10.0
DEFAULT_DATA_COUNT = 8
MAX_SQNR_DB = 100.0
MIN_SQNR_DB = -50.0
MAX_EMBEDDED_HISTOGRAMS = 64

_NORM_PRESETS: dict[str, tuple[list[float], list[float]] | None] = {
    "zero_one": ([0.0, 0.0, 0.0], [255.0, 255.0, 255.0]),
    "imagenet": ([123.675, 116.28, 103.53], [58.395, 57.12, 57.375]),
    "neg_one_one": ([127.5, 127.5, 127.5], [127.5, 127.5, 127.5]),
    "caffe": ([123.675, 116.28, 103.53], [1.0, 1.0, 1.0]),
    "clip": ([122.771, 116.746, 104.094], [68.501, 66.632, 70.323]),
    "none": None,
    "custom": None,
}

_ONNX_TO_NP_DTYPE: dict[int, Any] = {
    TensorProto.FLOAT: np.float32,
    TensorProto.FLOAT16: np.float16,
    TensorProto.DOUBLE: np.float64,
    TensorProto.UINT8: np.uint8,
    TensorProto.INT8: np.int8,
    TensorProto.UINT16: np.uint16,
    TensorProto.INT16: np.int16,
    TensorProto.INT32: np.int32,
    TensorProto.INT64: np.int64,
    TensorProto.BOOL: np.bool_,
}


def infer_cmon_root(config_path: Path | None = None, cfg: dict | None = None) -> Path:
    """Determine the active `/workspace/cmon` workspace root on container or host."""
    raw_workdir = str(((cfg or {}).get("project") or {}).get("workdir") or "").strip()
    if raw_workdir and raw_workdir not in (".", "/cmon", "/workspace/cmon"):
        p = Path(raw_workdir).expanduser()
        if p.is_dir():
            return p.resolve()

    env_root = (os.environ.get("CMON_ROOT") or "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()

    if config_path is not None:
        resolved_cfg = config_path.resolve()
        parts = resolved_cfg.parts
        # Detect `<cmon_root>/output/.jobs/<job_id>/config.yaml`
        if len(parts) >= 4 and parts[-3] == ".jobs" and parts[-4] == "output":
            return resolved_cfg.parents[3]
        if resolved_cfg.parent.is_dir() and not str(resolved_cfg).startswith("/workspace/cmon"):
            return resolved_cfg.parent

    if Path("/workspace/cmon").is_dir():
        return Path("/workspace/cmon").resolve()

    return Path(__file__).resolve().parent.parent


def resolve_workspace_path(cmon_root: Path, raw_path: str | Path) -> Path:
    """Resolve a relative or `/workspace/cmon`-prefixed path against `cmon_root`."""
    p = Path(str(raw_path).strip()).expanduser()
    if p.is_absolute():
        for prefix in (Path("/workspace/cmon"), Path("/cmon")):
            try:
                rel = p.relative_to(prefix)
                candidate = cmon_root / rel
                if candidate.exists() or not p.exists():
                    return candidate.resolve()
            except ValueError:
                continue
        return p.resolve()
    return (cmon_root / p).resolve()


def load_yaml_config(config_path: str | Path) -> tuple[dict, Path]:
    """Load `config_path`, translating `/workspace/cmon` prefixes if running on host."""
    raw = Path(config_path).expanduser()
    if raw.is_file():
        resolved = raw.resolve()
    else:
        base = infer_cmon_root()
        resolved = resolve_workspace_path(base, raw)
        if not resolved.is_file():
            raise FileNotFoundError(f"Config file not found: {config_path}")
    with resolved.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML configuration at {resolved} must be a mapping.")
    return data, resolved


def prepare_onnx_model_and_input_spec(
    model_path: Path,
) -> tuple[onnx.ModelProto, str, tuple[int, ...], Any]:
    """
    Load `model_path` into memory, pin a dynamic batch dimension (axis 0) to `1` on the
    in-memory copy (without mutating `model_path` on disk), and return
    `(model_proto, input_name, concrete_shape, np_dtype)`.
    """
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    model = onnx.load(str(model_path))
    initializers = {t.name for t in model.graph.initializer}
    initializers.update(t.values.name for t in model.graph.sparse_initializer)
    runtime_inputs = [
        v for v in model.graph.input if v.name not in initializers and v.type.HasField("tensor_type")
    ]
    if len(runtime_inputs) != 1:
        raise ValueError(
            f"ONNX sensitivity analysis requires a single runtime tensor input, found {len(runtime_inputs)}."
        )

    inp = runtime_inputs[0]
    tensor_type = inp.type.tensor_type
    np_dtype = _ONNX_TO_NP_DTYPE.get(tensor_type.elem_type, np.float32)

    if not tensor_type.HasField("shape") or len(tensor_type.shape.dim) == 0:
        raise ValueError(f"ONNX input '{inp.name}' does not define a static tensor shape.")

    dims: list[int] = []
    pinned_batch = False
    for idx, dim in enumerate(tensor_type.shape.dim):
        kind = dim.WhichOneof("value")
        if kind == "dim_value" and int(dim.dim_value) > 0:
            dims.append(int(dim.dim_value))
        elif idx == 0:
            dim.ClearField("dim_param")
            dim.dim_value = 1
            dims.append(1)
            pinned_batch = True
        else:
            raise ValueError(
                f"ONNX input '{inp.name}' has unsupported dynamic dimension at axis {idx}."
            )

    if pinned_batch:
        for out_vi in model.graph.output:
            if out_vi.type.HasField("tensor_type") and out_vi.type.tensor_type.HasField("shape"):
                out_dims = out_vi.type.tensor_type.shape.dim
                if len(out_dims) >= 1 and out_dims[0].WhichOneof("value") != "dim_value":
                    out_dims[0].ClearField("dim_param")
                    out_dims[0].dim_value = 1
        try:
            model = onnx.shape_inference.infer_shapes(model)
        except Exception:
            pass

    return model, str(inp.name), tuple(dims), np_dtype


def _parse_rgb_float_triplet(value: object) -> list[float] | None:
    """Parse an RGB `[v0, v1, v2]` triplet (list/tuple, JSON array string, or comma-separated string)."""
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


def _resolve_normalization_params(
    norm_cfg: dict | None,
) -> tuple[str, list[float] | None, list[float] | None]:
    """Resolve `(preset, mean, std)` on `[0, 255]` RGB scale (defaulting to `'zero_one'`)."""
    if not isinstance(norm_cfg, dict):
        vals = _NORM_PRESETS["zero_one"]
        assert vals is not None
        return "zero_one", list(vals[0]), list(vals[1])
    preset = str(norm_cfg.get("preset") or "zero_one").strip() or "zero_one"
    if preset == "none":
        return "none", None, None
    if preset == "custom":
        mean = _parse_rgb_float_triplet(norm_cfg.get("mean"))
        std = _parse_rgb_float_triplet(norm_cfg.get("std"))
        if mean is not None and std is not None and all(s > 0 for s in std):
            return "custom", mean, std
        vals = _NORM_PRESETS["zero_one"]
        assert vals is not None
        return "zero_one", list(vals[0]), list(vals[1])
    vals = _NORM_PRESETS.get(preset)
    if vals is None:
        vals = _NORM_PRESETS["zero_one"]
        assert vals is not None
        return "zero_one", list(vals[0]), list(vals[1])
    return preset, list(vals[0]), list(vals[1])


def _read_calibration_spec(cal_dir: Path) -> dict | None:
    spec_dir = cal_dir.parent if cal_dir.is_file() else cal_dir
    spec_file = spec_dir / ".calibration_spec.json"
    if not spec_file.is_file():
        return None
    try:
        data = json.loads(spec_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _adapt_sample_to_input(
    raw_sample: np.ndarray,
    target_shape: tuple[int, ...],
    target_dtype: Any,
    norm_cfg: dict | None = None,
    *,
    color_format: str = "rgb",
    spec_norm: dict | None = None,
    spec_source: str | None = None,
) -> np.ndarray:
    """Coerce a single loaded `.npy` tensor to `target_shape` and `target_dtype`."""
    arr = np.asarray(raw_sample)
    target_ndim = len(target_shape)
    if arr.ndim == target_ndim - 1:
        arr = np.expand_dims(arr, axis=0)
    if arr.ndim != target_ndim:
        raise ValueError(
            f"Calibration sample rank mismatch: expected {target_shape}, got {arr.shape}."
        )

    # Transpose 4D NHWC <-> NCHW when calibration format differs from ONNX graph layout (e.g. NXP)
    if target_ndim == 4 and arr.shape != target_shape:
        _, t1, t2, t3 = target_shape
        _, a1, a2, a3 = arr.shape
        if (t1 == 3 and a3 == 3 and (a1, a2) == (t2, t3)):
            arr = np.transpose(arr, (0, 3, 1, 2))
        elif (t3 == 3 and a1 == 3 and (a2, a3) == (t1, t2)):
            arr = np.transpose(arr, (0, 2, 3, 1))

    if arr.shape != target_shape:
        if arr.size == math.prod(target_shape):
            arr = arr.reshape(target_shape)
        else:
            raise ValueError(
                f"Calibration sample shape mismatch: expected {target_shape}, got {arr.shape}."
            )

    is_target_float = np.issubdtype(np.dtype(target_dtype), np.floating)
    was_uint8 = arr.dtype == np.uint8

    if is_target_float:
        arr_f = arr.astype(np.float32, copy=False)
        preset, mean_v, std_v = _resolve_normalization_params(norm_cfg)
        is_4d_rgb = len(target_shape) == 4 and (target_shape[1] == 3 or target_shape[3] == 3)

        def _apply_norm_to_255(t255: np.ndarray) -> np.ndarray:
            if preset == "none" or mean_v is None or std_v is None or not is_4d_rgb:
                return t255
            m = list(reversed(mean_v)) if str(color_format).strip().lower() == "bgr" else mean_v
            s = list(reversed(std_v)) if str(color_format).strip().lower() == "bgr" else std_v
            c_shape = (1, 3, 1, 1) if target_shape[1] == 3 else (1, 1, 1, 3)
            mean_arr = np.asarray(m, dtype=np.float32).reshape(c_shape)
            std_arr = np.asarray(s, dtype=np.float32).reshape(c_shape)
            return (t255 - mean_arr) / std_arr

        if was_uint8:
            arr_f = _apply_norm_to_255(arr_f)
        elif isinstance(spec_norm, dict) and spec_norm.get("preset"):
            spec_preset = str(spec_norm.get("preset")).strip()
            if spec_preset == "zero_one" and preset != "zero_one":
                arr_f = _apply_norm_to_255(arr_f * 255.0)
        elif spec_source == "synthetic":
            if preset != "zero_one":
                arr_f = _apply_norm_to_255(arr_f * 255.0)
        # Else: float .npy without spec metadata is consumed directly without assuming [0, 1].
        return np.ascontiguousarray(arr_f.astype(target_dtype, copy=False))

    return np.ascontiguousarray(arr.astype(target_dtype, copy=False))


def load_calibration_samples(
    cal_dir: Path,
    target_shape: tuple[int, ...],
    target_dtype: Any,
    data_count: int = DEFAULT_DATA_COUNT,
    norm_cfg: dict | None = None,
    color_format: str = "rgb",
) -> list[np.ndarray]:
    """
    Load up to `data_count` calibration tensors from `cal_dir`, handling both per-sample `*.npy`
    files (Qualcomm / NXP / DEEPX) and stacked `(N, ...)` `.npy` arrays.
    """
    if not cal_dir.exists():
        raise FileNotFoundError(f"Calibration directory not found: {cal_dir}")

    max_count = max(1, int(data_count))
    spec = _read_calibration_spec(cal_dir)
    spec_norm = spec.get("normalization") if isinstance(spec, dict) else None
    spec_source = str(spec.get("source") or "").strip().lower() if isinstance(spec, dict) else None
    eff_color_fmt = color_format
    if isinstance(spec, dict) and isinstance(spec.get("preprocessing"), dict):
        eff_color_fmt = str(spec["preprocessing"].get("color_format") or color_format).strip().lower()

    npy_files: list[Path]
    if cal_dir.is_file() and cal_dir.suffix.lower() == ".npy":
        npy_files = [cal_dir]
    else:
        all_npy = sorted(
            p for p in cal_dir.glob("*.npy") if p.is_file() and not p.name.startswith(".")
        )
        per_sample = [p for p in all_npy if p.name != "data.npy"]
        npy_files = per_sample if per_sample else all_npy

    if not npy_files:
        raise FileNotFoundError(f"No .npy calibration tensors found in {cal_dir}")

    batch_size_expected = target_shape[0]
    target_ndim = len(target_shape)
    samples: list[np.ndarray] = []

    for fpath in npy_files:
        if len(samples) >= max_count:
            break
        loaded = np.load(fpath)
        if loaded.ndim == target_ndim and loaded.shape[0] > batch_size_expected and batch_size_expected == 1:
            for idx in range(loaded.shape[0]):
                if len(samples) >= max_count:
                    break
                samples.append(
                    _adapt_sample_to_input(
                        loaded[idx : idx + 1],
                        target_shape,
                        target_dtype,
                        norm_cfg,
                        color_format=eff_color_fmt,
                        spec_norm=spec_norm if isinstance(spec_norm, dict) else None,
                        spec_source=spec_source,
                    )
                )
        else:
            samples.append(
                _adapt_sample_to_input(
                    loaded,
                    target_shape,
                    target_dtype,
                    norm_cfg,
                    color_format=eff_color_fmt,
                    spec_norm=spec_norm if isinstance(spec_norm, dict) else None,
                    spec_source=spec_source,
                )
            )

    if not samples:
        raise ValueError(f"Failed to load any calibration samples from {cal_dir}")
    return samples


def compute_sqnr_db(
    reference_outputs: list[list[np.ndarray]],
    candidate_outputs: list[list[np.ndarray]],
    *,
    max_db: float = MAX_SQNR_DB,
    min_db: float = MIN_SQNR_DB,
) -> float:
    """
    Compute mean Signal-to-Quantization-Noise Ratio (SQNR) in dB across all samples:
    `10 * log10(sum(y_ref^2) / sum((y_ref - y_cand)^2))`.
    Always returns a finite float in `[min_db, max_db]`.
    """
    if not reference_outputs or len(reference_outputs) != len(candidate_outputs):
        raise ValueError("Reference and candidate output lists must be non-empty and match in length.")

    sample_sqnrs: list[float] = []
    for ref_tensors, cand_tensors in zip(reference_outputs, candidate_outputs):
        sig_power = 0.0
        noise_power = 0.0
        for ref_arr, cand_arr in zip(ref_tensors, cand_tensors):
            ref64 = np.asarray(ref_arr, dtype=np.float64)
            cand64 = np.asarray(cand_arr, dtype=np.float64)
            diff64 = ref64 - cand64
            sig_power += float(np.sum(ref64 * ref64))
            noise_power += float(np.sum(diff64 * diff64))

        if noise_power <= 1e-30:
            sample_sqnrs.append(float(max_db))
        elif sig_power <= 1e-30:
            sample_sqnrs.append(0.0)
        else:
            raw_db = 10.0 * math.log10(sig_power / noise_power)
            sample_sqnrs.append(max(float(min_db), min(float(max_db), raw_db)))

    return float(sum(sample_sqnrs) / len(sample_sqnrs))


def _unwrap_ort_session(session_or_sim: Any) -> Any:
    """Return an object exposing `.run(output_names, input_feed)` from an ORT session or QuantSim."""
    if hasattr(session_or_sim, "run") and callable(session_or_sim.run):
        return session_or_sim
    inner = getattr(session_or_sim, "session", None)
    if inner is not None and hasattr(inner, "run") and callable(inner.run):
        return inner
    raise TypeError(f"Expected an ONNX Runtime InferenceSession with .run(), got {type(session_or_sim)!r}")


def _compute_fp32_baseline_outputs(
    model_proto: onnx.ModelProto,
    input_name: str,
    samples: list[np.ndarray],
) -> list[list[np.ndarray]] | None:
    """Run the unquantized FP32 ONNX model once over `samples` and cache outputs for SQNR evaluation."""
    if ort is None:
        return None
    sess_opts = ort.SessionOptions()
    sess = ort.InferenceSession(
        model_proto.SerializeToString(),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    return [[np.asarray(t) for t in sess.run(None, {input_name: sample})] for sample in samples]


def build_aimet_callbacks(
    input_name: str,
    samples: list[np.ndarray],
    fp32_outputs: list[list[np.ndarray]] | None = None,
) -> tuple[Callable[[Any, Any], None], Callable[[Any, Any], float]]:
    """
    Construct `(forward_pass_fn, eval_fn)` for `aimet_onnx.quant_analyzer.QuantAnalyzer`.

    If `fp32_outputs` was not precomputed (e.g. in unit tests without `onnxruntime`), caches
    the first evaluated session's outputs as the FP32 reference baseline.
    """
    baseline_cache: dict[str, list[list[np.ndarray]] | None] = {"outputs": fp32_outputs}

    def forward_pass_fn(session: Any, _args: Any = None) -> None:
        sess = _unwrap_ort_session(session)
        for sample in samples:
            sess.run(None, {input_name: sample})

    def eval_fn(session: Any, _args: Any = None) -> float:
        sess = _unwrap_ort_session(session)
        current_outputs = [
            [np.asarray(t) for t in sess.run(None, {input_name: sample})]
            for sample in samples
        ]
        if baseline_cache["outputs"] is None:
            baseline_cache["outputs"] = current_outputs
            return float(MAX_SQNR_DB)
        return compute_sqnr_db(baseline_cache["outputs"], current_outputs)

    return forward_pass_fn, eval_fn


def _coerce_float_dict(obj: Any) -> dict[str, float]:
    if not isinstance(obj, dict):
        return {}
    out: dict[str, float] = {}
    for k, v in obj.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            out[str(k)] = float(v)
    return out


def _read_json_float_dict(path: Path) -> dict[str, float]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return _coerce_float_dict(raw)


def _collect_exported_histograms(aimet_dir: Path) -> list[tuple[str, str, str]]:
    """
    Return `[(category, layer_title, html_content), ...]` from AIMET's exported
    `activations_pdf/*.html` and `weights_pdf/*.html` directories.
    """
    collected: list[tuple[str, str, str]] = []
    for folder_name, category in (
        ("activations_pdf", "Activation Histograms"),
        ("weights_pdf", "Weight Histograms"),
    ):
        sub = aimet_dir / folder_name
        if not sub.is_dir():
            continue
        for hfile in sorted(sub.glob("*.html")):
            if len(collected) >= MAX_EMBEDDED_HISTOGRAMS:
                break
            try:
                content = hfile.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if content.strip():
                collected.append((category, hfile.stem, content))
    return collected


def build_self_contained_html_report(
    *,
    model_name: str,
    generated_at: str,
    data_count: int,
    weights_bw: int,
    act_bw: int,
    threshold_db: float,
    enabled_sqnr: dict[str, float],
    disabled_sqnr: dict[str, float],
    mse_loss: dict[str, float],
    full_quant_sqnr_db: float | None,
    histograms: list[tuple[str, str, str]],
) -> str:
    """Render a single self-contained HTML report with per-layer SQNR chart, MSE table, and embedded AIMET histograms."""
    all_layer_names: list[str] = list(
        dict.fromkeys([*enabled_sqnr.keys(), *mse_loss.keys(), *disabled_sqnr.keys()])
    )
    sorted_by_sqnr = sorted(
        all_layer_names,
        key=lambda n: (enabled_sqnr.get(n, float("inf")), -mse_loss.get(n, 0.0), n),
    )
    low_count = sum(1 for v in enabled_sqnr.values() if v < threshold_db)
    max_bar_db = max([threshold_db * 2.0, *[min(v, MAX_SQNR_DB) for v in enabled_sqnr.values()]]) or 40.0

    chart_rows_html: list[str] = []
    for lname in sorted_by_sqnr:
        if lname not in enabled_sqnr:
            continue
        sqnr = enabled_sqnr[lname]
        is_low = sqnr < threshold_db
        pct = max(2.0, min(100.0, (max(0.0, sqnr) / max_bar_db) * 100.0))
        bar_cls = "bar-fill low" if is_low else "bar-fill ok"
        chart_rows_html.append(
            f'<div class="bar-row">'
            f'<div class="bar-label" title="{html.escape(lname)}">{html.escape(lname)}</div>'
            f'<div class="bar-track"><div class="{bar_cls}" style="width:{pct:.1f}%"></div></div>'
            f'<div class="bar-val {"low-text" if is_low else "ok-text"}">{sqnr:.2f} dB</div>'
            f"</div>"
        )

    table_rows_html: list[str] = []
    for lname in sorted_by_sqnr:
        en_val = enabled_sqnr.get(lname)
        dis_val = disabled_sqnr.get(lname)
        mse_val = mse_loss.get(lname)
        is_low = en_val is not None and en_val < threshold_db
        badge = (
            f'<span class="pill pill-warn">Low (&lt; {threshold_db:g} dB)</span>'
            if is_low
            else '<span class="pill pill-ok">OK</span>'
            if en_val is not None
            else '<span class="pill">—</span>'
        )
        en_txt = f"{en_val:.2f} dB" if en_val is not None else "—"
        dis_txt = f"{dis_val:.2f} dB" if dis_val is not None else "—"
        mse_txt = f"{mse_val:.6e}" if mse_val is not None else "—"
        table_rows_html.append(
            f"<tr>"
            f"<td><code>{html.escape(lname)}</code></td>"
            f"<td>{en_txt}</td>"
            f"<td>{dis_txt}</td>"
            f"<td>{mse_txt}</td>"
            f"<td>{badge}</td>"
            f"</tr>"
        )

    hist_sections_html: list[str] = []
    for category, title, raw_html in histograms:
        escaped_srcdoc = html.escape(raw_html, quote=True)
        hist_sections_html.append(
            f"<details class=\"hist-details\">"
            f"<summary>{html.escape(category)} — <code>{html.escape(title)}</code></summary>"
            f"<iframe class=\"hist-frame\" sandbox=\"allow-scripts\" srcdoc=\"{escaped_srcdoc}\"></iframe>"
            f"</details>"
        )

    full_sqnr_text = f"{full_quant_sqnr_db:.2f} dB" if full_quant_sqnr_db is not None else "—"
    chart_block = (
        "\n".join(chart_rows_html)
        if chart_rows_html
        else '<p class="muted">No per-layer SQNR measurements recorded.</p>'
    )
    table_block = (
        "\n".join(table_rows_html)
        if table_rows_html
        else '<tr><td colspan="5" class="muted">No layer metrics recorded.</td></tr>'
    )
    hist_block = (
        "\n".join(hist_sections_html)
        if hist_sections_html
        else '<p class="muted">No per-layer PDF histograms exported for this run.</p>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ToEdge ONNX Quantization Sensitivity Report — {html.escape(model_name)}</title>
<style>
  :root {{
    color-scheme: dark light;
    --bg: #121212;
    --card: #1a1a1a;
    --border: #2c2c2c;
    --text: #f0f2f8;
    --muted: #a6aab8;
    --accent: #6b8aff;
    --ok: #34d399;
    --warn: #fbbf24;
    --bad: #f87171;
  }}
  body {{
    margin: 0;
    padding: 28px 24px 48px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.5;
  }}
  .container {{ max-width: 1120px; margin: 0 auto; }}
  h1 {{ font-size: 1.45rem; margin: 0 0 6px; }}
  h2 {{ font-size: 1.05rem; margin: 0 0 16px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  .subtitle {{ color: var(--muted); font-size: 0.88rem; margin-bottom: 22px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 14px;
    margin-bottom: 22px;
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 20px;
  }}
  .kpi-label {{ font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }}
  .kpi-val {{ font-size: 1.3rem; font-weight: 700; margin-top: 4px; }}
  .bar-row {{
    display: grid;
    grid-template-columns: minmax(160px, 280px) 1fr 92px;
    align-items: center;
    gap: 12px;
    margin-bottom: 8px;
    font-size: 0.83rem;
  }}
  .bar-label {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-family: monospace; }}
  .bar-track {{ background: #262626; border-radius: 999px; height: 12px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 999px; }}
  .bar-fill.ok {{ background: var(--ok); }}
  .bar-fill.low {{ background: var(--bad); }}
  .bar-val {{ text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }}
  .ok-text {{ color: var(--ok); }}
  .low-text {{ color: var(--warn); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.05em; }}
  .pill {{
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
  }}
  .pill-ok {{ background: rgba(52, 211, 153, 0.14); color: var(--ok); }}
  .pill-warn {{ background: rgba(251, 191, 36, 0.16); color: var(--warn); }}
  .hist-details {{
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 10px;
    background: #151515;
  }}
  .hist-details summary {{ cursor: pointer; font-weight: 600; font-size: 0.86rem; }}
  .hist-frame {{
    width: 100%;
    height: 420px;
    border: none;
    border-radius: 8px;
    margin-top: 10px;
    background: #ffffff;
  }}
  .muted {{ color: var(--muted); font-size: 0.86rem; }}
</style>
</head>
<body>
<div class="container">
  <h1>ONNX Quantization Sensitivity Report — {html.escape(model_name)}</h1>
  <div class="subtitle">Generated {html.escape(generated_at)} · AIMET-ONNX QuantAnalyzer (W{weights_bw}/A{act_bw})</div>

  <div class="kpi-grid">
    <div class="card" style="margin-bottom:0;">
      <div class="kpi-label">Calibration Samples</div>
      <div class="kpi-val">{data_count}</div>
    </div>
    <div class="card" style="margin-bottom:0;">
      <div class="kpi-label">Analyzed Layers</div>
      <div class="kpi-val">{len(all_layer_names)}</div>
    </div>
    <div class="card" style="margin-bottom:0;">
      <div class="kpi-label">Full-Model Quant SQNR</div>
      <div class="kpi-val">{full_sqnr_text}</div>
    </div>
    <div class="card" style="margin-bottom:0;">
      <div class="kpi-label">Layers &lt; {threshold_db:g} dB</div>
      <div class="kpi-val {'low-text' if low_count else 'ok-text'}">{low_count}</div>
    </div>
  </div>

  <div class="card">
    <h2>Per-Layer Quantization Sensitivity (Single-Layer SQNR, Worst First)</h2>
    {chart_block}
  </div>

  <div class="card">
    <h2>Per-Layer SQNR &amp; MSE Loss Table</h2>
    <table>
      <thead>
        <tr>
          <th>Layer</th>
          <th>Single-Layer Quant SQNR</th>
          <th>Leave-One-Out SQNR</th>
          <th>Per-Layer MSE Loss</th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody>
        {table_block}
      </tbody>
    </table>
  </div>

  <div class="card">
    <h2>Per-Layer Weight &amp; Activation Histograms (AIMET PDF)</h2>
    {hist_block}
  </div>
</div>
</body>
</html>
"""


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def run_onnx_sensitivity(config: dict | str | Path) -> Path:
    """
    Execute AIMET-ONNX `QuantAnalyzer` sensitivity analysis for `config`, write
    `<output_dir>/analytics_report.html` and `<output_dir>/analytics_summary.json`,
    and return the generated HTML report path.
    """
    if isinstance(config, dict):
        cfg = deepcopy(config)
        cfg_path = None
    else:
        cfg, cfg_path = load_yaml_config(config)

    if QuantAnalyzer is None:
        raise RuntimeError(
            "aimet_onnx is not installed. Run sensitivity analysis inside the onnx-local:1.0 container."
        )

    cmon_root = infer_cmon_root(cfg_path, cfg)

    raw_model = str((cfg.get("model") or {}).get("path") or "").strip()
    if not raw_model:
        raise ValueError("Missing 'model.path' in configuration.")
    model_path = resolve_workspace_path(cmon_root, raw_model)

    cal_cfg = cfg.get("calibration") if isinstance(cfg.get("calibration"), dict) else {}
    raw_cal_dir = str(cal_cfg.get("directory") or "calibration/").strip() or "calibration/"
    cal_dir = resolve_workspace_path(cmon_root, raw_cal_dir)

    out_cfg = cfg.get("output") if isinstance(cfg.get("output"), dict) else {}
    raw_out_dir = str(out_cfg.get("directory") or "output/").strip() or "output/"
    output_dir = resolve_workspace_path(cmon_root, raw_out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    analytics_cfg = cfg.get("analytics") if isinstance(cfg.get("analytics"), dict) else {}
    raw_dc = analytics_cfg.get("data_count", DEFAULT_DATA_COUNT)
    requested_dc = max(1, int(raw_dc if raw_dc is not None else DEFAULT_DATA_COUNT))

    quant_cfg = cfg.get("quantization") if isinstance(cfg.get("quantization"), dict) else {}
    raw_w_bw = quant_cfg.get("weights_bitwidth", 8)
    raw_a_bw = quant_cfg.get("act_bitwidth", 8)
    weights_bw = int(raw_w_bw) if raw_w_bw in (4, 8, 16) else 8
    act_bw = int(raw_a_bw) if raw_a_bw in (8, 16) else 8

    prep_cfg = cal_cfg.get("preprocessing") if isinstance(cal_cfg.get("preprocessing"), dict) else {}
    color_format = str(prep_cfg.get("color_format") or "rgb").strip().lower()
    model_proto, input_name, input_shape, input_dtype = prepare_onnx_model_and_input_spec(model_path)
    samples = load_calibration_samples(
        cal_dir,
        target_shape=input_shape,
        target_dtype=input_dtype,
        data_count=requested_dc,
        norm_cfg=cal_cfg.get("normalization") if isinstance(cal_cfg, dict) else None,
        color_format=color_format,
    )
    actual_data_count = len(samples)

    print(
        f"Running AIMET-ONNX QuantAnalyzer on {model_path.name} "
        f"(input={input_name} {list(input_shape)}, samples={actual_data_count}, W{weights_bw}/A{act_bw})...",
        flush=True,
    )

    fp32_outputs = _compute_fp32_baseline_outputs(model_proto, input_name, samples)
    forward_pass_fn, eval_fn = build_aimet_callbacks(input_name, samples, fp32_outputs)

    fwd_cb = CallbackFunc(forward_pass_fn, None) if CallbackFunc is not None else forward_pass_fn
    ev_cb = CallbackFunc(eval_fn, None) if CallbackFunc is not None else eval_fn

    dummy_input = {input_name: samples[0]}
    analyzer = QuantAnalyzer(
        model=model_proto,
        dummy_input=dummy_input,
        forward_pass_callback=fwd_cb,
        eval_callback=ev_cb,
    )

    unlabeled_batches = [{input_name: s} for s in samples]
    analyzer.enable_per_layer_mse_loss(
        unlabeled_dataset_iterable=unlabeled_batches,
        num_batches=len(unlabeled_batches),
    )

    quant_scheme = (
        QuantScheme.post_training_tf_enhanced
        if QuantScheme is not None and hasattr(QuantScheme, "post_training_tf_enhanced")
        else "tf_enhanced"
    )

    aimet_dir = output_dir / ".aimet_quant_analyzer"
    aimet_dir.mkdir(parents=True, exist_ok=True)

    enabled_sqnr: dict[str, float] = {}
    disabled_sqnr: dict[str, float] = {}
    mse_loss: dict[str, float] = {}
    full_quant_sqnr_db: float | None = None

    create_sim_fn = getattr(analyzer, "create_quantsim_and_encodings", None)
    ran_stepwise = False
    if callable(create_sim_fn):
        try:
            sim = create_sim_fn(
                quant_scheme=quant_scheme,
                default_param_bw=weights_bw,
                default_activation_bw=act_bw,
                config_file=None,
            )
        except TypeError:
            try:
                sim = create_sim_fn(quant_scheme, weights_bw, act_bw, None)
            except Exception:
                sim = None

        if sim is not None:
            check_sens_fn = getattr(analyzer, "check_model_sensitivity_to_quantization", None)
            if callable(check_sens_fn):
                try:
                    sens_res = check_sens_fn(sim)
                    if isinstance(sens_res, (tuple, list)) and len(sens_res) >= 3:
                        # (fp32_score, weight_quant_score, act_quant_score)
                        cand_scores = [
                            float(x)
                            for x in sens_res[1:3]
                            if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
                        ]
                        if cand_scores:
                            full_quant_sqnr_db = min(cand_scores)
                except Exception:
                    pass

            en_fn = getattr(analyzer, "perform_per_layer_analysis_by_enabling_quantizers", None)
            if callable(en_fn):
                en_res = en_fn(sim, results_dir=str(aimet_dir))
                enabled_sqnr = _coerce_float_dict(en_res)
                if enabled_sqnr:
                    ran_stepwise = True

            dis_fn = getattr(analyzer, "perform_per_layer_analysis_by_disabling_quantizers", None)
            if callable(dis_fn):
                try:
                    dis_res = dis_fn(sim, results_dir=str(aimet_dir))
                    disabled_sqnr = _coerce_float_dict(dis_res)
                except Exception:
                    pass

            hist_fn = getattr(analyzer, "export_per_layer_stats_histogram", None)
            if callable(hist_fn):
                try:
                    hist_fn(sim, results_dir=str(aimet_dir))
                except Exception as hist_exc:
                    print(f"Note: Skipping AIMET histogram export: {hist_exc}", flush=True)

            mse_fn = getattr(analyzer, "perform_per_layer_mse_loss", None)
            if callable(mse_fn):
                try:
                    mse_res = mse_fn(sim, results_dir=str(aimet_dir))
                    mse_loss = _coerce_float_dict(mse_res)
                except Exception as mse_exc:
                    print(f"Note: Skipping per-layer MSE loss: {mse_exc}", flush=True)

    if not ran_stepwise and callable(getattr(analyzer, "analyze", None)):
        analyzer.analyze(
            quant_scheme=quant_scheme,
            default_param_bw=weights_bw,
            default_activation_bw=act_bw,
            config_file=None,
            results_dir=str(aimet_dir),
        )

    if not enabled_sqnr:
        enabled_sqnr = _read_json_float_dict(aimet_dir / "per_layer_quant_enabled.json")
    if not disabled_sqnr:
        disabled_sqnr = _read_json_float_dict(aimet_dir / "per_layer_quant_disabled.json")
    if not mse_loss:
        mse_loss = _read_json_float_dict(aimet_dir / "per_layer_mse_loss.json")

    histograms = _collect_exported_histograms(aimet_dir)
    generated_at = datetime.now(timezone.utc).isoformat()
    model_name = (
        str(out_cfg.get("name") or "").strip()
        or model_path.stem
        or "model"
    )

    report_path = output_dir / "analytics_report.html"
    summary_path = output_dir / "analytics_summary.json"

    report_html = build_self_contained_html_report(
        model_name=model_name,
        generated_at=generated_at,
        data_count=actual_data_count,
        weights_bw=weights_bw,
        act_bw=act_bw,
        threshold_db=LOW_SNR_THRESHOLD_DB,
        enabled_sqnr=enabled_sqnr,
        disabled_sqnr=disabled_sqnr,
        mse_loss=mse_loss,
        full_quant_sqnr_db=full_quant_sqnr_db,
        histograms=histograms,
    )
    _atomic_write_text(report_path, report_html)

    all_layers = set(enabled_sqnr.keys()) | set(mse_loss.keys()) | set(disabled_sqnr.keys())
    total_layers = len(all_layers) if all_layers else len(model_proto.graph.node)

    low_snr_layers = [
        {"name": lname, "snr_db": round(float(sqnr), 2)}
        for lname, sqnr in enabled_sqnr.items()
        if sqnr < LOW_SNR_THRESHOLD_DB
    ]
    low_snr_layers.sort(key=lambda item: (float(item["snr_db"]), str(item["name"])))

    cal_spec = _read_calibration_spec(cal_dir)
    spec_source = str(cal_spec.get("source") or "").strip().lower() if isinstance(cal_spec, dict) else ""
    raw_sep_dir = str(analytics_cfg.get("dataset_directory") or "").strip()
    if spec_source == "synthetic":
        dataset_source = "synthetic"
        is_synthetic = True
    elif raw_sep_dir and raw_sep_dir != raw_cal_dir:
        dataset_source = "separate"
        is_synthetic = False
    else:
        dataset_source = "calibration"
        is_synthetic = False

    summary_payload: dict[str, Any] = {
        "model_name": model_name,
        "generated_at": generated_at,
        "data_count": actual_data_count,
        "report_file": report_path.name,
        "low_snr_threshold_db": LOW_SNR_THRESHOLD_DB,
        "low_snr_layers": low_snr_layers,
        "total_layers": total_layers,
        "dataset_source": dataset_source,
        "is_synthetic": is_synthetic,
    }
    if is_synthetic:
        summary_payload["smoke_test_only"] = True
        summary_payload["note"] = (
            "Synthetic data used — build smoke test only, not accuracy evidence."
        )
    elif not enabled_sqnr:
        summary_payload["note"] = (
            "Per-layer SQNR scores were not produced for this graph; open analytics_report.html for details."
        )

    _atomic_write_text(summary_path, json.dumps(summary_payload, indent=2))
    print(f"ONNX sensitivity report written to {report_path}", flush=True)
    print(f"ONNX sensitivity summary written to {summary_path}", flush=True)
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ONNX quantization sensitivity analysis using AIMET-ONNX QuantAnalyzer."
    )
    parser.add_argument(
        "--config",
        "-c",
        default="/workspace/cmon/config.yaml",
        type=Path,
        help="Path to YAML configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report_path = run_onnx_sensitivity(args.config)
    print(f"Output: {report_path}")


if __name__ == "__main__":
    main()
