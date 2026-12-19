#!/usr/bin/env python3
"""Axelera Metis (Voyager SDK) ONNX -> .axm conversion entrypoint."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import onnx
from PIL import Image
import yaml

CMON_ROOT = (
    Path("/workspace/cmon")
    if Path("/workspace/cmon").is_dir()
    else Path(__file__).resolve().parent.parent
)
CONTAINER_CMON_PREFIXES = (Path("/workspace/cmon"), Path("/cmon"))
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

_NORMALIZATION_PRESETS: dict[str, tuple[list[float], list[float]] | None] = {
    "zero_one": ([0.0, 0.0, 0.0], [255.0, 255.0, 255.0]),
    "imagenet": ([123.675, 116.28, 103.53], [58.395, 57.12, 57.375]),
    "neg_one_one": ([127.5, 127.5, 127.5], [127.5, 127.5, 127.5]),
    "caffe": ([123.675, 116.28, 103.53], [1.0, 1.0, 1.0]),
    "clip": ([122.771, 116.746, 104.094], [68.501, 66.632, 70.323]),
    "none": None,
    "custom": None,
}

_RESAMPLING = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
}


def resolve_path(value: str | Path) -> Path:
    """Resolve relative or container-mounted (/workspace/cmon, /cmon) paths against CMON_ROOT."""
    path = Path(value).expanduser()
    if path.is_absolute():
        for prefix in CONTAINER_CMON_PREFIXES:
            try:
                return CMON_ROOT / path.relative_to(prefix)
            except ValueError:
                continue
        return path
    return CMON_ROOT / path


def load_yaml(config_path: str | Path) -> dict:
    resolved = resolve_path(config_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with resolved.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _extract_input_spec(cfg: dict, model_path: Path) -> tuple[str, list[int], int, int, str]:
    """
    Determine `(input_name, shape_4d_batch1, height, width, layout)` from `cfg['model']['inputs']`
    or by inspecting the ONNX graph directly.
    """
    inputs = (cfg.get("model") or {}).get("inputs") or []
    name = ""
    shape: list[int] = []
    if inputs and isinstance(inputs[0], dict):
        name = str(inputs[0].get("name") or "").strip()
        raw_shape = inputs[0].get("shape")
        if isinstance(raw_shape, list) and len(raw_shape) == 4 and all(isinstance(d, int) and d > 0 for d in raw_shape):
            shape = [int(d) for d in raw_shape]

    if not name or len(shape) != 4:
        model = onnx.load(str(model_path), load_external_data=False)
        initializer_names = {init.name for init in model.graph.initializer}
        for inp in model.graph.input:
            if inp.name in initializer_names:
                continue
            raw_dims = [
                int(d.dim_value)
                if d.WhichOneof("value") == "dim_value" and d.dim_value > 0
                else (d.dim_param or None)
                for d in inp.type.tensor_type.shape.dim
            ]
            if len(raw_dims) == 4:
                if raw_dims[0] is None or isinstance(raw_dims[0], str):
                    raw_dims[0] = 1
                if all(isinstance(d, int) and d > 0 for d in raw_dims):
                    name = inp.name
                    shape = [int(d) for d in raw_dims]
                    break

    if not name or len(shape) != 4:
        raise ValueError(
            "Axelera compiler requires a single 4D static-shape input tensor (e.g. [1, 3, H, W])."
        )
    if shape[0] != 1:
        raise ValueError(
            f"Axelera compiler requires batch size 1 during compilation; got shape {shape}."
        )
    if shape[1] == 3 and shape[3] != 3:
        height, width, layout = int(shape[2]), int(shape[3]), "NCHW"
    elif shape[3] == 3 and shape[1] != 3:
        height, width, layout = int(shape[1]), int(shape[2]), "NHWC"
    elif shape[1] == 3 and shape[3] == 3:
        height, width, layout = int(shape[2]), int(shape[3]), "NCHW"
    else:
        raise ValueError(
            f"Axelera image calibration requires a 3-channel RGB input ([1, 3, H, W] or [1, H, W, 3]); got {shape}."
        )

    return name, shape, height, width, layout


def _pin_dynamic_batch_if_needed(model_path: Path, out_dir: Path, input_name: str, input_shape: list[int]) -> Path:
    """If the ONNX input has a symbolic/dynamic batch dimension, write a batch-1 pinned copy in `out_dir`."""
    model = onnx.load(str(model_path), load_external_data=False)
    initializers = {t.name for t in model.graph.initializer}
    initializers.update(t.values.name for t in model.graph.sparse_initializer)
    needs_pin = False
    input_batch_params: set[str] = set()
    unnamed_dynamic = False
    runtime_inputs = [inp for inp in model.graph.input if inp.name not in initializers]

    for inp in runtime_inputs:
        if inp.name == input_name and len(inp.type.tensor_type.shape.dim) == 4:
            d0 = inp.type.tensor_type.shape.dim[0]
            kind = d0.WhichOneof("value")
            if kind == "dim_param":
                if d0.dim_param:
                    input_batch_params.add(d0.dim_param)
                d0.ClearField("dim_param")
                d0.dim_value = int(input_shape[0])
                needs_pin = True
            elif kind != "dim_value" or d0.dim_value != input_shape[0]:
                if kind is None:
                    unnamed_dynamic = True
                d0.ClearField("dim_param")
                d0.dim_value = int(input_shape[0])
                needs_pin = True

    if not needs_pin:
        return model_path

    single_runtime_input = len(runtime_inputs) == 1
    for out in model.graph.output:
        if len(out.type.tensor_type.shape.dim) >= 1:
            od0 = out.type.tensor_type.shape.dim[0]
            okind = od0.WhichOneof("value")
            if okind == "dim_param" and od0.dim_param in input_batch_params:
                od0.ClearField("dim_param")
                od0.dim_value = int(input_shape[0])
            elif okind is None and (unnamed_dynamic or single_runtime_input):
                od0.ClearField("dim_param")
                od0.dim_value = int(input_shape[0])

    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception:
        pass

    pinned_path = out_dir / f"{model_path.stem}.batch1.onnx"
    onnx.save(model, str(pinned_path))
    return pinned_path


def _parse_rgb_triplet(value: object, name: str) -> list[float]:
    if isinstance(value, str):
        s = value.strip()
        items: list[object] = json.loads(s) if s.startswith("[") else [p.strip() for p in s.split(",")]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        raise ValueError(f"Axelera normalization '{name}' must be a 3-element list of numbers.")
    if not isinstance(items, list) or len(items) != 3:
        raise ValueError(f"Axelera normalization '{name}' must contain exactly 3 values.")
    out: list[float] = []
    for item in items:
        if isinstance(item, bool) or item is None:
            raise ValueError(f"Axelera normalization '{name}' contains an invalid value: {item!r}.")
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError(f"Axelera normalization '{name}' values must be finite.")
        out.append(fval)
    return out


def resolve_normalization(
    norm_cfg: dict | None,
) -> tuple[str, list[float] | None, list[float] | None]:
    cfg = norm_cfg or {}
    if not isinstance(cfg, dict):
        raise ValueError("calibration.normalization must be a YAML mapping (dict).")
    raw_preset = cfg.get("preset")
    preset = str(raw_preset if raw_preset is not None else "zero_one").strip() or "zero_one"
    if preset not in _NORMALIZATION_PRESETS:
        raise ValueError(f"Unsupported Axelera normalization preset '{preset}'.")
    if preset == "none":
        return "none", None, None
    if preset == "custom":
        mean = _parse_rgb_triplet(cfg.get("mean"), "mean")
        std = _parse_rgb_triplet(cfg.get("std"), "std")
        if any(v <= 0.0 for v in std):
            raise ValueError("Axelera custom normalization 'std' values must all be > 0.")
        return "custom", mean, std
    vals = _NORMALIZATION_PRESETS[preset]
    assert vals is not None
    return preset, list(vals[0]), list(vals[1])


def _preprocess_pil_image(
    img: Image.Image,
    target_h: int,
    target_w: int,
    prep_cfg: dict | None,
) -> np.ndarray:
    """Resize/pad a PIL image into `(target_h, target_w, 3)` uint8 matching `calibration.preprocessing`."""
    cfg = prep_cfg if isinstance(prep_cfg, dict) else {}
    strategy = str(cfg.get("resize_strategy") or "letterbox").strip().lower()
    interp_name = str(cfg.get("interpolation") or "bilinear").strip().lower()
    resample = _RESAMPLING.get(interp_name, Image.Resampling.BILINEAR)
    pad_value = max(0, min(255, int(cfg.get("pad_value", 114))))
    pad_pos = str(cfg.get("pad_position") or "center").strip().lower()
    color_fmt = str(cfg.get("color_format") or "rgb").strip().lower()

    rgb = img.convert("RGB")
    src_w, src_h = rgb.size

    if strategy == "stretch":
        out_img = rgb.resize((target_w, target_h), resample) if (src_w, src_h) != (target_w, target_h) else rgb
    elif strategy == "center_crop":
        scale = max(target_w / src_w, target_h / src_h)
        rw = max(target_w, round(src_w * scale))
        rh = max(target_h, round(src_h * scale))
        resized = rgb.resize((rw, rh), resample)
        left = max(0, (rw - target_w) // 2)
        top = max(0, (rh - target_h) // 2)
        out_img = resized.crop((left, top, left + target_w, top + target_h))
    else:
        scale = min(target_w / src_w, target_h / src_h)
        rw = min(max(1, round(src_w * scale)), target_w)
        rh = min(max(1, round(src_h * scale)), target_h)
        resized = rgb.resize((rw, rh), resample)
        out_img = Image.new("RGB", (target_w, target_h), color=(pad_value, pad_value, pad_value))
        if pad_pos == "top_left":
            dx, dy = 0, 0
        else:
            dx = round((target_w - rw) / 2 - 0.1)
            dy = round((target_h - rh) / 2 - 0.1)
        out_img.paste(resized, (dx, dy))

    arr = np.asarray(out_img, dtype=np.uint8)
    if color_fmt == "bgr":
        arr = arr[..., ::-1].copy()
    return arr


def _apply_normalization_and_layout(
    hwc_uint8_or_float: np.ndarray,
    layout: str,
    preset: str,
    mean: list[float] | None,
    std: list[float] | None,
    color_format: str = "rgb",
) -> np.ndarray:
    """Convert `(H, W, 3)` `[0, 255]` array into normalized `(1, 3, H, W)` or `(1, H, W, 3)` float32."""
    x = hwc_uint8_or_float.astype(np.float32)
    if preset != "none" and mean is not None and std is not None:
        if str(color_format or "rgb").strip().lower() == "bgr":
            mean = list(reversed(mean))
            std = list(reversed(std))
        m = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
        s = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
        x = (x - m) / s
    if layout == "NCHW":
        x = np.transpose(x, (2, 0, 1))
    return np.expand_dims(x, axis=0).astype(np.float32)


def load_calibration_batches(
    cal_dir: Path,
    *,
    height: int,
    width: int,
    layout: str,
    num_samples: int,
    prep_cfg: dict | None,
    norm_cfg: dict | None,
) -> tuple[list[np.ndarray], str]:
    """
    Load up to `num_samples` float32 batches matching the ONNX input shape.
    Order of precedence:
    1. Raw images in `calibration/images/` (or `calibration/`).
    2. Prepared `calibration/*.npy` tensors.
    3. Deterministic synthetic fallback tensors if neither exists.
    Returns `(batches, source_label)`.
    """
    preset, mean, std = resolve_normalization(norm_cfg)
    color_fmt = str((prep_cfg or {}).get("color_format") or "rgb").strip().lower()
    max_count = max(1, int(num_samples))

    images_dir = cal_dir / "images"
    source_imgs: list[Path] = []
    if images_dir.is_dir():
        source_imgs = sorted(
            p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    if not source_imgs and cal_dir.is_dir():
        source_imgs = sorted(
            p for p in cal_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    if source_imgs:
        batches: list[np.ndarray] = []
        for img_path in source_imgs[:max_count]:
            with Image.open(img_path) as im:
                hwc = _preprocess_pil_image(im, height, width, prep_cfg)
            batches.append(_apply_normalization_and_layout(hwc, layout, preset, mean, std, color_format=color_fmt))
        return batches, "images"

    npy_files = sorted(cal_dir.glob("*.npy")) if cal_dir.is_dir() else []
    if npy_files:
        spec_data: dict = {}
        spec_file = cal_dir / ".calibration_spec.json"
        if spec_file.is_file():
            try:
                loaded_spec = json.loads(spec_file.read_text(encoding="utf-8"))
                if isinstance(loaded_spec, dict):
                    spec_data = loaded_spec
            except (OSError, json.JSONDecodeError):
                spec_data = {}

        spec_layout_raw = str(spec_data.get("layout") or "").strip().upper()
        spec_layout = spec_layout_raw if spec_layout_raw in ("NCHW", "NHWC") else None
        spec_norm = spec_data.get("normalization") if isinstance(spec_data.get("normalization"), dict) else None
        spec_source = str(spec_data.get("source") or "").strip().lower()

        batches = []
        for npy_path in npy_files:
            if len(batches) >= max_count:
                break
            arr = np.load(str(npy_path))
            samples = [arr[i] for i in range(arr.shape[0])] if arr.ndim == 4 else ([arr] if arr.ndim == 3 else [])
            for sample in samples:
                if len(batches) >= max_count:
                    break
                eff_npy_layout = spec_layout or layout
                if eff_npy_layout not in ("NCHW", "NHWC"):
                    eff_npy_layout = "NCHW" if sample.shape[0] == 3 else "NHWC"

                if sample.ndim == 3 and eff_npy_layout == "NCHW":
                    hwc = np.transpose(sample, (1, 2, 0))
                else:
                    hwc = sample

                if sample.dtype == np.uint8:
                    hwc_f = hwc.astype(np.float32)
                    if hwc_f.shape[0] != height or hwc_f.shape[1] != width:
                        pil_im = Image.fromarray(np.clip(np.round(hwc_f), 0, 255).astype(np.uint8))
                        hwc_f = _preprocess_pil_image(pil_im, height, width, prep_cfg).astype(np.float32)
                    batches.append(_apply_normalization_and_layout(hwc_f, layout, preset, mean, std, color_format=color_fmt))
                else:
                    hwc_f = hwc.astype(np.float32)
                    needs_norm = False
                    if isinstance(spec_norm, dict) and spec_norm.get("preset"):
                        spec_preset = str(spec_norm.get("preset")).strip()
                        if spec_preset == "zero_one" and preset != "zero_one":
                            hwc_f = hwc_f * 255.0
                            needs_norm = True
                    elif spec_source == "synthetic" and preset != "zero_one":
                        hwc_f = hwc_f * 255.0
                        needs_norm = True

                    if needs_norm:
                        batches.append(_apply_normalization_and_layout(hwc_f, layout, preset, mean, std, color_format=color_fmt))
                    else:
                        out_t = np.transpose(hwc_f, (2, 0, 1)) if layout == "NCHW" else hwc_f
                        batches.append(np.expand_dims(out_t, axis=0).astype(np.float32))
        if batches:
            return batches, "npy"

    rng = np.random.default_rng(0)
    batches = []
    for _ in range(min(max_count, 8)):
        synth_hwc = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        batches.append(_apply_normalization_and_layout(synth_hwc, layout, preset, mean, std, color_format=color_fmt))
    return batches, "synthetic"


def _build_compiler_config(compiler_cls, *, out_name: str, target_cfg: dict):
    """Instantiate `axelera.compiler.CompilerConfig`."""
    aipu_cores = int(target_cfg.get("aipu_cores_used", 1))
    resources_used = float(target_cfg.get("resources_used", 0.25))
    desired_kwargs: dict[str, object] = {
        "model_name": out_name,
        "aipu_cores_used": aipu_cores,
        "resources_used": resources_used,
        "output_axm_format": True,
    }

    # Pydantic v2 BaseModel exposes `model_fields` with `populate_by_name=True` even when
    # `inspect.signature` lists field aliases (`aipu_cores`, `resources`).
    required_target_keys = ("aipu_cores_used", "resources_used")
    model_fields = getattr(compiler_cls, "model_fields", None)
    if isinstance(model_fields, dict):
        missing = [k for k in required_target_keys if k not in model_fields]
        if missing:
            raise ValueError(
                f"Axelera CompilerConfig does not recognize required field(s): {', '.join(missing)}."
            )
        filtered = {k: v for k, v in desired_kwargs.items() if k in model_fields}
        cfg_obj = compiler_cls(**filtered)
    else:
        try:
            sig = inspect.signature(compiler_cls)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if not has_var_kw:
                missing = [k for k in required_target_keys if k not in sig.parameters]
                if missing:
                    raise ValueError(
                        f"Axelera CompilerConfig does not recognize required field(s): {', '.join(missing)}."
                    )
                filtered = {k: v for k, v in desired_kwargs.items() if k in sig.parameters}
                cfg_obj = compiler_cls(**filtered)
            else:
                cfg_obj = compiler_cls(**desired_kwargs)
        except (TypeError, ValueError) as exc:
            if "does not recognize required field" in str(exc):
                raise
            cfg_obj = compiler_cls(**desired_kwargs)

    if isinstance(cfg_obj, dict):
        for req_k, req_v in (("aipu_cores_used", aipu_cores), ("resources_used", resources_used)):
            if cfg_obj.get(req_k) != req_v:
                raise ValueError(f"Axelera CompilerConfig failed to apply '{req_k}'={req_v!r}.")
    else:
        for req_k, req_v in (("aipu_cores_used", aipu_cores), ("resources_used", resources_used)):
            if not hasattr(cfg_obj, req_k) or getattr(cfg_obj, req_k) != req_v:
                raise ValueError(f"Axelera CompilerConfig failed to apply '{req_k}'={req_v!r}.")
    return cfg_obj


def _import_axelera_compiler():
    from axelera import compiler  # type: ignore[import-not-found]
    return compiler


def run_axelera_compile(cfg: dict, *, compiler_mod=None) -> Path:
    model_rel = str((cfg.get("model") or {}).get("path") or "").strip()
    if not model_rel:
        raise ValueError("Missing 'model.path' in Axelera configuration.")
    model_path = resolve_path(model_rel)
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    target_cfg = cfg.get("target") or {}
    aipu_cores = int(target_cfg.get("aipu_cores_used", 1))
    if aipu_cores not in (1, 2, 3, 4):
        raise ValueError(f"target.aipu_cores_used must be between 1 and 4; got {aipu_cores}.")
    resources_used = float(target_cfg.get("resources_used", 0.25))
    if not (0.0 < resources_used <= 1.0):
        raise ValueError(f"target.resources_used must be in (0.0, 1.0]; got {resources_used}.")

    cal_cfg = cfg.get("calibration") or {}
    cal_dir = resolve_path(str(cal_cfg.get("directory") or "calibration/"))
    requested_num = int(cal_cfg.get("num_samples") or 32)
    if requested_num < 1:
        raise ValueError(f"calibration.num_samples must be >= 1; got {requested_num}.")

    out_cfg = cfg.get("output") or {}
    out_dir = resolve_path(str(out_cfg.get("directory") or "output/"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = str(out_cfg.get("name") or "").strip() or model_path.stem or "model"

    input_name, input_shape, height, width, layout = _extract_input_spec(cfg, model_path)
    compile_model_path = _pin_dynamic_batch_if_needed(model_path, out_dir, input_name, input_shape)

    batches, cal_src = load_calibration_batches(
        cal_dir,
        height=height,
        width=width,
        layout=layout,
        num_samples=requested_num,
        prep_cfg=cal_cfg.get("preprocessing"),
        norm_cfg=cal_cfg.get("normalization"),
    )

    compiler = compiler_mod if compiler_mod is not None else _import_axelera_compiler()
    compiler_cfg_cls = getattr(compiler, "CompilerConfig")
    compiler_cfg = _build_compiler_config(compiler_cfg_cls, out_name=out_name, target_cfg=target_cfg)

    print(
        f"Axelera Metis compile starting (model={compile_model_path.name}, input={input_name} {input_shape}, "
        f"cores={aipu_cores}, resources={resources_used}, samples={len(batches)} [{cal_src}])",
        flush=True,
    )

    qmodel = compiler.quantize(
        model=str(compile_model_path),
        calibration_dataset=batches,
        config=compiler_cfg,
    )

    target_axm = out_dir / f"{out_name}.axm"
    if target_axm.is_file():
        target_axm.unlink()
    pre_existing_axms: dict[Path, int] = {
        p.resolve(): p.stat().st_mtime_ns for p in out_dir.glob("*.axm") if p.is_file()
    }

    # Axelera quirk: compiler.compile() requires a relative `output_dir` and may emit `<name>.axm`
    # either in the parent of `output_dir` (`.`) or inside `output_dir`.
    old_cwd = Path.cwd()
    try:
        os.chdir(out_dir)
        with tempfile.TemporaryDirectory(prefix="axelera_compile_", dir=".") as tmp_dir:
            rel_out_dir = Path(Path(tmp_dir).name)
            compiler.compile(
                model=qmodel,
                config=compiler_cfg,
                output_dir=rel_out_dir,
            )

            tmp_path = out_dir / rel_out_dir
            emitted_in_tmp = sorted(
                (p for p in tmp_path.rglob("*.axm") if p.is_file()),
                key=lambda p: p.stat().st_mtime_ns,
                reverse=True,
            )
            toml_in_tmp = sorted(
                (p for p in tmp_path.rglob("compiler_config_final.toml") if p.is_file()),
                key=lambda p: p.stat().st_mtime_ns,
                reverse=True,
            )
            if toml_in_tmp:
                shutil.move(str(toml_in_tmp[0]), str(out_dir / "compiler_config_final.toml"))

            chosen_axm: Path | None = None
            if emitted_in_tmp:
                chosen_axm = emitted_in_tmp[0]
            else:
                # Check parent directory (`.` == `out_dir`) for newly written/updated `.axm`
                preferred_names = [f"{out_name}.axm", f"{compile_model_path.stem}.axm", f"{model_path.stem}.axm"]
                for pname in preferred_names:
                    cand = out_dir / pname
                    if cand.is_file() and cand.stat().st_size > 0:
                        old_ns = pre_existing_axms.get(cand.resolve())
                        if old_ns is None or cand.stat().st_mtime_ns > old_ns:
                            chosen_axm = cand
                            break
                if chosen_axm is None:
                    fresh_parent = sorted(
                        (
                            p
                            for p in out_dir.glob("*.axm")
                            if p.is_file()
                            and (
                                p.resolve() not in pre_existing_axms
                                or p.stat().st_mtime_ns > pre_existing_axms[p.resolve()]
                            )
                        ),
                        key=lambda p: p.stat().st_mtime_ns,
                        reverse=True,
                    )
                    if fresh_parent:
                        chosen_axm = fresh_parent[0]

            if chosen_axm is not None and chosen_axm.resolve() != target_axm.resolve():
                shutil.move(str(chosen_axm), str(target_axm))
    finally:
        os.chdir(old_cwd)

    if not target_axm.is_file():
        raise FileNotFoundError(f"Axelera compiler completed, but {target_axm} was not found in {out_dir}.")
    if target_axm.stat().st_size <= 0:
        raise RuntimeError(f"Axelera compiler produced an empty 0-byte artifact: {target_axm}")

    print(f"Compiled Axelera Metis binary: {target_axm}", flush=True)
    return target_axm


def main() -> None:
    parser = argparse.ArgumentParser(description="Axelera Metis (Voyager SDK) ONNX -> .axm worker.")
    parser.add_argument("--config", "-c", default="/workspace/cmon/config.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    output = run_axelera_compile(cfg)
    print(f"Output: {output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
