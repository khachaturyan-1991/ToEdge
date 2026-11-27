"""Shared calibration image preprocessing and .npy dataset generation pipeline."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from app.core.model_inputs import extract_shape_hw_and_layout, inspect_inputs
from app.core.workspace_paths import resolve_cmon_path

ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
CalibrationFormat = Literal["individual_nchw_float", "individual_nhwc_float", "stacked_nhwc_uint8"]
InputLayout = Literal["NCHW", "NHWC"]


def deduplicate_image_filename(raw_name: str, seen_lower: set[str]) -> tuple[str, bool]:
    """
    Return `(unique_basename, was_renamed)` for an uploaded calibration image path.

    Prevents silent overwrites when nested folders contain files with identical basenames
    (e.g. `train/0001.png` and `val/0001.png`).
    """
    normalized = str(raw_name or "").replace("\\", "/").strip("/")
    parts = [p for p in Path(normalized).parts if p not in ("", ".", "..")]
    base = parts[-1] if parts else "image.png"
    stem = Path(base).stem or "image"
    suffix = Path(base).suffix

    if base.lower() not in seen_lower:
        seen_lower.add(base.lower())
        return base, False

    if len(parts) >= 2:
        parent_prefix = "_".join(parts[:-1])
        prefixed = f"{parent_prefix}_{base}"
        if prefixed.lower() not in seen_lower:
            seen_lower.add(prefixed.lower())
            return prefixed, True

    counter = 2
    while True:
        candidate = f"{stem}_{counter}{suffix}"
        if candidate.lower() not in seen_lower:
            seen_lower.add(candidate.lower())
            return candidate, True
        counter += 1


def letterbox_rgb(
    image: Image.Image,
    size: tuple[int, int] = (640, 640),
    fill_value: int = 114,
) -> np.ndarray:
    """Letterbox-resize a PIL image to (target_width, target_height) RGB uint8 with constant padding."""
    target_width, target_height = size
    rgb_image = image.convert("RGB")
    width, height = rgb_image.size

    scale = min(target_width / width, target_height / height)
    resized_width = min(max(1, round(width * scale)), target_width)
    resized_height = min(max(1, round(height * scale)), target_height)

    resized = rgb_image.resize(
        (resized_width, resized_height),
        Image.Resampling.BILINEAR,
    )
    canvas = Image.new(
        "RGB",
        (target_width, target_height),
        color=(fill_value, fill_value, fill_value),
    )
    dx = (target_width - resized_width) / 2
    dy = (target_height - resized_height) / 2
    canvas.paste(resized, (round(dx - 0.1), round(dy - 0.1)))
    return np.asarray(canvas, dtype=np.uint8)


def resolve_target_hw_dtype_and_layout(
    config: dict,
    cmon_root: Path,
    model_override: Path | None = None,
) -> tuple[int, int, str, InputLayout]:
    """Determine `(target_height, target_width, dtype, layout)` from the ONNX model or config dict."""
    cal_cfg = config.get("calibration", {}) or {}
    model_cfg = config.get("model", {}) or {}
    inputs_cfg = config.get("inputs", {}) or {}
    parser_cfg = config.get("parser", {}) or {}

    model_candidate = model_override
    if model_candidate is None:
        raw_model = model_cfg.get("path") or inputs_cfg.get("onnx")
        if raw_model:
            candidate = resolve_cmon_path(cmon_root, raw_model)
            if candidate.is_file():
                model_candidate = candidate

    shape = None
    dtype = cal_cfg.get("dtype", "float32")

    if model_candidate is not None and model_candidate.is_file():
        inspected = inspect_inputs(model_candidate)
        if len(inspected) != 1:
            raise ValueError("Expected exactly one tensor ONNX input")
        shape = inspected[0]["shape"]
        dtype = inspected[0]["dtype"]

    if shape is None:
        shape = cal_cfg.get("input_shape")
    if shape is None and model_cfg.get("inputs"):
        shape = model_cfg["inputs"][0].get("shape")
        dtype = model_cfg["inputs"][0].get("dtype", dtype)
    if shape is None and parser_cfg.get("net_input_shapes"):
        shape = next(iter(parser_cfg["net_input_shapes"].values()), None)

    if dtype not in ("float32", "float16"):
        raise ValueError(f"Expected float32 or float16 input dtype; got {dtype}")

    target_h, target_w, layout = extract_shape_hw_and_layout(shape)
    return target_h, target_w, dtype, layout  # type: ignore[return-value]


def resolve_target_hw_and_dtype(
    config: dict,
    cmon_root: Path,
    model_override: Path | None = None,
) -> tuple[int, int, str]:
    """Determine (target_height, target_width, dtype) from the ONNX model or config dict."""
    target_h, target_w, dtype, _ = resolve_target_hw_dtype_and_layout(
        config, cmon_root, model_override=model_override
    )
    return target_h, target_w, dtype


def generate_calibration_dataset(
    images_dir: Path,
    output_dir: Path,
    target_h: int,
    target_w: int,
    dtype: str = "float32",
    fmt: CalibrationFormat = "individual_nchw_float",
    max_samples: int = 100,
    seed: int = 42,
    overwrite: bool = True,
    layout: InputLayout = "NCHW",
) -> int:
    """Convert calibration images in images_dir into .npy files in output_dir.

    Returns the number of processed images.
    """
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Calibration image directory not found: {images_dir}")

    images = sorted(
        p
        for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS
    )
    if not images:
        raise ValueError(f"No PNG/JPG/JPEG images found under {images_dir}")

    sample_count = min(len(images), max_samples)
    selected = sorted(random.Random(seed).sample(images, sample_count))

    output_dir.mkdir(parents=True, exist_ok=True)
    existing = list(output_dir.glob("*.npy"))
    if existing and not overwrite:
        raise FileExistsError(f"Calibration tensors already exist in {output_dir}; use overwrite=True")
    if overwrite:
        for path in existing:
            path.unlink()

    if fmt == "stacked_nhwc_uint8":
        dataset = np.empty((sample_count, target_h, target_w, 3), dtype=np.uint8)
        for index, path in enumerate(selected):
            with Image.open(path) as im:
                dataset[index] = letterbox_rgb(im, size=(target_w, target_h))
        np.save(output_dir / "data.npy", dataset)
        return sample_count

    np_dtype = np.float16 if dtype == "float16" else np.float32
    use_nhwc = (layout == "NHWC") or (fmt == "individual_nhwc_float")
    expected_shape = (1, target_h, target_w, 3) if use_nhwc else (1, 3, target_h, target_w)
    for index, path in enumerate(selected):
        with Image.open(path) as im:
            rgb = letterbox_rgb(im, size=(target_w, target_h))
        norm = rgb.astype(np.float32) / 255.0
        if use_nhwc:
            tensor = np.ascontiguousarray(norm[None]).astype(np_dtype)
        else:
            tensor = np.ascontiguousarray(norm.transpose(2, 0, 1)[None]).astype(np_dtype)
        if tensor.shape != expected_shape:
            raise ValueError(f"Unexpected tensor shape for {path}: {tensor.shape}")
        np.save(output_dir / f"{index:05d}.npy", tensor)
    return sample_count
