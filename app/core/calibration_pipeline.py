"""Shared calibration image preprocessing and .npy dataset generation pipeline."""

from __future__ import annotations

import hashlib
import json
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
CALIBRATION_SPEC_FILENAME = ".calibration_spec.json"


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


def compute_calibration_spec_hash(
    images: list[Path],
    target_h: int,
    target_w: int,
    dtype: str,
    fmt: CalibrationFormat,
    max_samples: int,
    seed: int,
    layout: InputLayout,
) -> str:
    """Compute a deterministic cache key over the selected image files and preprocessing spec."""
    digest = hashlib.sha256()
    spec_meta = {
        "target_h": int(target_h),
        "target_w": int(target_w),
        "dtype": str(dtype),
        "fmt": str(fmt),
        "max_samples": int(max_samples),
        "seed": int(seed),
        "layout": str(layout),
        "count": len(images),
    }
    digest.update(json.dumps(spec_meta, sort_keys=True).encode("utf-8"))
    for img_path in images:
        try:
            st = img_path.stat()
            file_sig = f"{img_path.name}:{st.st_size}:{st.st_mtime_ns}\n"
        except OSError:
            file_sig = f"{img_path.name}\n"
        digest.update(file_sig.encode("utf-8"))
    return digest.hexdigest()


def _has_cached_calibration_outputs(
    output_dir: Path,
    spec_hash: str,
    expected_count: int,
    fmt: CalibrationFormat,
) -> bool:
    """Return True if `output_dir` already holds valid `.npy` outputs matching `spec_hash`."""
    spec_file = output_dir / CALIBRATION_SPEC_FILENAME
    if not spec_file.is_file():
        return False
    try:
        meta = json.loads(spec_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(meta, dict):
        return False
    if meta.get("spec_hash") != spec_hash or int(meta.get("sample_count", -1)) != expected_count:
        return False
    if fmt == "stacked_nhwc_uint8":
        data_file = output_dir / "data.npy"
        return data_file.is_file() and data_file.stat().st_size > 0
    npy_files = [p for p in output_dir.glob("*.npy") if p.is_file() and p.stat().st_size > 0]
    return len(npy_files) == expected_count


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
    use_cache: bool = True,
) -> int:
    """Convert calibration images in images_dir into .npy files in output_dir.

    Uses disk-backed `numpy.lib.format.open_memmap` for `stacked_nhwc_uint8` so large
    datasets (e.g. 1024 x 640 x 640 x 3) are written incrementally per image rather than
    allocating multi-gigabyte arrays in RAM, and caches prepared datasets by input/spec hash.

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
    spec_hash = compute_calibration_spec_hash(
        selected,
        target_h=target_h,
        target_w=target_w,
        dtype=dtype,
        fmt=fmt,
        max_samples=max_samples,
        seed=seed,
        layout=layout,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    if use_cache and overwrite and _has_cached_calibration_outputs(output_dir, spec_hash, sample_count, fmt):
        return sample_count

    existing = list(output_dir.glob("*.npy"))
    if existing and not overwrite:
        raise FileExistsError(f"Calibration tensors already exist in {output_dir}; use overwrite=True")
    if overwrite:
        for path in existing:
            path.unlink()

    if fmt == "stacked_nhwc_uint8":
        out_path = output_dir / "data.npy"
        open_memmap = getattr(getattr(np, "lib", None), "format", None)
        if open_memmap is not None and hasattr(open_memmap, "open_memmap"):
            dataset = np.lib.format.open_memmap(
                str(out_path),
                mode="w+",
                dtype=np.uint8,
                shape=(sample_count, target_h, target_w, 3),
            )
            for index, path in enumerate(selected):
                with Image.open(path) as im:
                    dataset[index] = letterbox_rgb(im, size=(target_w, target_h))
            if hasattr(dataset, "flush"):
                dataset.flush()
            del dataset
        else:
            dataset = np.empty((sample_count, target_h, target_w, 3), dtype=np.uint8)
            for index, path in enumerate(selected):
                with Image.open(path) as im:
                    dataset[index] = letterbox_rgb(im, size=(target_w, target_h))
            np.save(out_path, dataset)
    else:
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

    spec_file = output_dir / CALIBRATION_SPEC_FILENAME
    try:
        spec_file.write_text(
            json.dumps(
                {
                    "spec_hash": spec_hash,
                    "sample_count": sample_count,
                    "target_h": target_h,
                    "target_w": target_w,
                    "dtype": dtype,
                    "fmt": fmt,
                    "layout": layout,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass
    return sample_count
