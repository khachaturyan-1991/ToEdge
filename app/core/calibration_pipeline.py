"""Shared calibration image preprocessing and .npy dataset generation pipeline."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import random
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from app.core.model_inputs import extract_shape_hw_and_layout, inspect_inputs, resolve_effective_shape
from app.core.normalization import apply_normalization, resolve_normalization_params
from app.core.workspace_paths import resolve_cmon_path

ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
CalibrationFormat = Literal["individual_nchw_float", "individual_nhwc_float", "stacked_nhwc_uint8"]
CalibrationSource = Literal["uploaded", "synthetic", "none"]
InputLayout = Literal["NCHW", "NHWC"]
CALIBRATION_SPEC_FILENAME = ".calibration_spec.json"
CALIBRATION_STATS_FILENAME = ".calibration_stats.json"


def compute_and_save_calibration_stats(cal_dir: Path) -> dict[str, list[float]] | None:
    """Compute per-channel RGB mean/std (0–255 scale, 1 decimal) for uploaded images and persist them."""
    images_dir = cal_dir / "images"
    stats_path = cal_dir / CALIBRATION_STATS_FILENAME
    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS
    ) if images_dir.is_dir() else []

    if not image_paths:
        stats_path.unlink(missing_ok=True)
        return None

    sum_c = np.zeros(3, dtype=np.float64)
    sum_sq_c = np.zeros(3, dtype=np.float64)
    pixel_count = 0

    for img_path in image_paths:
        with Image.open(img_path) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float64)
        flat = arr.reshape(-1, 3)
        sum_c += flat.sum(axis=0)
        sum_sq_c += np.square(flat).sum(axis=0)
        pixel_count += flat.shape[0]

    if pixel_count <= 0:
        stats_path.unlink(missing_ok=True)
        return None

    mean = sum_c / pixel_count
    var = np.maximum(sum_sq_c / pixel_count - mean * mean, 0.0)
    std = np.sqrt(var)
    stats = {
        "mean_rgb": [round(float(x), 1) for x in mean],
        "std_rgb": [round(float(x), 1) for x in std],
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def load_calibration_stats(cal_dir: Path) -> dict[str, list[float]] | None:
    """Load persisted calibration RGB stats without recomputing from images."""
    stats_path = cal_dir / CALIBRATION_STATS_FILENAME
    if not stats_path.is_file():
        return None
    try:
        data = json.loads(stats_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    mean_rgb = data.get("mean_rgb")
    std_rgb = data.get("std_rgb")
    if (
        isinstance(mean_rgb, list)
        and isinstance(std_rgb, list)
        and len(mean_rgb) == 3
        and len(std_rgb) == 3
        and all(isinstance(v, (int, float)) for v in (*mean_rgb, *std_rgb))
    ):
        return {
            "mean_rgb": [float(v) for v in mean_rgb],
            "std_rgb": [float(v) for v in std_rgb],
        }
    return None
DEFAULT_SYNTHETIC_SAMPLES = 32
SYNTHETIC_CALIBRATION_BADGE = "Synthetic calibration — accuracy degraded"

RESIZE_STRATEGIES: tuple[str, ...] = ("letterbox", "center_crop", "stretch")
INTERPOLATION_MODES: dict[str, Image.Resampling] = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
}
PAD_POSITIONS: tuple[str, ...] = ("center", "top_left")
COLOR_FORMATS: tuple[str, ...] = ("rgb", "bgr")
DEFAULT_PREPROCESSING_CONFIG: dict[str, object] = {
    "resize_strategy": "letterbox",
    "interpolation": "bilinear",
    "pad_value": 114,
    "pad_position": "center",
    "color_format": "rgb",
}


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


def preprocess_image(
    img: Image.Image,
    target_h: int,
    target_w: int,
    *,
    resize_strategy: str = "letterbox",
    interpolation: str = "bilinear",
    pad_value: int = 114,
    pad_position: str = "center",
    color_format: str = "rgb",
) -> np.ndarray:
    """
    Preprocess a PIL image into a contiguous `(target_h, target_w, 3)` `uint8` array.

    - `resize_strategy`: `"letterbox"` (aspect-preserving + padding), `"center_crop"`
      (aspect-preserving scale to cover + center crop), or `"stretch"` (direct resize).
    - `interpolation`: `"nearest"`, `"bilinear"`, or `"bicubic"`.
    - `pad_value`: constant fill value `0..255` used for `"letterbox"` padding.
    - `pad_position`: `"center"` or `"top_left"` placement for `"letterbox"`.
    - `color_format`: `"rgb"` or `"bgr"` channel order.
    """
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"target_h and target_w must be positive integers; got ({target_h}, {target_w}).")

    strategy = str(resize_strategy or "letterbox").strip().lower()
    if strategy not in RESIZE_STRATEGIES:
        raise ValueError(
            f"Unsupported resize_strategy {resize_strategy!r}; expected one of {RESIZE_STRATEGIES}."
        )

    interp_key = str(interpolation or "bilinear").strip().lower()
    if interp_key not in INTERPOLATION_MODES:
        raise ValueError(
            f"Unsupported interpolation {interpolation!r}; expected one of {tuple(INTERPOLATION_MODES)}."
        )
    resample = INTERPOLATION_MODES[interp_key]

    if isinstance(pad_value, bool) or not isinstance(pad_value, (int, np.integer)):
        raise ValueError(f"pad_value must be an integer in 0..255; got {pad_value!r}.")
    pad_val = int(pad_value)
    if not (0 <= pad_val <= 255):
        raise ValueError(f"pad_value must be in range 0..255; got {pad_val}.")

    pad_pos = str(pad_position or "center").strip().lower()
    if pad_pos not in PAD_POSITIONS:
        raise ValueError(
            f"Unsupported pad_position {pad_position!r}; expected one of {PAD_POSITIONS}."
        )

    color_fmt = str(color_format or "rgb").strip().lower()
    if color_fmt not in COLOR_FORMATS:
        raise ValueError(
            f"Unsupported color_format {color_format!r}; expected one of {COLOR_FORMATS}."
        )

    rgb_image = img.convert("RGB")
    width, height = rgb_image.size

    if strategy == "letterbox":
        scale = min(target_w / width, target_h / height)
        resized_width = min(max(1, round(width * scale)), target_w)
        resized_height = min(max(1, round(height * scale)), target_h)
        resized = rgb_image.resize((resized_width, resized_height), resample)
        canvas = Image.new(
            "RGB",
            (target_w, target_h),
            color=(pad_val, pad_val, pad_val),
        )
        if pad_pos == "top_left":
            paste_x, paste_y = 0, 0
        else:
            dx = (target_w - resized_width) / 2
            dy = (target_h - resized_height) / 2
            paste_x, paste_y = round(dx - 0.1), round(dy - 0.1)
        canvas.paste(resized, (paste_x, paste_y))
        arr = np.asarray(canvas, dtype=np.uint8)
    elif strategy == "center_crop":
        scale = max(target_w / width, target_h / height)
        resized_width = max(target_w, round(width * scale))
        resized_height = max(target_h, round(height * scale))
        resized = rgb_image.resize((resized_width, resized_height), resample)
        left = max(0, (resized_width - target_w) // 2)
        top = max(0, (resized_height - target_h) // 2)
        cropped = resized.crop((left, top, left + target_w, top + target_h))
        arr = np.asarray(cropped, dtype=np.uint8)
    else:  # "stretch"
        resized = rgb_image.resize((target_w, target_h), resample)
        arr = np.asarray(resized, dtype=np.uint8)

    if color_fmt == "bgr":
        return np.ascontiguousarray(arr[..., ::-1])
    return np.ascontiguousarray(arr)


def _encode_rgb_png_data_uri(arr: np.ndarray) -> str:
    """Encode an `(H, W, 3)` RGB `uint8` array as a base64 PNG data URI."""
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_preprocessing_preview(
    images_dir: Path,
    target_h: int,
    target_w: int,
    preprocessing_cfg: dict | None = None,
    dtype: str = "float32",
    sample_index: int = 0,
    normalization_cfg: dict | None = None,
) -> dict | None:
    """
    Build a side-by-side Original vs. Preprocessed preview payload for one image in `images_dir`.

    Returns `None` if `images_dir` is missing or contains no PNG/JPG/JPEG images.
    For `color_format="bgr"`, the displayed preview image is converted back to RGB so
    browsers render true colors accurately while `preprocessed_meta["color_format"]` marks `"bgr"`.
    """
    if images_dir is None or not Path(images_dir).is_dir():
        return None
    if target_h <= 0 or target_w <= 0:
        return None

    images = sorted(
        p
        for p in Path(images_dir).rglob("*")
        if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS and p.stat().st_size > 0
    )
    if not images:
        return None

    total = len(images)
    idx = int(sample_index) % total
    img_path = images[idx]

    prep = preprocessing_cfg if isinstance(preprocessing_cfg, dict) else {}
    strategy = str(prep.get("resize_strategy") or DEFAULT_PREPROCESSING_CONFIG["resize_strategy"]).strip().lower()
    interp = str(prep.get("interpolation") or DEFAULT_PREPROCESSING_CONFIG["interpolation"]).strip().lower()
    raw_pad = prep.get("pad_value")
    try:
        pad_val = int(raw_pad) if raw_pad is not None else int(DEFAULT_PREPROCESSING_CONFIG["pad_value"])
    except (TypeError, ValueError):
        pad_val = int(DEFAULT_PREPROCESSING_CONFIG["pad_value"])
    pad_val = max(0, min(255, pad_val))
    pad_pos = str(prep.get("pad_position") or DEFAULT_PREPROCESSING_CONFIG["pad_position"]).strip().lower()
    color_fmt = str(prep.get("color_format") or DEFAULT_PREPROCESSING_CONFIG["color_format"]).strip().lower()

    if strategy not in RESIZE_STRATEGIES:
        strategy = str(DEFAULT_PREPROCESSING_CONFIG["resize_strategy"])
    if interp not in INTERPOLATION_MODES:
        interp = str(DEFAULT_PREPROCESSING_CONFIG["interpolation"])
    if pad_pos not in PAD_POSITIONS:
        pad_pos = str(DEFAULT_PREPROCESSING_CONFIG["pad_position"])
    if color_fmt not in COLOR_FORMATS:
        color_fmt = str(DEFAULT_PREPROCESSING_CONFIG["color_format"])

    with Image.open(img_path) as raw_im:
        orig_rgb = np.asarray(raw_im.convert("RGB"), dtype=np.uint8)
        prep_arr = preprocess_image(
            raw_im,
            target_h=int(target_h),
            target_w=int(target_w),
            resize_strategy=strategy,
            interpolation=interp,
            pad_value=pad_val,
            pad_position=pad_pos,
            color_format=color_fmt,
        )

    display_prep = np.ascontiguousarray(prep_arr[..., ::-1]) if color_fmt == "bgr" else prep_arr
    eff_dtype = str(dtype or "float32").strip() or "float32"

    norm_cfg_safe = normalization_cfg if isinstance(normalization_cfg, dict) else None
    try:
        norm_preset, _, _ = resolve_normalization_params(norm_cfg_safe)
    except ValueError:
        norm_cfg_safe = None
        norm_preset, _, _ = resolve_normalization_params(None)

    if eff_dtype == "uint8":
        norm_arr = prep_arr
        tensor_range = f"{int(prep_arr.min())}–{int(prep_arr.max())}"
    else:
        norm_arr = apply_normalization(prep_arr, norm_cfg_safe, color_format=color_fmt)
        tensor_range = f"{float(norm_arr.min()):.3f}–{float(norm_arr.max()):.3f}"

    orig_h, orig_w = orig_rgb.shape[:2]
    prep_h, prep_w = prep_arr.shape[:2]

    return {
        "original_data_uri": _encode_rgb_png_data_uri(orig_rgb),
        "preprocessed_data_uri": _encode_rgb_png_data_uri(display_prep),
        "original_meta": {
            "filename": img_path.name,
            "shape": f"{orig_h} x {orig_w} x 3",
            "dtype": "uint8",
            "value_range": f"{int(orig_rgb.min())}–{int(orig_rgb.max())}",
        },
        "preprocessed_meta": {
            "shape": f"{prep_h} x {prep_w} x 3",
            "dtype": eff_dtype,
            "value_range": f"{int(prep_arr.min())}–{int(prep_arr.max())}",
            "tensor_dtype": eff_dtype,
            "tensor_min": float(norm_arr.min()),
            "tensor_max": float(norm_arr.max()),
            "tensor_value_range": tensor_range,
            "normalization_preset": norm_preset,
            "resize_strategy": strategy,
            "interpolation": interp,
            "pad_value": pad_val,
            "pad_position": pad_pos,
            "color_format": color_fmt,
        },
        "sample_index": idx,
        "total_images": total,
    }


def letterbox_rgb(
    image: Image.Image,
    size: tuple[int, int] = (640, 640),
    fill_value: int = 114,
) -> np.ndarray:
    """Letterbox-resize a PIL image to (target_width, target_height) RGB uint8 with constant padding."""
    target_width, target_height = size
    return preprocess_image(
        image,
        target_h=target_height,
        target_w=target_width,
        resize_strategy="letterbox",
        interpolation="bilinear",
        pad_value=fill_value,
        pad_position="center",
        color_format="rgb",
    )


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

    target_h, target_w, layout = extract_shape_hw_and_layout(resolve_effective_shape(shape))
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
    *,
    resize_strategy: str = "letterbox",
    interpolation: str = "bilinear",
    pad_value: int = 114,
    pad_position: str = "center",
    color_format: str = "rgb",
    normalization: dict | None = None,
) -> str:
    """Compute a deterministic cache key over the selected image files and preprocessing spec."""
    digest = hashlib.sha256()
    norm_preset, norm_mean, norm_std = resolve_normalization_params(normalization)
    spec_meta = {
        "target_h": int(target_h),
        "target_w": int(target_w),
        "dtype": str(dtype),
        "fmt": str(fmt),
        "max_samples": int(max_samples),
        "seed": int(seed),
        "layout": str(layout),
        "count": len(images),
        "resize_strategy": str(resize_strategy).strip().lower(),
        "interpolation": str(interpolation).strip().lower(),
        "pad_value": int(pad_value),
        "pad_position": str(pad_position).strip().lower(),
        "color_format": str(color_format).strip().lower(),
        "normalization_preset": norm_preset,
        "normalization_mean": norm_mean,
        "normalization_std": norm_std,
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
    if meta.get("source") not in (None, "uploaded"):
        return False
    if meta.get("spec_hash") != spec_hash or int(meta.get("sample_count", -1)) != expected_count:
        return False
    if fmt == "stacked_nhwc_uint8":
        data_file = output_dir / "data.npy"
        return data_file.is_file() and data_file.stat().st_size > 0
    npy_files = [p for p in output_dir.glob("*.npy") if p.is_file() and p.stat().st_size > 0]
    return len(npy_files) == expected_count


def detect_calibration_source(cal_dir: Path | None) -> CalibrationSource:
    """
    Inspect `cal_dir` and return `'uploaded'`, `'synthetic'`, or `'none'`.

    - Returns `'uploaded'` when user images exist under `cal_dir/images` or non-synthetic
      `.npy` / image files exist in `cal_dir`.
    - Returns `'synthetic'` when `.calibration_spec.json` marks `"source": "synthetic"`
      and no user images exist in `cal_dir/images`.
    - Returns `'none'` otherwise.
    """
    if cal_dir is None or not cal_dir.is_dir():
        return "none"

    images_dir = cal_dir / "images"
    if images_dir.is_dir() and any(
        p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS and p.stat().st_size > 0
        for p in images_dir.iterdir()
    ):
        return "uploaded"

    spec_file = cal_dir / CALIBRATION_SPEC_FILENAME
    spec_source: str | None = None
    if spec_file.is_file():
        try:
            meta = json.loads(spec_file.read_text(encoding="utf-8"))
            if isinstance(meta, dict) and isinstance(meta.get("source"), str):
                spec_source = meta["source"].strip().lower()
        except (OSError, json.JSONDecodeError):
            spec_source = None

    has_npy = any(p.is_file() and p.stat().st_size > 0 for p in cal_dir.glob("*.npy"))
    has_top_imgs = any(
        p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS and p.stat().st_size > 0
        for p in cal_dir.iterdir()
    )

    if spec_source == "synthetic":
        return "synthetic" if (has_npy or has_top_imgs) else "none"

    if has_npy or has_top_imgs:
        return "uploaded"

    return "none"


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
    *,
    resize_strategy: str = "letterbox",
    interpolation: str = "bilinear",
    pad_value: int = 114,
    pad_position: str = "center",
    color_format: str = "rgb",
    normalization: dict | None = None,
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
    norm_preset, norm_mean, norm_std = resolve_normalization_params(normalization)
    spec_hash = compute_calibration_spec_hash(
        selected,
        target_h=target_h,
        target_w=target_w,
        dtype=dtype,
        fmt=fmt,
        max_samples=max_samples,
        seed=seed,
        layout=layout,
        resize_strategy=resize_strategy,
        interpolation=interpolation,
        pad_value=pad_value,
        pad_position=pad_position,
        color_format=color_format,
        normalization=normalization,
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
                    dataset[index] = preprocess_image(
                        im,
                        target_h=target_h,
                        target_w=target_w,
                        resize_strategy=resize_strategy,
                        interpolation=interpolation,
                        pad_value=pad_value,
                        pad_position=pad_position,
                        color_format=color_format,
                    )
            if hasattr(dataset, "flush"):
                dataset.flush()
            del dataset
        else:
            dataset = np.empty((sample_count, target_h, target_w, 3), dtype=np.uint8)
            for index, path in enumerate(selected):
                with Image.open(path) as im:
                    dataset[index] = preprocess_image(
                        im,
                        target_h=target_h,
                        target_w=target_w,
                        resize_strategy=resize_strategy,
                        interpolation=interpolation,
                        pad_value=pad_value,
                        pad_position=pad_position,
                        color_format=color_format,
                    )
            np.save(out_path, dataset)
    else:
        np_dtype = np.float16 if dtype == "float16" else np.float32
        use_nhwc = (layout == "NHWC") or (fmt == "individual_nhwc_float")
        expected_shape = (1, target_h, target_w, 3) if use_nhwc else (1, 3, target_h, target_w)
        for index, path in enumerate(selected):
            with Image.open(path) as im:
                arr = preprocess_image(
                    im,
                    target_h=target_h,
                    target_w=target_w,
                    resize_strategy=resize_strategy,
                    interpolation=interpolation,
                    pad_value=pad_value,
                    pad_position=pad_position,
                    color_format=color_format,
                )
            norm = apply_normalization(arr, normalization, color_format=color_format)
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
                    "source": "uploaded",
                    "spec_hash": spec_hash,
                    "sample_count": sample_count,
                    "target_h": target_h,
                    "target_w": target_w,
                    "dtype": dtype,
                    "fmt": fmt,
                    "layout": layout,
                    "preprocessing": {
                        "resize_strategy": str(resize_strategy).strip().lower(),
                        "interpolation": str(interpolation).strip().lower(),
                        "pad_value": int(pad_value),
                        "pad_position": str(pad_position).strip().lower(),
                        "color_format": str(color_format).strip().lower(),
                    },
                    "normalization": {
                        "preset": norm_preset,
                        "mean": norm_mean,
                        "std": norm_std,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass
    return sample_count


def generate_synthetic_calibration_dataset(
    output_dir: Path,
    shape: list[int] | tuple[int, ...],
    dtype: str = "float32",
    fmt: CalibrationFormat = "individual_nchw_float",
    num_samples: int = DEFAULT_SYNTHETIC_SAMPLES,
    seed: int = 42,
    layout: InputLayout = "NCHW",
    write_pngs: bool = False,
) -> int:
    """
    Deterministically synthesize calibration data matching the ONNX input tensor `shape` and `dtype`
    using `np.random.default_rng(seed)` when the user has not uploaded a calibration folder.

    - `qualcomm` & `nxp` (`individual_nchw_float` / `individual_nhwc_float`):
      writes `00000.npy` .. `{N-1:05d}.npy` in `[0.0, 1.0)` matching `[1, 3, H, W]` or `[1, H, W, 3]`
      (or general static `shape`) and `float32`/`float16`.
    - `hailo` (`stacked_nhwc_uint8`):
      writes stacked `data.npy` with shape `[N, H, W, 3]` and `uint8` values in `0..255`.
    - `deepx` (`write_pngs=True`):
      writes per-sample `.npy` tensors AND synthetic `(W, H)` `.png` images in `output_dir`
      so `dxcom`'s `default_loader` can consume them directly.
    - Writes `"source": "synthetic"` in `.calibration_spec.json`.
    """
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
        raise ValueError(f"num_samples must be a positive integer; got {num_samples!r}")
    eff_shape = resolve_effective_shape(shape)
    if (
        not isinstance(eff_shape, (list, tuple))
        or not eff_shape
        or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in eff_shape)
    ):
        raise ValueError(f"Expected static positive integer input shape (dynamic axis 0 allowed); got {shape!r}")

    dims = [int(d) for d in eff_shape]
    target_h: int | None = None
    target_w: int | None = None
    effective_layout: InputLayout = "NHWC" if layout == "NHWC" else "NCHW"

    if len(dims) == 4 and dims[0] == 1 and (dims[1] == 3 or dims[3] == 3):
        if dims[1] == 3 and dims[3] != 3:
            target_h, target_w, effective_layout = dims[2], dims[3], "NCHW"
        elif dims[3] == 3 and dims[1] != 3:
            target_h, target_w, effective_layout = dims[1], dims[2], "NHWC"
        else:
            target_h, target_w = (dims[1], dims[2]) if effective_layout == "NHWC" else (dims[2], dims[3])
    elif fmt in ("stacked_nhwc_uint8", "individual_nhwc_float") or write_pngs:
        h_val, w_val, inferred = extract_shape_hw_and_layout(dims)
        target_h, target_w = h_val, w_val
        effective_layout = "NHWC" if inferred == "NHWC" else "NCHW"

    if fmt == "stacked_nhwc_uint8":
        if dtype not in ("float32", "float16", "uint8"):
            raise ValueError(f"Unsupported input dtype for stacked_nhwc_uint8 calibration: {dtype!r}")
    else:
        if dtype not in ("float32", "float16"):
            raise ValueError(f"Expected float32 or float16 input dtype; got {dtype!r}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_npy in output_dir.glob("*.npy"):
        stale_npy.unlink()
    for stale_png in output_dir.glob("*.png"):
        stale_png.unlink()

    rng = np.random.default_rng(seed)

    if fmt == "stacked_nhwc_uint8":
        assert target_h is not None and target_w is not None
        out_path = output_dir / "data.npy"
        open_memmap = getattr(getattr(np, "lib", None), "format", None)
        if open_memmap is not None and hasattr(open_memmap, "open_memmap"):
            dataset = np.lib.format.open_memmap(
                str(out_path),
                mode="w+",
                dtype=np.uint8,
                shape=(num_samples, target_h, target_w, 3),
            )
            for index in range(num_samples):
                sample_u8 = rng.integers(0, 256, size=(target_h, target_w, 3), dtype=np.uint8)
                dataset[index] = sample_u8
                if write_pngs:
                    Image.fromarray(sample_u8, mode="RGB").save(output_dir / f"{index:05d}.png")
            if hasattr(dataset, "flush"):
                dataset.flush()
            del dataset
        else:
            dataset = rng.integers(0, 256, size=(num_samples, target_h, target_w, 3), dtype=np.uint8)
            np.save(out_path, dataset)
            if write_pngs:
                for index in range(num_samples):
                    Image.fromarray(dataset[index], mode="RGB").save(output_dir / f"{index:05d}.png")
    elif fmt in ("individual_nchw_float", "individual_nhwc_float"):
        np_dtype = np.float16 if dtype == "float16" else np.float32
        max_fp16_lt_one = np.nextafter(np.float16(1.0), np.float16(0.0))
        if target_h is not None and target_w is not None:
            use_nhwc = (effective_layout == "NHWC") or (fmt == "individual_nhwc_float")
            tensor_shape: tuple[int, ...] = (
                (1, target_h, target_w, 3) if use_nhwc else (1, 3, target_h, target_w)
            )
        else:
            use_nhwc = False
            tensor_shape = tuple(dims)

        for index in range(num_samples):
            sample_f32 = rng.random(tensor_shape, dtype=np.float32)
            if np_dtype == np.float16:
                tensor = np.minimum(sample_f32.astype(np.float16), max_fp16_lt_one)
            else:
                tensor = sample_f32
            np.save(output_dir / f"{index:05d}.npy", np.ascontiguousarray(tensor))
            if write_pngs:
                assert target_h is not None and target_w is not None
                hwc = sample_f32[0] if use_nhwc else np.transpose(sample_f32[0], (1, 2, 0))
                rgb_u8 = np.clip(np.round(hwc * 255.0), 0, 255).astype(np.uint8)
                Image.fromarray(rgb_u8, mode="RGB").save(output_dir / f"{index:05d}.png")
    else:
        raise ValueError(f"Unsupported calibration format: {fmt!r}")

    spec_file = output_dir / CALIBRATION_SPEC_FILENAME
    try:
        spec_file.write_text(
            json.dumps(
                {
                    "source": "synthetic",
                    "sample_count": num_samples,
                    "shape": dims,
                    "target_h": target_h,
                    "target_w": target_w,
                    "dtype": "uint8" if fmt == "stacked_nhwc_uint8" else dtype,
                    "model_dtype": dtype,
                    "fmt": fmt,
                    "layout": effective_layout,
                    "seed": int(seed),
                    "write_pngs": bool(write_pngs),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass

    return num_samples
