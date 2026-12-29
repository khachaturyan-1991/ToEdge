"""Calibration dataloader for NXP TFLite post-training quantization."""

import json
import math
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

_RESAMPLING = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}

_NORM_PRESETS: dict[str, tuple[list[float], list[float]] | None] = {
    "zero_one": ([0.0, 0.0, 0.0], [255.0, 255.0, 255.0]),
    "imagenet": ([123.675, 116.28, 103.53], [58.395, 57.12, 57.375]),
    "neg_one_one": ([127.5, 127.5, 127.5], [127.5, 127.5, 127.5]),
    "caffe": ([123.675, 116.28, 103.53], [1.0, 1.0, 1.0]),
    "clip": ([122.771, 116.746, 104.094], [68.501, 66.632, 70.323]),
    "none": None,
    "custom": None,
}


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        for prefix in (Path("/workspace/cmon"), Path("/cmon")):
            try:
                return ROOT / path.relative_to(prefix)
            except ValueError:
                continue
        return path
    return ROOT / path


def _read_calibration_spec_layout(cal_dir: Path | None) -> str | None:
    if cal_dir is None:
        return None
    spec_file = cal_dir / ".calibration_spec.json"
    if not spec_file.is_file():
        return None
    try:
        data = json.loads(spec_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(data, dict):
        raw = str(data.get("layout") or "").strip().upper()
        if raw in ("NCHW", "NHWC"):
            return raw
    return None


def _resolve_layout(config: dict, cal_dir: Path | None = None) -> str | None:
    spec_layout = _read_calibration_spec_layout(cal_dir)
    if spec_layout is not None:
        return spec_layout
    cal_cfg = config.get("calibration", {}) or {}
    cfg_layout = str(cal_cfg.get("layout") or "").strip().upper()
    if cfg_layout in ("NCHW", "NHWC"):
        return cfg_layout
    shape = cal_cfg.get("input_shape")
    if not shape and (config.get("model", {}) or {}).get("inputs"):
        shape = config["model"]["inputs"][0].get("shape")
    if isinstance(shape, (list, tuple)) and len(shape) == 4:
        if shape[1] == 3:
            return "NCHW"
        if shape[3] == 3:
            return "NHWC"
    return None


def _extract_input_size(config: dict, layout_override: str | None = None) -> tuple[int, int]:
    """Return (width, height) from config['input_size'] or ONNX input shape in config.yaml."""
    if config.get("input_size"):
        size = tuple(config["input_size"])
        return int(size[0]), int(size[1])

    shape = config.get("calibration", {}).get("input_shape")
    if not shape and config.get("model", {}).get("inputs"):
        shape = config["model"]["inputs"][0].get("shape")

    if isinstance(shape, (list, tuple)) and len(shape) == 4:
        if layout_override == "NHWC":
            return int(shape[2]), int(shape[1])
        if layout_override == "NCHW":
            return int(shape[3]), int(shape[2])
        if shape[1] == 3:
            # NCHW [1, 3, H, W] -> PIL (W, H)
            return int(shape[3]), int(shape[2])
        if shape[3] == 3:
            # NHWC [1, H, W, 3] -> PIL (W, H)
            return int(shape[2]), int(shape[1])

    return 224, 224


def _parse_rgb_float_triplet(value: object) -> list[float] | None:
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
    cfg = norm_cfg if isinstance(norm_cfg, dict) else {}
    raw_preset = cfg.get("preset")
    preset = str(raw_preset if raw_preset is not None else "zero_one").strip() or "zero_one"
    if preset == "none":
        return "none", None, None
    if preset == "custom":
        mean = _parse_rgb_float_triplet(cfg.get("mean"))
        std = _parse_rgb_float_triplet(cfg.get("std"))
        if mean is None or std is None or any(v <= 0.0 for v in std):
            raise ValueError("Invalid custom normalization mean/std in calibration.normalization.")
        return "custom", mean, std
    vals = _NORM_PRESETS.get(preset)
    if vals is None:
        raise ValueError(f"Unsupported normalization preset: {preset!r}")
    return preset, list(vals[0]), list(vals[1])


def _preprocess_image(
    image: Image.Image,
    target_w: int,
    target_h: int,
    prep_cfg: dict | None = None,
) -> tuple[np.ndarray, str]:
    """Preprocess a PIL image into `(target_h, target_w, 3)` uint8 matching `calibration.preprocessing`."""
    cfg = prep_cfg if isinstance(prep_cfg, dict) else {}
    strategy = str(cfg.get("resize_strategy") or "letterbox").strip().lower()
    interp_key = str(cfg.get("interpolation") or "bilinear").strip().lower()
    resample = _RESAMPLING.get(interp_key, Image.Resampling.BILINEAR)
    raw_pad = cfg.get("pad_value")
    pad_val = max(0, min(255, int(raw_pad) if raw_pad is not None else 114))
    pad_pos = str(cfg.get("pad_position") or "center").strip().lower()
    color_fmt = str(cfg.get("color_format") or "rgb").strip().lower()

    rgb_image = image.convert("RGB")
    width, height = rgb_image.size

    if strategy == "center_crop":
        scale = max(target_w / width, target_h / height)
        resized_width = max(target_w, round(width * scale))
        resized_height = max(target_h, round(height * scale))
        resized = rgb_image.resize((resized_width, resized_height), resample)
        left = max(0, (resized_width - target_w) // 2)
        top = max(0, (resized_height - target_h) // 2)
        arr = np.asarray(resized.crop((left, top, left + target_w, top + target_h)), dtype=np.uint8)
    elif strategy == "stretch":
        arr = np.asarray(rgb_image.resize((target_w, target_h), resample), dtype=np.uint8)
    else:  # "letterbox"
        scale = min(target_w / width, target_h / height)
        resized_width = min(max(1, round(width * scale)), target_w)
        resized_height = min(max(1, round(height * scale)), target_h)
        resized = rgb_image.resize((resized_width, resized_height), resample)
        canvas = Image.new("RGB", (target_w, target_h), color=(pad_val, pad_val, pad_val))
        if pad_pos == "top_left":
            paste_x, paste_y = 0, 0
        else:
            dx = (target_w - resized_width) / 2
            dy = (target_h - resized_height) / 2
            paste_x, paste_y = round(dx - 0.1), round(dy - 0.1)
        canvas.paste(resized, (paste_x, paste_y))
        arr = np.asarray(canvas, dtype=np.uint8)

    if color_fmt == "bgr":
        return np.ascontiguousarray(arr[..., ::-1]), "bgr"
    return np.ascontiguousarray(arr), "rgb"


def _apply_normalization(
    arr: np.ndarray,
    norm_cfg: dict | None = None,
    *,
    color_format: str = "rgb",
) -> np.ndarray:
    preset, mean, std = _resolve_normalization_params(norm_cfg)
    arr_f = np.asarray(arr, dtype=np.float32)
    if preset == "none" or mean is None or std is None:
        return np.ascontiguousarray(arr_f, dtype=np.float32)
    if color_format == "bgr":
        mean = list(reversed(mean))
        std = list(reversed(std))
    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray((arr_f - mean_arr) / std_arr, dtype=np.float32)


def create_representative_dataset(
    config: dict,
) -> Callable[[], Iterator[list[np.ndarray]]]:
    """
    Return a zero-argument generator yielding NHWC float32 `[1, H, W, 3]` calibration samples for TFLite.
    Prefers pre-prepared `.npy` tensors in `calibration/` when available, falling back to preprocessed raw images.
    """
    cal_cfg = config.get("calibration", {}) or {}
    raw_dir = (
        config.get("calibration_images")
        or cal_cfg.get("directory")
        or "calibration/"
    )
    cal_dir = resolve_path(raw_dir)
    images_subdir = cal_dir / "images"
    images_dir = images_subdir if images_subdir.is_dir() else cal_dir

    source_layout = _resolve_layout(config, cal_dir)
    input_size = _extract_input_size(config, layout_override=source_layout)  # (width, height)
    target_w, target_h = input_size
    raw_num = cal_cfg.get("num_samples") if isinstance(cal_cfg, dict) else None
    if raw_num is None:
        raw_num = config.get("max_calibration_samples", 100)
    max_samples = max(1, int(raw_num))
    prep_cfg = cal_cfg.get("preprocessing") if isinstance(cal_cfg, dict) else None
    norm_cfg = cal_cfg.get("normalization") if isinstance(cal_cfg, dict) else None

    all_npy_paths: list[Path] = []
    if cal_dir.is_dir():
        all_npy_paths = sorted(cal_dir.glob("*.npy"))
    npy_paths = all_npy_paths[:max_samples]

    all_image_paths: list[Path] = []
    if images_dir.is_dir():
        all_image_paths = sorted(
            p for p in images_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTS
        )
    image_paths = all_image_paths[:max_samples]

    if not npy_paths and not image_paths:
        raise ValueError(f"No calibration images or .npy tensors found in: {cal_dir}")

    available_count = len(all_npy_paths) if npy_paths else len(all_image_paths)
    selected_count = len(npy_paths) if npy_paths else len(image_paths)
    if selected_count < max_samples:
        print(
            f"NXP calibration: using {selected_count} of {max_samples} requested samples "
            f"({available_count} available).",
            flush=True,
        )

    def representative_dataset() -> Iterator[list[np.ndarray]]:
        if npy_paths:
            color_fmt = str((prep_cfg or {}).get("color_format") or "rgb").strip().lower() if isinstance(prep_cfg, dict) else "rgb"
            for npy_path in npy_paths:
                raw_arr = np.load(npy_path)
                is_uint8 = raw_arr.dtype == np.uint8
                arr = raw_arr.astype(np.float32)
                eff_layout = source_layout
                if eff_layout is None and arr.ndim == 4:
                    if arr.shape[1] == 3:
                        eff_layout = "NCHW"
                    elif arr.shape[3] == 3:
                        eff_layout = "NHWC"
                if arr.ndim == 4 and eff_layout == "NCHW":
                    arr = np.transpose(arr, (0, 2, 3, 1))
                if arr.shape != (1, target_h, target_w, 3):
                    raise ValueError(
                        f"NXP calibration tensor {npy_path.name} has shape {arr.shape}; "
                        f"expected (1, {target_h}, {target_w}, 3)"
                    )
                if is_uint8:
                    arr = _apply_normalization(arr[0], norm_cfg, color_format=color_fmt)[None]
                yield [np.ascontiguousarray(arr, dtype=np.float32)]
        else:
            for img_path in image_paths:
                with Image.open(img_path) as img:
                    prepped, color_fmt = _preprocess_image(img, target_w, target_h, prep_cfg)
                    arr = _apply_normalization(prepped, norm_cfg, color_format=color_fmt)
                    sample = np.ascontiguousarray(np.expand_dims(arr, axis=0))
                    yield [sample]

    return representative_dataset
