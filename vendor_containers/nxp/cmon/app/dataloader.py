"""Calibration dataloader for NXP TFLite post-training quantization."""

from pathlib import Path
from typing import Callable, Iterator

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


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


def _extract_input_size(config: dict) -> tuple[int, int]:
    """Return (width, height) from config['input_size'] or ONNX input shape in config.yaml."""
    if config.get("input_size"):
        size = tuple(config["input_size"])
        return int(size[0]), int(size[1])

    shape = config.get("calibration", {}).get("input_shape")
    if not shape and config.get("model", {}).get("inputs"):
        shape = config["model"]["inputs"][0].get("shape")

    if isinstance(shape, (list, tuple)) and len(shape) == 4:
        if shape[1] == 3:
            # NCHW [1, 3, H, W] -> PIL (W, H)
            return int(shape[3]), int(shape[2])
        if shape[3] == 3:
            # NHWC [1, H, W, 3] -> PIL (W, H)
            return int(shape[2]), int(shape[1])

    return 224, 224


def create_representative_dataset(
    config: dict,
) -> Callable[[], Iterator[list[np.ndarray]]]:
    """Return a zero-argument generator yielding calibration samples for TFLite."""
    raw_dir = (
        config.get("calibration_images")
        or config.get("calibration", {}).get("directory")
        or "calibration/"
    )
    cal_dir = resolve_path(raw_dir)
    images_subdir = cal_dir / "images"
    images_dir = images_subdir if images_subdir.is_dir() else cal_dir

    input_size = _extract_input_size(config)  # (width, height)
    max_samples = int(config.get("max_calibration_samples", 100))

    image_paths: list[Path] = []
    if images_dir.is_dir():
        image_paths = sorted(
            p for p in images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTS
        )[:max_samples]

    npy_paths: list[Path] = []
    if not image_paths and cal_dir.is_dir():
        npy_paths = sorted(cal_dir.glob("*.npy"))[:max_samples]

    if not image_paths and not npy_paths:
        raise ValueError(f"No calibration images or .npy tensors found in: {cal_dir}")

    def representative_dataset() -> Iterator[list[np.ndarray]]:
        if image_paths:
            for img_path in image_paths:
                with Image.open(img_path) as img:
                    resized = img.convert("RGB").resize(input_size, Image.Resampling.BILINEAR)
                    arr = np.asarray(resized, dtype=np.float32) / 255.0
                    sample = np.expand_dims(arr, axis=0)
                    yield [sample]
        else:
            for npy_path in npy_paths:
                arr = np.load(npy_path).astype(np.float32)
                if arr.ndim == 4 and arr.shape[1] == 3 and arr.shape[3] != 3:
                    arr = np.transpose(arr, (0, 2, 3, 1))
                yield [np.ascontiguousarray(arr)]

    return representative_dataset
