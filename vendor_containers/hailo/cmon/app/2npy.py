#!/usr/bin/env python3
"""Compress calibration PNG/JPG/JPEG images into a single NHWC uint8 data.npy file for Hailo DFC."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parent.parent
ALLOWED_EXTS = {".png", ".jpg", ".jpeg"}


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        for prefix in (Path("/workspace/cmon"), Path("/cmon")):
            try:
                return ROOT / path.relative_to(prefix)
            except ValueError:
                pass
        return path
    return ROOT / path


def _inspect_model_hw(model_path: Path) -> tuple[int, int]:
    """Return (target_height, target_width) from the ONNX model's single runtime input."""
    model = onnx.load(str(model_path), load_external_data=False)
    initializers = {t.name for t in model.graph.initializer}
    initializers.update(t.values.name for t in model.graph.sparse_initializer)
    runtime_inputs = [v for v in model.graph.input if v.name not in initializers]
    if len(runtime_inputs) != 1 or not runtime_inputs[0].type.HasField("tensor_type"):
        raise ValueError("Expected exactly one tensor ONNX input")
    tensor = runtime_inputs[0].type.tensor_type
    shape = [
        dim.dim_value if dim.WhichOneof("value") == "dim_value" else None
        for dim in tensor.shape.dim
    ]
    return _shape_to_hw(shape)


def _shape_to_hw(shape: list | tuple | None) -> tuple[int, int]:
    """Extract (target_height, target_width) from NCHW [1, 3, H, W] or NHWC [1, H, W, 3] (dynamic axis 0 allowed)."""
    if not isinstance(shape, (list, tuple)) or len(shape) != 4:
        raise ValueError(f"Expected static 4D input shape [1, 3, H, W] or [1, H, W, 3]; got {shape}")
    dims = list(shape)
    if dims[0] is None or isinstance(dims[0], str):
        dims[0] = 1
    if (
        dims[0] != 1
        or not all(type(x) is int and x > 0 for x in dims)
    ):
        raise ValueError(f"Expected static 4D input shape [1, 3, H, W] or [1, H, W, 3]; got {shape}")
    if dims[1] == 3:
        return int(dims[2]), int(dims[3])
    if dims[3] == 3:
        return int(dims[1]), int(dims[2])
    raise ValueError(f"Expected 3-channel RGB input shape; got {shape}")


def letterbox_rgb(
    image: Image.Image,
    size: tuple[int, int] = (640, 640),
    fill_value: int = 114,
) -> np.ndarray:
    target_width, target_height = size

    image = image.convert("RGB")
    width, height = image.size

    scale = min(target_width / width, target_height / height)
    resized_width = min(max(1, round(width * scale)), target_width)
    resized_height = min(max(1, round(height * scale)), target_height)

    image = image.resize(
        (resized_width, resized_height),
        Image.Resampling.BILINEAR,
    )

    canvas = Image.new(
        "RGB",
        (target_width, target_height),
        color=(fill_value, fill_value, fill_value),
    )

    offset_x = (target_width - resized_width) // 2
    offset_y = (target_height - resized_height) // 2
    canvas.paste(image, (offset_x, offset_y))

    return np.asarray(canvas, dtype=np.uint8)


def create_calibration_npy(
    image_directory: str | Path | list[str | Path],
    output_path: str | Path = "data.npy",
    count: int = 1024,
    seed: int = 42,
    size: tuple[int, int] = (640, 640),
) -> Path:
    if isinstance(image_directory, (str, Path)):
        image_directory = [image_directory]
    output_path = Path(output_path)
    target_width, target_height = size

    image_paths = sorted(
        path
        for directory in image_directory
        for path in Path(directory).rglob("*")
        if path.is_file() and path.suffix.lower() in ALLOWED_EXTS
    )

    if not image_paths:
        raise ValueError(f"No PNG/JPG/JPEG images found in {image_directory}.")

    actual_count = min(len(image_paths), count)
    rng = np.random.default_rng(seed)
    selected_indices = sorted(
        rng.choice(
            len(image_paths),
            size=actual_count,
            replace=False,
        ).tolist()
    )

    dataset = np.empty((actual_count, target_height, target_width, 3), dtype=np.uint8)

    for index, image_index in enumerate(selected_indices):
        image_path = image_paths[image_index]

        try:
            with Image.open(image_path) as image:
                dataset[index] = letterbox_rgb(image, size=(target_width, target_height))
        except Exception as exc:
            raise RuntimeError(f"Failed to process {image_path}") from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, dataset)

    print(f"Saved: {output_path}")
    print(f"Shape: {dataset.shape}")
    print(f"Dtype: {dataset.dtype}")

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config path")
    parser.add_argument("--model", type=Path, default=None, help="Optional ONNX model path")
    parser.add_argument("--images", type=Path, default=None, help="Directory with calibration images")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to write data.npy")
    parser.add_argument("--output", type=Path, default=None, help="Explicit output .npy file path")
    parser.add_argument("--samples", "--count", dest="samples", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing .npy files in output-dir")
    args = parser.parse_args()

    if args.samples < 1:
        parser.error("--samples must be positive")

    cfg = {}
    if args.config is not None:
        cfg_path = resolve_path(args.config)
        if cfg_path.is_file():
            with cfg_path.open(encoding="utf-8") as stream:
                cfg = yaml.safe_load(stream) or {}

    cal_cfg = cfg.get("calibration", {}) or {}
    model_cfg = cfg.get("model", {}) or {}
    inputs_cfg = cfg.get("inputs", {}) or {}
    parser_cfg = cfg.get("parser", {}) or {}

    output_dir = resolve_path(args.output_dir or cal_cfg.get("directory") or "calibration")
    images_dir = resolve_path(args.images or (output_dir / "images"))
    output_file = resolve_path(args.output) if args.output else (output_dir / "data.npy")

    if not images_dir.is_dir():
        parser.error(f"Calibration image directory not found: {images_dir}")

    target_hw: tuple[int, int] | None = None
    model_arg = args.model or model_cfg.get("path") or inputs_cfg.get("onnx")
    if model_arg:
        model_path = resolve_path(model_arg)
        if model_path.is_file():
            target_hw = _inspect_model_hw(model_path)

    if target_hw is None:
        shape = cal_cfg.get("input_shape")
        if not shape and model_cfg.get("inputs"):
            shape = model_cfg["inputs"][0].get("shape")
        if not shape and parser_cfg.get("net_input_shapes"):
            first_shape = next(iter(parser_cfg["net_input_shapes"].values()), None)
            shape = first_shape
        try:
            target_hw = _shape_to_hw(shape)
        except ValueError as exc:
            parser.error(str(exc))

    target_height, target_width = target_hw

    if args.overwrite and output_dir.is_dir():
        for existing in output_dir.glob("*.npy"):
            existing.unlink()

    create_calibration_npy(
        image_directory=images_dir,
        output_path=output_file,
        count=args.samples,
        seed=args.seed,
        size=(target_width, target_height),
    )


if __name__ == "__main__":
    main()
