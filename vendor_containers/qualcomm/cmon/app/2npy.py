#!/usr/bin/env python3
"""Convert calibration PNG/JPEG images to NCHW .npy input tensors."""

import argparse
import random
import struct
import zlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto
import yaml

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

try:
    from PIL import Image  # type: ignore
except ImportError:
    Image = None

ROOT = Path(__file__).resolve().parent.parent


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _decode_png_numpy(path: Path) -> np.ndarray:
    """Decode an 8-bit PNG file into an (H, W, 3) RGB uint8 array using stdlib + numpy."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a valid PNG file: {path}")
    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    plte = None
    idat_chunks: list[bytes] = []
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        chunk_type = data[pos + 4 : pos + 8]
        chunk_data = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, _, _, interlace = struct.unpack(">IIBBBBB", chunk_data)
        elif chunk_type == b"PLTE":
            plte = np.frombuffer(chunk_data, dtype=np.uint8).reshape(-1, 3)
        elif chunk_type == b"IDAT":
            idat_chunks.append(chunk_data)
        elif chunk_type == b"IEND":
            break
    if bit_depth != 8 or interlace != 0:
        raise ValueError(f"Unsupported PNG format (bit_depth={bit_depth}, interlace={interlace}) in {path}")
    channels_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if color_type not in channels_map:
        raise ValueError(f"Unsupported PNG color_type={color_type} in {path}")
    bpp = channels_map[color_type]
    stride = width * bpp
    raw = zlib.decompress(b"".join(idat_chunks))
    expected = height * (1 + stride)
    if len(raw) < expected:
        raise ValueError(f"Truncated PNG data in {path}")
    out = np.zeros((height, stride), dtype=np.uint8)
    offset = 0
    for y in range(height):
        ftype = raw[offset]
        scan = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=offset + 1).copy()
        offset += 1 + stride
        if ftype == 0:
            out[y] = scan
        elif ftype == 1:
            for x in range(bpp, stride):
                scan[x] = (int(scan[x]) + int(scan[x - bpp])) & 0xFF
            out[y] = scan
        elif ftype == 2:
            if y > 0:
                scan = ((scan.astype(np.int16) + out[y - 1].astype(np.int16)) & 0xFF).astype(np.uint8)
            out[y] = scan
        elif ftype == 3:
            up = out[y - 1] if y > 0 else np.zeros(stride, dtype=np.uint8)
            for x in range(stride):
                left = int(scan[x - bpp]) if x >= bpp else 0
                scan[x] = (int(scan[x]) + ((left + int(up[x])) >> 1)) & 0xFF
            out[y] = scan
        elif ftype == 4:
            up = out[y - 1] if y > 0 else np.zeros(stride, dtype=np.uint8)
            for x in range(stride):
                a = int(scan[x - bpp]) if x >= bpp else 0
                b = int(up[x])
                c = int(up[x - bpp]) if (y > 0 and x >= bpp) else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                scan[x] = (int(scan[x]) + pr) & 0xFF
            out[y] = scan
        else:
            raise ValueError(f"Unknown PNG filter {ftype} in {path}")
    pixels = out.reshape(height, width, bpp)
    if color_type == 2:
        return pixels
    if color_type == 6:
        return pixels[:, :, :3]
    if color_type == 0:
        return np.repeat(pixels, 3, axis=2)
    if color_type == 4:
        return np.repeat(pixels[:, :, :1], 3, axis=2)
    if color_type == 3:
        if plte is None:
            raise ValueError(f"Missing PLTE chunk in indexed PNG {path}")
        return plte[pixels[:, :, 0]]
    raise ValueError(f"Unsupported PNG color_type={color_type}")


def _resize_bilinear_numpy(img: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    """Bilinear resize matching OpenCV/PIL coordinates for (H, W, 3) uint8 array."""
    h, w = img.shape[:2]
    if (w, h) == (new_w, new_h):
        return img.copy()
    y = (np.arange(new_h, dtype=np.float32) + 0.5) * (h / new_h) - 0.5
    x = (np.arange(new_w, dtype=np.float32) + 0.5) * (w / new_w) - 0.5
    y = np.clip(y, 0, h - 1)
    x = np.clip(x, 0, w - 1)
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (y - y0)[:, None, None]
    wx = (x - x0)[None, :, None]
    top = img[y0][:, x0] * (1.0 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1.0 - wx) + img[y1][:, x1] * wx
    return np.clip( np.round(top * (1.0 - wy) + bot * wy), 0, 255).astype(np.uint8)


def _load_and_letterbox(path: Path, target_w: int, target_h: int) -> np.ndarray:
    """Read image and letterbox-resize to (target_h, target_w, 3) RGB uint8."""
    if cv2 is not None:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read {path}")
        h, w = image.shape[:2]
        ratio = min(target_w / w, target_h / h)
        resized_w = min(round(w * ratio), target_w)
        resized_h = min(round(h * ratio), target_h)
        image = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        dx, dy = (target_w - resized_w) / 2, (target_h - resized_h) / 2
        image = cv2.copyMakeBorder(
            image,
            round(dy - 0.1),
            round(dy + 0.1),
            round(dx - 0.1),
            round(dx + 0.1),
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if Image is not None:
        with Image.open(path) as im:
            rgb_im = im.convert("RGB")
            w, h = rgb_im.size
            ratio = min(target_w / w, target_h / h)
            resized_w = min(round(w * ratio), target_w)
            resized_h = min(round(h * ratio), target_h)
            resized = rgb_im.resize((resized_w, resized_h), Image.Resampling.BILINEAR)
            dx, dy = (target_w - resized_w) / 2, (target_h - resized_h) / 2
            canvas = Image.new("RGB", (target_w, target_h), (114, 114, 114))
            canvas.paste(resized, (round(dx - 0.1), round(dy - 0.1)))
            return np.asarray(canvas, dtype=np.uint8)

    rgb = _decode_png_numpy(path)
    h, w = rgb.shape[:2]
    ratio = min(target_w / w, target_h / h)
    resized_w = min(round(w * ratio), target_w)
    resized_h = min(round(h * ratio), target_h)
    resized = _resize_bilinear_numpy(rgb, resized_w, resized_h)
    dx, dy = (target_w - resized_w) / 2, (target_h - resized_h) / 2
    top = round(dy - 0.1)
    left = round(dx - 0.1)
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    canvas[top : top + resized_h, left : left + resized_w] = resized
    return canvas


def _inspect_model_shape_dtype(model_path: Path) -> tuple[list[int], str]:
    model = onnx.load(str(model_path), load_external_data=False)
    initializers = {t.name for t in model.graph.initializer}
    initializers.update(t.values.name for t in model.graph.sparse_initializer)
    runtime_inputs = [v for v in model.graph.input if v.name not in initializers]
    if len(runtime_inputs) != 1 or not runtime_inputs[0].type.HasField("tensor_type"):
        raise ValueError("Expected exactly one tensor ONNX input")
    tensor = runtime_inputs[0].type.tensor_type
    dtype = TensorProto.DataType.Name(tensor.elem_type).lower()
    dtype = {"float": "float32", "double": "float64", "bool": "bool"}.get(dtype, dtype)
    if dtype not in ("float32", "float16"):
        raise ValueError(f"Expected float32 or float16 ONNX input; got {dtype}")
    shape = [
        dim.dim_value if dim.WhichOneof("value") == "dim_value" else None
        for dim in tensor.shape.dim
    ]
    if shape and shape[0] is None:
        shape[0] = 1
    return shape, dtype


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config path")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--images", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Replace .npy files in output-dir")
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

    output_dir = resolve_path(args.output_dir or cal_cfg.get("directory") or "calibration")
    images_dir = resolve_path(args.images or (output_dir / "images"))

    if not images_dir.is_dir():
        parser.error(f"Calibration image directory not found: {images_dir}")

    shape = cal_cfg.get("input_shape")
    dtype = cal_cfg.get("dtype", "float32")
    model_arg = args.model or model_cfg.get("path")
    if model_arg:
        model_path = resolve_path(model_arg)
        if model_path.is_file():
            shape, dtype = _inspect_model_shape_dtype(model_path)

    if (
        not isinstance(shape, list)
        or len(shape) != 4
        or shape[0] != 1
        or (shape[1] != 3 and shape[3] != 3)
        or not all(type(x) is int and x > 0 for x in shape)
    ):
        parser.error(f"Expected static 4D RGB [1, 3, H, W] or [1, H, W, 3] input; got {shape}")
    if dtype not in ("float32", "float16"):
        parser.error(f"Expected float32 or float16 dtype; got {dtype}")

    is_nhwc = (shape[3] == 3 and shape[1] != 3)
    if is_nhwc:
        _, target_h, target_w, _ = shape
    else:
        _, _, target_h, target_w = shape
    np_dtype = np.float16 if dtype == "float16" else np.float32

    images = sorted(
        p
        for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not images:
        parser.error(f"No PNG/JPEG images found under {images_dir}")
    selected = sorted(random.Random(args.seed).sample(images, min(len(images), args.samples)))

    output_dir.mkdir(parents=True, exist_ok=True)
    existing = list(output_dir.glob("*.npy"))
    if existing and not args.overwrite:
        parser.error(f"Calibration tensors already exist in {output_dir}; use --overwrite")
    if args.overwrite:
        for path in existing:
            path.unlink()

    for index, path in enumerate(selected):
        rgb = _load_and_letterbox(path, target_w, target_h)
        norm = rgb.astype(np.float32) / 255.0
        if is_nhwc:
            tensor = np.ascontiguousarray(norm[None]).astype(np_dtype)
        else:
            tensor = np.ascontiguousarray(norm.transpose(2, 0, 1)[None]).astype(np_dtype)
        if tensor.shape != tuple(shape):
            raise ValueError(f"Unexpected tensor shape for {path}: {tensor.shape}")
        np.save(output_dir / f"{index:05d}.npy", tensor)

    print(f"Saved {len(selected)} calibration tensors to {output_dir}")


if __name__ == "__main__":
    main()
