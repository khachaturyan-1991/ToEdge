#!/usr/bin/env python3
"""DEEPX (dx-com / DXNN) ONNX -> .dxnn conversion entrypoint."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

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


def _extract_input_spec(cfg: dict, model_path: Path) -> tuple[str, list[int], int, int]:
    """
    Determine `(input_name, shape_4d_batch1, height, width)` from `cfg['model']['inputs']`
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
            "DEEPX dx-com requires a single 4D static-shape input tensor (e.g. [1, 3, H, W])."
        )
    if shape[0] != 1:
        raise ValueError(
            f"DEEPX dx-com requires batch size 1 during compilation; got shape {shape}."
        )
    if shape[1] == 3 and shape[3] != 3:
        height, width = int(shape[2]), int(shape[3])
    elif shape[3] == 3 and shape[1] != 3:
        height, width = int(shape[1]), int(shape[2])
    elif shape[1] == 3 and shape[3] == 3:
        height, width = int(shape[2]), int(shape[3])
    else:
        raise ValueError(
            f"DEEPX dx-com image calibration requires a 3-channel RGB input ([1, 3, H, W] or [1, H, W, 3]); got {shape}."
        )

    return name, shape, height, width


def _prepare_pixels(image: Image.Image, width: int, height: int, prep: dict) -> Image.Image:
    """Match the host preview. The standalone worker has no host app imports."""
    rgb = image.convert("RGB")
    strategy = str(prep.get("resize_strategy", "letterbox")).strip().lower()
    mode = str(prep.get("interpolation", "bilinear")).strip().upper()
    resample = Image.Resampling[mode]
    if strategy == "stretch":
        result = rgb.resize((width, height), resample)
    elif strategy in ("center_crop", "letterbox"):
        crop = strategy == "center_crop"
        scale = (max if crop else min)(width / rgb.width, height / rgb.height)
        w, h = max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))
        resized = rgb.resize((w, h), resample)
        if crop:
            x, y = (w - width) // 2, (h - height) // 2
            result = resized.crop((x, y, x + width, y + height))
        else:
            result = Image.new("RGB", (width, height), (int(prep.get("pad_value", 114)),) * 3)
            offset = (0, 0) if prep.get("pad_position") == "top_left" else ((width - w) // 2, (height - h) // 2)
            result.paste(resized, offset)
    else:
        raise ValueError(f"Unsupported resize strategy: {strategy}")
    # dxcom decodes PNG as BGR then converts to RGB. Encode the desired tensor order.
    if str(prep.get("color_format", "rgb")).strip().lower() == "bgr":
        return Image.merge("RGB", result.split()[::-1])
    return result


def _prepare_calibration_images(cal_dir: Path, out_dir: Path, height: int, width: int, prep: dict | None = None) -> tuple[Path, int]:
    """
    Return `(dataset_dir, image_count)` containing preprocessed `(width, height)` `.png` files for dx-com.
    Prefers raw images in `calibration/images/` (or `calibration/`), falling back to unnormalized `uint8` `calibration/*.npy` tensors.
    """
    synth_dir = out_dir / ".dx_calib_images"
    if synth_dir.is_dir():
        shutil.rmtree(synth_dir)

    images_dir = cal_dir / "images"
    source_imgs: list[Path] = []
    if images_dir.is_dir():
        source_imgs = sorted(
            p for p in images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    if not source_imgs and cal_dir.is_dir():
        source_imgs = sorted(
            p for p in cal_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    if source_imgs:
        synth_dir.mkdir(parents=True, exist_ok=True)
        for idx, img_path in enumerate(source_imgs):
            with Image.open(img_path) as im:
                prepared = _prepare_pixels(im, width, height, prep or {})
                prepared.save(synth_dir / f"{idx:05d}.png")
        return synth_dir, len(source_imgs)

    npy_files = sorted(cal_dir.glob("*.npy")) if cal_dir.is_dir() else []
    if npy_files:
        synth_dir.mkdir(parents=True, exist_ok=True)
        written = 0
        for npy_path in npy_files:
            arr = np.load(str(npy_path))
            if arr.ndim == 4 and arr.shape[0] >= 1:
                samples = [arr[i] for i in range(arr.shape[0])]
            elif arr.ndim == 3:
                samples = [arr]
            else:
                continue
            for sample in samples:
                # Convert NCHW (3, H, W) -> HWC (H, W, 3)
                if sample.ndim == 3 and sample.shape[0] == 3 and sample.shape[2] != 3:
                    sample = np.transpose(sample, (1, 2, 0))
                uint8_img = sample if sample.dtype == np.uint8 else np.clip(np.round(sample), 0, 255).astype(np.uint8)
                img = _prepare_pixels(Image.fromarray(uint8_img), width, height, {})
                img.save(synth_dir / f"{written:05d}.png")
                written += 1
        if written > 0:
            return synth_dir, written

    raise FileNotFoundError(
        f"No calibration images found in {images_dir} (or .npy tensors in {cal_dir}). "
        "Upload a calibration image folder in the UI before exporting."
    )


_NORMALIZATION_PRESETS: dict[str, tuple[list[float], list[float]] | None] = {
    "zero_one": ([0.0, 0.0, 0.0], [255.0, 255.0, 255.0]),
    "imagenet": ([123.675, 116.28, 103.53], [58.395, 57.12, 57.375]),
    "neg_one_one": ([127.5, 127.5, 127.5], [127.5, 127.5, 127.5]),
    "caffe": ([123.675, 116.28, 103.53], [1.0, 1.0, 1.0]),
    "clip": ([122.771, 116.746, 104.094], [68.501, 66.632, 70.323]),
    "none": None,
    "custom": None,
}


def _parse_rgb_triplet(value: object, name: str) -> list[float]:
    if isinstance(value, str):
        s = value.strip()
        items: list[object] = json.loads(s) if s.startswith("[") else [p.strip() for p in s.split(",")]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        raise ValueError(f"DEEPX normalization '{name}' must be a 3-element list of numbers.")
    if not isinstance(items, list) or len(items) != 3:
        raise ValueError(f"DEEPX normalization '{name}' must contain exactly 3 values.")
    out: list[float] = []
    for item in items:
        if isinstance(item, bool) or item is None:
            raise ValueError(f"DEEPX normalization '{name}' contains an invalid value: {item!r}.")
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError(f"DEEPX normalization '{name}' values must be finite.")
        out.append(fval)
    return out


def _resolve_normalization(
    norm_cfg: dict | None,
) -> tuple[str, list[float] | None, list[float] | None]:
    cfg = norm_cfg or {}
    if not isinstance(cfg, dict):
        raise ValueError("calibration.normalization must be a YAML mapping (dict).")
    raw_preset = cfg.get("preset")
    preset = str(raw_preset if raw_preset is not None else "zero_one").strip() or "zero_one"
    if preset not in _NORMALIZATION_PRESETS:
        raise ValueError(f"Unsupported DEEPX normalization preset '{preset}'.")
    if preset == "none":
        return "none", None, None
    if preset == "custom":
        mean = _parse_rgb_triplet(cfg.get("mean"), "mean")
        std = _parse_rgb_triplet(cfg.get("std"), "std")
        if any(v <= 0.0 for v in std):
            raise ValueError("DEEPX custom normalization 'std' values must all be > 0.")
        return "custom", mean, std
    vals = _NORMALIZATION_PRESETS[preset]
    assert vals is not None
    return preset, list(vals[0]), list(vals[1])


def _resolve_ppu_config(ppu_cfg: dict | None) -> dict | None:
    """Resolve and validate optional `ppu` block into dx_com `PPUConfig` JSON format."""
    if not isinstance(ppu_cfg, dict) or not bool(ppu_cfg.get("enabled")):
        return None

    raw_type = ppu_cfg.get("type", 1)
    if isinstance(raw_type, bool):
        raise ValueError("DEEPX 'ppu.type' must be an integer (0, 1, or 2).")
    ppu_type = int(raw_type)
    if ppu_type not in (0, 1, 2):
        raise ValueError(f"Unsupported DEEPX 'ppu.type' {ppu_type!r} (expected 0, 1, or 2).")

    raw_nc = ppu_cfg.get("num_classes", 80)
    if isinstance(raw_nc, bool):
        raise ValueError("DEEPX 'ppu.num_classes' must be an integer >= 1.")
    num_classes = int(raw_nc)
    if num_classes < 1:
        raise ValueError(f"DEEPX 'ppu.num_classes' must be >= 1; got {num_classes}.")

    raw_conf = ppu_cfg.get("conf_thres", 0.25)
    if isinstance(raw_conf, bool):
        raise ValueError("DEEPX 'ppu.conf_thres' must be a finite number in [0.0, 1.0].")
    conf_thres = float(raw_conf)
    if not math.isfinite(conf_thres) or not (0.0 <= conf_thres <= 1.0):
        raise ValueError(f"DEEPX 'ppu.conf_thres' must be between 0.0 and 1.0; got {conf_thres}.")

    raw_act = ppu_cfg.get("activation", "Sigmoid")
    activation = str(raw_act if raw_act is not None else "None").strip() or "None"
    if activation not in ("Sigmoid", "Linear", "None"):
        raise ValueError(
            f"Unsupported DEEPX 'ppu.activation' {activation!r} (expected Sigmoid, Linear, or None)."
        )

    raw_topk = ppu_cfg.get("topk", 100)
    if isinstance(raw_topk, bool):
        raise ValueError("DEEPX 'ppu.topk' must be an integer >= 1.")
    topk = int(raw_topk)
    if topk < 1:
        raise ValueError(f"DEEPX 'ppu.topk' must be >= 1; got {topk}.")

    raw_layer = ppu_cfg.get("layer")
    if isinstance(raw_layer, str):
        s = raw_layer.strip()
        if not s:
            raise ValueError("DEEPX 'ppu.layer' is required when PPU is enabled.")
        if s.startswith(("{", "[")):
            layer_obj = json.loads(s)
        else:
            layer_path = resolve_path(s)
            if layer_path.suffix.lower() != ".json":
                raise ValueError(f"DEEPX 'ppu.layer' must be a .json file (got '{layer_path.name}').")
            if not layer_path.is_file():
                raise FileNotFoundError(f"DEEPX 'ppu.layer' JSON file not found: {layer_path}")
            content = layer_path.read_text(encoding="utf-8")
            if not content.strip():
                raise ValueError(f"DEEPX 'ppu.layer' JSON file is empty: {layer_path}")
            try:
                layer_obj = json.loads(content)
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"Invalid JSON in DEEPX 'ppu.layer' file '{layer_path}': {exc}") from exc
    else:
        layer_obj = raw_layer
    if not layer_obj:
        raise ValueError("DEEPX 'ppu.layer' is required when PPU is enabled.")
    if ppu_type in (1, 2):
        if not isinstance(layer_obj, list) or any(
            not isinstance(h, dict) or "cls_conf" not in h or "bbox" not in h for h in layer_obj
        ):
            raise ValueError(
                "DEEPX 'ppu.layer' for types 1/2 must be a list of dicts with 'cls_conf' and 'bbox'."
            )
    elif ppu_type == 0 and not isinstance(layer_obj, dict):
        raise ValueError("DEEPX 'ppu.layer' for type 0 (YOLO_BASE) must be a dict.")

    ppu_dict: dict = {
        "type": ppu_type,
        "num_classes": num_classes,
        "conf_thres": conf_thres,
        "topk": topk,
        "layer": layer_obj,
    }
    if activation != "None":
        ppu_dict["activation"] = activation
    return ppu_dict


def build_dxcom_config(
    *,
    input_name: str,
    input_shape: list[int],
    height: int,
    width: int,
    dataset_dir: Path,
    calibration_method: str,
    calibration_num: int,
    normalization: dict | None = None,
    ppu: dict | None = None,
    color_format: str = "rgb",
) -> dict:
    """Build the JSON configuration dictionary consumed by `dxcom -c dx_config.json`."""
    is_nchw = input_shape[1] in (1, 3) and input_shape[3] not in (1, 3)
    preset, mean, std = _resolve_normalization(normalization)

    preprocessings: list[dict] = [
        {"resize": {"width": int(width), "height": int(height)}},
        {"convertColor": {"form": "BGR2RGB"}},
    ]
    if preset == "zero_one":
        preprocessings.append({"div": {"x": 255.0}})
    elif preset != "none":
        assert mean is not None and std is not None
        if color_format.strip().lower() == "bgr":
            mean, std = mean[::-1], std[::-1]
        preprocessings.append({"normalize": {"mean": mean, "std": std}})

    if is_nchw:
        preprocessings.append({"transpose": {"axis": [2, 0, 1]}})
    preprocessings.append({"expandDim": {"axis": 0}})

    dx_cfg: dict = {
        "inputs": {
            input_name: [int(d) for d in input_shape],
        },
        "calibration_method": calibration_method,
        "calibration_num": int(calibration_num),
        "default_loader": {
            "dataset_path": str(dataset_dir),
            "file_extensions": ["jpg", "jpeg", "png", "JPG", "JPEG", "PNG"],
            "preprocessings": preprocessings,
        },
    }
    resolved_ppu = _resolve_ppu_config(ppu)
    if resolved_ppu is not None:
        dx_cfg["ppu"] = resolved_ppu
    return dx_cfg


def _sample_count(value: object) -> int:
    if value is None:
        return 32
    if isinstance(value, bool) or not isinstance(value, (int, float, str)) or (
        isinstance(value, float) and not value.is_integer()
    ) or int(value) < 1:
        raise ValueError("calibration.num_samples must be a positive integer")
    return int(value)


def run_deepx_compile(cfg: dict) -> Path:
    """Generate dx_config.json, invoke `dxcom`, and return the compiled `.dxnn` path."""
    model_raw = str((cfg.get("model") or {}).get("path") or "").strip()
    if not model_raw:
        raise ValueError("Model path is required in config.yaml (model.path).")
    model_path = resolve_path(model_raw)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    target_cfg = cfg.get("target") or {}
    target_npu = str(target_cfg.get("npu") or "DX-M1").strip() or "DX-M1"
    if target_npu != "DX-M1":
        raise ValueError(f"Unsupported DEEPX target NPU '{target_npu}'. Only 'DX-M1' is supported by dx-com.")

    cal_cfg = cfg.get("calibration") or {}
    cal_dir = resolve_path(str(cal_cfg.get("directory") or "calibration/"))
    cal_method = str(cal_cfg.get("method") or "ema").strip().lower()
    if cal_method not in ("ema", "minmax"):
        raise ValueError(f"Unsupported DEEPX calibration method '{cal_method}'. Expected 'ema' or 'minmax'.")
    requested_num = _sample_count(cal_cfg.get("num_samples"))

    out_cfg = cfg.get("output") or {}
    out_dir = resolve_path(str(out_cfg.get("directory") or "output/"))
    out_name = str(out_cfg.get("name") or "model").strip() or "model"
    out_dir.mkdir(parents=True, exist_ok=True)

    input_name, input_shape, height, width = _extract_input_spec(cfg, model_path)

    # Freeze dynamic batch (axis 0) to 1 on a temporary ONNX copy if the graph has dynamic axis 0
    compile_model_path = model_path
    try:
        onnx_model = onnx.load(str(model_path), load_external_data=False)
        initializers = {t.name for t in onnx_model.graph.initializer}
        modified_batch = False
        for inp in onnx_model.graph.input:
            if inp.name in initializers or not inp.type.HasField("tensor_type"):
                continue
            tensor = inp.type.tensor_type
            if tensor.HasField("shape") and len(tensor.shape.dim) > 0:
                d0 = tensor.shape.dim[0]
                if d0.WhichOneof("value") != "dim_value" or d0.dim_value <= 0:
                    d0.Clear()
                    d0.dim_value = 1
                    modified_batch = True
        if modified_batch:
            compile_model_path = out_dir / f".batch1_{model_path.name}"
            onnx.save(onnx_model, str(compile_model_path))
    except Exception:
        compile_model_path = model_path

    prep = cal_cfg.get("preprocessing") or {}
    dataset_dir, available_count = _prepare_calibration_images(cal_dir, out_dir, height, width, prep)
    cal_num = min(requested_num, available_count)

    dx_config = build_dxcom_config(
        input_name=input_name,
        input_shape=input_shape,
        height=height,
        width=width,
        dataset_dir=dataset_dir,
        calibration_method=cal_method,
        calibration_num=cal_num,
        normalization=cal_cfg.get("normalization"),
        ppu=cfg.get("ppu"),
        color_format=prep.get("color_format", "rgb"),
    )
    dx_config_path = out_dir / "dx_config.json"
    dx_config_path.write_text(json.dumps(dx_config, indent=2), encoding="utf-8")

    print(
        f"DEEPX compile config written to {dx_config_path} "
        f"(target_npu={target_npu}, input={input_name} {input_shape}, "
        f"method={cal_method}, samples={cal_num}/{available_count})",
        flush=True,
    )

    target_dxnn = out_dir / f"{out_name}.dxnn"
    stem_dxnn = out_dir / f"{model_path.stem}.dxnn"
    pre_target_snapshot = (
        (target_dxnn.stat().st_mtime_ns, target_dxnn.read_bytes())
        if target_dxnn.is_file()
        else None
    )

    dxcom_bin = shutil.which("dxcom") or "/opt/deepx/venv-dx-compiler/bin/dxcom"
    cmd = [
        dxcom_bin,
        "-m",
        str(compile_model_path),
        "-c",
        str(dx_config_path),
        "-o",
        str(out_dir),
    ]
    print(f"Running DEEPX compiler: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"dxcom exited with status {proc.returncode}")

    # dxcom typically writes <model_stem>.dxnn into out_dir; always prefer a newly generated stem binary
    # over any pre-existing <out_name>.dxnn so a repeated export never returns a stale binary.
    if stem_dxnn.is_file() and stem_dxnn.resolve() != target_dxnn.resolve():
        shutil.move(str(stem_dxnn), str(target_dxnn))
    elif not target_dxnn.is_file():
        candidates = sorted(out_dir.glob("*.dxnn"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
        if candidates:
            shutil.move(str(candidates[0]), str(target_dxnn))
    elif pre_target_snapshot is not None:
        old_mtime_ns, old_bytes = pre_target_snapshot
        cur_mtime_ns = target_dxnn.stat().st_mtime_ns
        if cur_mtime_ns <= old_mtime_ns and target_dxnn.read_bytes() == old_bytes:
            newer_others = [
                p for p in out_dir.glob("*.dxnn")
                if p.resolve() != target_dxnn.resolve() and p.stat().st_mtime_ns > old_mtime_ns
            ]
            if newer_others:
                newest = max(newer_others, key=lambda p: p.stat().st_mtime_ns)
                shutil.move(str(newest), str(target_dxnn))
            else:
                raise RuntimeError(
                    f"DEEPX compiler completed without producing a fresh artifact at {target_dxnn} (stale binary detected)."
                )

    if not target_dxnn.is_file():
        raise FileNotFoundError(f"DEEPX compiler completed, but {target_dxnn} was not found in {out_dir}.")
    if target_dxnn.stat().st_size <= 0:
        raise RuntimeError(f"DEEPX compiler produced an empty 0-byte artifact: {target_dxnn}")

    print(f"Compiled DEEPX NPU binary: {target_dxnn}", flush=True)
    return target_dxnn


def main() -> None:
    parser = argparse.ArgumentParser(description="DEEPX (dx-com) ONNX -> .dxnn worker.")
    parser.add_argument("--config", "-c", default="/workspace/cmon/config.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    output = run_deepx_compile(cfg)
    print(f"Output: {output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
