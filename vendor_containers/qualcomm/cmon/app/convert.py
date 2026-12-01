
#!/usr/bin/env python3
"""Local ONNX-to-QNN conversion using Qualcomm QAIRT."""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent


def resolve_path(value):
    """Resolve paths relative to the cmon directory or container /workspace/cmon mounts."""
    path = Path(value).expanduser()
    if path.is_absolute():
        for prefix in (Path("/workspace/cmon"), Path("/cmon")):
            try:
                return ROOT / path.relative_to(prefix)
            except ValueError:
                continue
        return path
    return ROOT / path


def _dynamic_batch_input_dims(model_path: Path, cfg: dict) -> list[tuple[str, list[int]]]:
    """Return `(input_name, batch1_shape)` pairs for any runtime ONNX input with dynamic axis 0."""
    import onnx

    onnx_model = onnx.load(str(model_path), load_external_data=False)
    initializers = {t.name for t in onnx_model.graph.initializer}
    initializers.update(t.values.name for t in onnx_model.graph.sparse_initializer)
    cfg_inputs = {
        str(inp.get("name")): inp
        for inp in ((cfg.get("model") or {}).get("inputs") or [])
        if isinstance(inp, dict) and inp.get("name")
    }
    specs: list[tuple[str, list[int]]] = []
    for val in onnx_model.graph.input:
        if val.name in initializers or not val.type.HasField("tensor_type"):
            continue
        tensor = val.type.tensor_type
        if not tensor.HasField("shape") or not tensor.shape.dim:
            continue
        raw_dims = [
            d.dim_value if d.WhichOneof("value") == "dim_value" else (d.dim_param or None)
            for d in tensor.shape.dim
        ]
        axis0_dynamic = raw_dims[0] is None or isinstance(raw_dims[0], str)
        cfg_entry = cfg_inputs.get(val.name) or {}
        if axis0_dynamic or cfg_entry.get("dynamic_batch") is True:
            resolved = [1, *[int(d) for d in raw_dims[1:]]]
            specs.append((val.name, resolved))
    return specs


def run(command):
    print("\n$ " + " ".join(map(str, command)), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML configuration",
    )
    args = parser.parse_args()

    config_path = resolve_path(args.config)

    with config_path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model = resolve_path(cfg["model"]["path"])
    output_dir = resolve_path(cfg["output"]["directory"])
    output_name = cfg["output"]["name"]

    quant = cfg["quantization"]
    w_bw = int(quant["weights_bitwidth"])
    a_bw = int(quant["act_bitwidth"])
    f_bw = int(quant["float_bitwidth"])
    if w_bw not in (4, 8, 16) or a_bw not in (8, 16) or f_bw not in (16, 32):
        raise ValueError(
            f"Unsupported Qualcomm QAIRT quantization bitwidths: W{w_bw}/A{a_bw}/FP{f_bw} "
            "(expected weights in {4,8,16}, activations in {8,16}, float fallback in {16,32})."
        )

    if not model.is_file():
        raise FileNotFoundError(f"Model not found: {model}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Prepare calibration tensors
    print("Preparing calibration data...")

    cal_dir = resolve_path(cfg["calibration"]["directory"])
    images_dir = cal_dir / "images"
    has_images = images_dir.is_dir() and any(
        p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        for p in images_dir.iterdir()
    )
    if has_images and not any(cal_dir.glob("*.npy")):
        run([
            sys.executable,
            str(ROOT / "app" / "2npy.py"),
            "--config", str(config_path),
            "--images", str(images_dir),
            "--output-dir", str(cal_dir),
            "--overwrite",
        ])

    run([
        sys.executable,
        str(ROOT / "app" / "2raw.py"),
        "--config", str(config_path),
    ])

    input_list = output_dir / "input_list.txt"

    if not input_list.is_file():
        raise FileNotFoundError(
            f"Calibration input list not found: {input_list}"
        )

    # Step 2: Convert and quantize ONNX model
    print("Converting ONNX to QNN INT8...")

    output_cpp = output_dir / f"{output_name}.cpp"
    output_bin = output_cpp.with_suffix(".bin")
    for stale in (output_cpp, output_bin):
        if stale.is_file():
            stale.unlink()

    command = [
        "qnn-onnx-converter",
        "--input_network", str(model),
        "--input_list", str(input_list),
        "--weights_bitwidth",
        str(quant["weights_bitwidth"]),
        "--act_bitwidth",
        str(quant["act_bitwidth"]),
        "--float_bitwidth",
        str(quant["float_bitwidth"]),
        "--output_path", str(output_cpp),
    ]
    for inp_name, inp_shape in _dynamic_batch_input_dims(model, cfg):
        command.extend(["--input_dim", inp_name, ",".join(str(d) for d in inp_shape)])

    run(command)

    for artifact in (output_cpp, output_bin):
        if not artifact.is_file():
            raise FileNotFoundError(f"Expected export artifact not found: {artifact}")
        if artifact.stat().st_size <= 0:
            raise RuntimeError(f"Expected export artifact is empty (0 bytes): {artifact}")

    print("\nConversion completed.")
    print(f"QNN model: {output_cpp}")
    print(f"QNN weights: {output_cpp.with_suffix('.bin')}")


if __name__ == "__main__":
    main()
