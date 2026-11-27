#!/usr/bin/env python3
"""Generate a license-safe synthetic 4D RGB ONNX model and calibration dataset for ToEdge (F15)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import zlib

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "examples" / "reference"


def make_synthetic_png(width: int = 32, height: int = 32, seed_offset: int = 0) -> bytes:
    """Create a deterministic 8-bit RGB PNG image using only Python stdlib (`struct` + `zlib`)."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    rows: list[bytes] = []
    for y in range(height):
        row = bytearray([0])  # filter type 0 (None)
        for x in range(width):
            r = (x * 7 + seed_offset * 31) & 0xFF
            g = (y * 11 + seed_offset * 53) & 0xFF
            b = ((x + y) * 5 + seed_offset * 19) & 0xFF
            row.extend((r, g, b))
        rows.append(bytes(row))

    raw = b"".join(rows)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value & 0x7F)
    return bytes(out)


def _field_varint(field_num: int, value: int) -> bytes:
    return _encode_varint((field_num << 3) | 0) + _encode_varint(value)


def _field_bytes(field_num: int, data: bytes | str) -> bytes:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(raw)) + raw


def make_minimal_onnx_bytes(
    input_name: str = "images",
    output_name: str = "output0",
    shape: tuple[int, int, int, int] = (1, 3, 32, 32),
) -> bytes:
    """
    Build a self-contained static 4D float32 ONNX model (`Identity` graph `images -> output0`).
    Uses `onnx.helper` if installed, falling back to a deterministic protobuf wire encoder.
    """
    try:
        import onnx
        from onnx import TensorProto, helper

        inp = helper.make_tensor_value_info(input_name, TensorProto.FLOAT, list(shape))
        out = helper.make_tensor_value_info(output_name, TensorProto.FLOAT, list(shape))
        node = helper.make_node("Identity", [input_name], [output_name], name="identity_0")
        graph = helper.make_graph([node], "toedge_reference_graph", [inp], [out])
        model = helper.make_model(graph, producer_name="toedge-reference-generator")
        return model.SerializeToString()
    except ImportError:
        # Minimal ONNX ModelProto wire encoding (ir_version=8, opset=17, Identity node)
        dims_msg = b"".join(_field_bytes(1, _field_varint(1, int(d))) for d in shape)
        tensor_type_msg = _field_varint(1, 1) + _field_bytes(2, dims_msg)  # elem_type=FLOAT(1)
        type_proto_msg = _field_bytes(1, tensor_type_msg)
        inp_val_info = _field_bytes(1, input_name) + _field_bytes(2, type_proto_msg)
        out_val_info = _field_bytes(1, output_name) + _field_bytes(2, type_proto_msg)
        node_proto = (
            _field_bytes(1, input_name)
            + _field_bytes(2, output_name)
            + _field_bytes(3, "identity_0")
            + _field_bytes(4, "Identity")
        )
        graph_proto = (
            _field_bytes(1, node_proto)
            + _field_bytes(2, "toedge_reference_graph")
            + _field_bytes(11, inp_val_info)
            + _field_bytes(12, out_val_info)
        )
        opset_proto = _field_bytes(1, "") + _field_varint(2, 17)
        return (
            _field_varint(1, 8)
            + _field_bytes(2, "toedge-reference-generator")
            + _field_bytes(7, graph_proto)
            + _field_bytes(8, opset_proto)
        )


def generate_reference_bundle(output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Path]:
    """Write the synthetic reference `.onnx` model, 4 calibration PNGs, `.alls` script, and manifest schema."""
    out = Path(output_dir)
    cal_dir = out / "calibration_images"
    cal_dir.mkdir(parents=True, exist_ok=True)

    model_path = out / "reference_cnn.onnx"
    model_path.write_bytes(make_minimal_onnx_bytes())

    for idx in range(4):
        img_path = cal_dir / f"sample_{idx:02d}.png"
        img_path.write_bytes(make_synthetic_png(32, 32, seed_offset=idx + 1))

    alls_path = out / "reference_alls.alls"
    alls_path.write_text(
        "normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])\n"
        "model_optimization_flavor(optimization_level=2, compression_level=1)\n",
        encoding="utf-8",
    )

    schema_path = out / "expected_manifest_schema.json"
    schema_path.write_text(
        json.dumps(
            {
                "required_run_manifest_keys": [
                    "run_id",
                    "vendor_slug",
                    "status",
                    "recorded_at_unix",
                    "git_revision",
                    "docker",
                    "inputs",
                    "effective_config",
                    "outputs",
                ],
                "expected_input_tensor": {
                    "name": "images",
                    "shape": [1, 3, 32, 32],
                    "dtype": "float32",
                },
                "calibration_image_count": 4,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "model": model_path,
        "calibration_dir": cal_dir,
        "alls": alls_path,
        "schema": schema_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ToEdge synthetic reference model and calibration bundle.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    paths = generate_reference_bundle(args.output_dir)
    print(f"Generated reference ONNX model: {paths['model']}")
    print(f"Generated calibration images:   {paths['calibration_dir']}")
    print(f"Generated Hailo .alls script:   {paths['alls']}")


if __name__ == "__main__":
    main()
