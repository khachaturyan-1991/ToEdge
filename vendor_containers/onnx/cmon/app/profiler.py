"""ONNX model profiler and simplifier operating inside /workspace/cmon."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import math
import os
from pathlib import Path

import onnx
from onnx import TensorProto
from onnx.external_data_helper import _get_all_tensors

_MODULE_ROOT = Path(__file__).resolve().parent.parent
ROOT = (
    Path(os.environ["CMON_ROOT"]).resolve()
    if os.environ.get("CMON_ROOT")
    else (Path("/workspace/cmon") if Path("/workspace/cmon").is_dir() else _MODULE_ROOT)
)

_DTYPE_ALIASES: dict[str, str] = {
    "float": "float32",
    "double": "float64",
    "bool": "bool",
}

_DTYPE_ITEMSIZE: dict[int, int] = {
    TensorProto.FLOAT: 4,
    TensorProto.UINT8: 1,
    TensorProto.INT8: 1,
    TensorProto.UINT16: 2,
    TensorProto.INT16: 2,
    TensorProto.INT32: 4,
    TensorProto.INT64: 8,
    TensorProto.BOOL: 1,
    TensorProto.FLOAT16: 2,
    TensorProto.BFLOAT16: 2,
    TensorProto.DOUBLE: 8,
    TensorProto.UINT32: 4,
    TensorProto.UINT64: 8,
}


def _normalize_dtype(elem_type: int) -> str:
    try:
        raw = TensorProto.DataType.Name(elem_type).lower()
    except ValueError:
        raw = "undefined"
    return _DTYPE_ALIASES.get(raw, raw)


def _extract_value_info(value_info) -> dict:
    if not value_info.type.HasField("tensor_type"):
        raise ValueError(
            f"Tensor {value_info.name!r} is not a tensor; only tensor inputs/outputs are supported."
        )
    tensor = value_info.type.tensor_type
    shape: list[int | str | None] | None = None
    if tensor.HasField("shape"):
        shape = []
        for dim in tensor.shape.dim:
            kind = dim.WhichOneof("value")
            if kind == "dim_value":
                shape.append(int(dim.dim_value))
            elif kind == "dim_param":
                shape.append(str(dim.dim_param))
            else:
                shape.append(None)
    return {
        "name": str(value_info.name),
        "shape": shape,
        "dtype": _normalize_dtype(tensor.elem_type),
    }


def _has_dynamic_dims(shape: list[int | str | None] | None) -> bool:
    if shape is None:
        return True
    return any(type(d) is not int or d <= 0 for d in shape)


class Profiler:
    """Inspect, validate, count parameters, infer shapes, and simplify an ONNX model."""

    def __init__(self, model_path: str | Path):
        self.model_path = self._resolve_path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model file not found: {self.model_path}")
        self.model = onnx.load(str(self.model_path), load_external_data=False)
        self._reject_external_data()

    @staticmethod
    def _resolve_path(path: str | Path) -> Path:
        p = Path(path).expanduser()
        if p.is_absolute():
            for prefix in (Path("/workspace/cmon"), Path("/cmon")):
                try:
                    candidate = ROOT / p.relative_to(prefix)
                    if candidate.exists() or not p.exists():
                        return candidate.resolve()
                except ValueError:
                    pass
            return p.resolve()
        return (ROOT / p).resolve()

    def _reject_external_data(self) -> None:
        if any(t.data_location == TensorProto.EXTERNAL for t in _get_all_tensors(self.model)):
            raise ValueError(
                "Upload a self-contained ONNX model; external tensor data files are not supported."
            )

    def validate(self) -> dict:
        """Validate that the ONNX model is self-contained and passes onnx.checker.check_model."""
        self._reject_external_data()
        onnx.checker.check_model(self.model)
        opsets = {
            (imp.domain or "ai.onnx"): int(imp.version)
            for imp in self.model.opset_import
        }
        return {
            "valid": True,
            "model_path": str(self.model_path),
            "ir_version": int(self.model.ir_version),
            "producer_name": str(self.model.producer_name or ""),
            "opsets": opsets,
        }

    def get_io(self) -> dict[str, list[dict]]:
        """Return runtime input and output tensor descriptors (excluding graph initializers)."""
        initializers = {t.name for t in self.model.graph.initializer}
        initializers.update(t.values.name for t in self.model.graph.sparse_initializer)

        inputs: list[dict] = []
        for val in self.model.graph.input:
            if val.name in initializers:
                continue
            inputs.append(_extract_value_info(val))

        outputs: list[dict] = [
            _extract_value_info(val) for val in self.model.graph.output
        ]
        return {
            "inputs": inputs,
            "outputs": outputs,
        }

    def count_params(self) -> dict:
        """Count total parameters and byte size across all graph initializers."""
        self._reject_external_data()
        total_params = 0
        total_bytes = 0
        initializers_info: list[dict] = []

        for init in self.model.graph.initializer:
            dims = [int(d) for d in init.dims]
            num_params = math.prod(dims) if dims else 1
            itemsize = _DTYPE_ITEMSIZE.get(init.data_type, 4)
            nbytes = num_params * itemsize
            total_params += num_params
            total_bytes += nbytes
            initializers_info.append(
                {
                    "name": str(init.name),
                    "shape": dims,
                    "dtype": _normalize_dtype(init.data_type),
                    "params": int(num_params),
                    "bytes": int(nbytes),
                }
            )

        return {
            "total_params": int(total_params),
            "total_bytes": int(total_bytes),
            "initializer_count": len(initializers_info),
            "initializers": initializers_info,
        }

    def summarize_ops(self) -> dict:
        """Return operator counts grouped by op_type, total node count, and opset versions."""
        counts = Counter(str(node.op_type) for node in self.model.graph.node)
        opsets = {
            (imp.domain or "ai.onnx"): int(imp.version)
            for imp in self.model.opset_import
        }
        return {
            "total_nodes": len(self.model.graph.node),
            "op_counts": dict(counts.most_common()),
            "opsets": opsets,
        }

    def infer_shapes(self) -> dict:
        """Run ONNX shape inference and report inferred shapes and any dynamic/unknown dimensions."""
        inferred = onnx.shape_inference.infer_shapes(deepcopy(self.model))
        initializers = {t.name for t in inferred.graph.initializer}
        initializers.update(t.values.name for t in inferred.graph.sparse_initializer)

        inputs = [
            _extract_value_info(v)
            for v in inferred.graph.input
            if v.name not in initializers
        ]
        outputs = [_extract_value_info(v) for v in inferred.graph.output]
        value_info = [
            _extract_value_info(v)
            for v in inferred.graph.value_info
            if v.type.HasField("tensor_type")
        ]

        dynamic_tensors: list[dict] = []
        for scope, tensors in (("input", inputs), ("output", outputs), ("intermediate", value_info)):
            for t in tensors:
                if _has_dynamic_dims(t["shape"]):
                    dynamic_tensors.append({"scope": scope, **t})

        return {
            "inputs": inputs,
            "outputs": outputs,
            "value_info": value_info,
            "has_dynamic_shapes": bool(dynamic_tensors),
            "dynamic_tensors": dynamic_tensors,
        }

    def simplify(self, output_path: str | Path | None = None) -> Path:
        """Run onnxsim.simplify without mutating the source file in place and return the saved Path."""
        self.validate()
        import onnxsim

        if output_path is None:
            target_out = (ROOT / "output" / f"{self.model_path.stem}.simplified.onnx").resolve()
        else:
            target_out = self._resolve_path(output_path)

        if target_out == self.model_path:
            raise ValueError("Refusing to overwrite source ONNX model in place during simplify().")

        simplified_model, ok = onnxsim.simplify(deepcopy(self.model))
        if not ok:
            raise RuntimeError("ONNX simplification failed validation (onnxsim returned ok=False).")

        target_out.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(simplified_model, str(target_out))
        return target_out

    def profile(self) -> dict:
        """Return a complete JSON-serializable profile of the ONNX model."""
        validation = self.validate()
        io_info = self.get_io()
        params = self.count_params()
        ops = self.summarize_ops()
        shapes = self.infer_shapes()
        return {
            "model_path": str(self.model_path),
            "validation": validation,
            "io": io_info,
            "params": {
                "total_params": params["total_params"],
                "total_bytes": params["total_bytes"],
                "initializer_count": params["initializer_count"],
            },
            "ops": ops,
            "shapes": {
                "inputs": shapes["inputs"],
                "outputs": shapes["outputs"],
                "value_info_count": len(shapes["value_info"]),
                "has_dynamic_shapes": shapes["has_dynamic_shapes"],
                "dynamic_tensors": shapes["dynamic_tensors"],
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile and optionally simplify an ONNX model.")
    parser.add_argument("--model", required=True, help="Path to the input .onnx model")
    parser.add_argument("--simplify-out", default=None, help="Optional output path for simplified .onnx model")
    parser.add_argument("--json", action="store_true", help="Print output as formatted JSON")
    args = parser.parse_args()

    profiler = Profiler(args.model)
    report = profiler.profile()
    if args.simplify_out is not None:
        out_arg = args.simplify_out.strip() or None
        simplified_path = profiler.simplify(out_arg)
        report["simplified_path"] = str(simplified_path)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Model: {report['model_path']}")
        print(f"Valid: {report['validation']['valid']} (opsets: {report['validation']['opsets']})")
        print(f"Inputs: {report['io']['inputs']}")
        print(f"Outputs: {report['io']['outputs']}")
        print(f"Total parameters: {report['params']['total_params']:,} ({report['params']['total_bytes']:,} bytes)")
        print(f"Total nodes: {report['ops']['total_nodes']} ({report['ops']['op_counts']})")
        if "simplified_path" in report:
            print(f"Simplified model saved to: {report['simplified_path']}")


if __name__ == "__main__":
    main()
