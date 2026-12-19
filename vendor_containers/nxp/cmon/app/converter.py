"""NXP ONNX -> SavedModel -> Quantized TFLite converter driven by config.yaml."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import tensorflow as tf
import yaml

try:
    from app.dataloader import create_representative_dataset, resolve_path, ROOT
except ImportError:
    from dataloader import create_representative_dataset, resolve_path, ROOT


PRECISION_MAP: dict[str, tf.DType] = {
    "int8": tf.int8,
    "float16": tf.float16,
    "float32": tf.float32,
}

BITWIDTH_TO_PRECISION: dict[int, str] = {
    8: "int8",
    16: "float16",
    32: "float32",
}


def load_yaml(config_path: str | Path) -> dict:
    resolved = resolve_path(config_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with resolved.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve_precision_key(config: dict) -> str:
    if config.get("quantization_weights"):
        return str(config["quantization_weights"]).lower()
    quant_cfg = config.get("quantization", {}) or {}
    weights_bw = int(quant_cfg.get("weights_bitwidth", 8))
    act_bw = int(quant_cfg.get("act_bitwidth", 8))
    if weights_bw == 8 and act_bw == 8:
        return "int8"
    if weights_bw == 16 and act_bw == 16:
        return "float16"
    if weights_bw == 32 and act_bw == 32:
        return "float32"
    raise ValueError(
        f"Unsupported NXP quantization combination W{weights_bw}/A{act_bw}. "
        "Supported combinations are W8/A8 (int8) or W16/A16 (float16)."
    )


class Converter:

    def __init__(self, config: dict | str | Path):
        if isinstance(config, (str, Path)):
            self.cfg = load_yaml(config)
        else:
            self.cfg = config
        self.precision_key = _resolve_precision_key(self.cfg)
        if self.precision_key not in PRECISION_MAP:
            raise ValueError(
                f"Unsupported precision '{self.precision_key}'. "
                f"Choose from: {list(PRECISION_MAP.keys())}"
            )
        self.dtype = PRECISION_MAP[self.precision_key]
        target_cfg = self.cfg.get("target", {}) or {}
        self.target_soc = str(target_cfg.get("soc") or "imx8mp").strip().lower()
        if self.target_soc not in ("imx8mp", "imx95"):
            raise ValueError(
                f"Unsupported NXP target SoC '{self.target_soc}'. Supported targets: imx8mp, imx95."
            )
        if self.target_soc == "imx95" and self.precision_key != "int8":
            raise ValueError(
                "NXP i.MX 95 (eIQ Neutron NPU) requires full INT8 quantization (W8/A8)."
            )
        self.representative_dataset = (
            create_representative_dataset(self.cfg)
            if self.precision_key == "int8"
            else None
        )

    def _prepare_saved_model(self, output_dir: Path) -> Path:
        """Return path to TF SavedModel directory, converting from ONNX if needed."""
        raw_model = (
            self.cfg.get("model", {}).get("path")
            or self.cfg.get("saved_model_path")
        )
        if not raw_model:
            raise ValueError("Model path is not configured in config.yaml")

        source_path = resolve_path(raw_model)
        if source_path.is_dir():
            return source_path
        if not source_path.is_file():
            raise FileNotFoundError(f"Model file not found: {source_path}")

        saved_model_dir = output_dir / "saved_model"
        saved_model_dir.mkdir(parents=True, exist_ok=True)
        print(f"Converting ONNX model {source_path} to TensorFlow SavedModel...", flush=True)
        import numpy as np
        import onnx2tf
        import onnx2tf.onnx2tf as onnx2tf_mod
        import onnx2tf.utils.common_functions as onnx2tf_cf

        def _offline_test_image_data() -> np.ndarray:
            rng = np.random.default_rng(42)
            return rng.random((20, 128, 128, 3), dtype=np.float32)

        onnx2tf_cf.download_test_image_data = _offline_test_image_data
        onnx2tf_mod.download_test_image_data = _offline_test_image_data

        overwrite_shapes: list[str] = []
        try:
            import onnx

            onnx_model = onnx.load(str(source_path), load_external_data=False)
            initializers = {t.name for t in onnx_model.graph.initializer}
            initializers.update(t.values.name for t in onnx_model.graph.sparse_initializer)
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
                if raw_dims and (raw_dims[0] is None or isinstance(raw_dims[0], str)):
                    resolved = [1, *[int(d) for d in raw_dims[1:]]]
                    overwrite_shapes.append(f"{val.name}:{','.join(str(d) for d in resolved)}")
        except Exception:
            pass

        convert_kwargs: dict = {
            "input_onnx_file_path": str(source_path),
            "output_folder_path": str(saved_model_dir),
            "non_verbose": True,
        }
        if overwrite_shapes:
            convert_kwargs["overwrite_input_shape"] = overwrite_shapes

        onnx2tf.convert(**convert_kwargs)
        return saved_model_dir

    def _output_paths(self) -> tuple[Path, Path]:
        out_cfg = self.cfg.get("output", {}) or {}
        out_dir = resolve_path(out_cfg.get("directory") or "output/")
        out_name = (out_cfg.get("name") or "model").strip()
        if self.cfg.get("output_tflite_path"):
            out_file = resolve_path(self.cfg["output_tflite_path"])
            return out_file.parent, out_file
        return out_dir, out_dir / f"{out_name}.tflite"

    def _find_neutron_cli(self) -> str:
        for candidate in ("neutron_compiler", "neutron-compiler", "neutron-converter"):
            found = shutil.which(candidate)
            if found:
                return found
        venv_bin = Path("/opt/neutron/venv/bin/neutron_compiler")
        if venv_bin.is_file():
            return str(venv_bin)
        raise FileNotFoundError(
            "eIQ Neutron compiler CLI ('neutron_compiler') not found in PATH or /opt/neutron/venv/bin. "
            "Rebuild the NXP container image (nxp-local:1.0)."
        )

    def _detect_neutron_sdk_version(self) -> str | None:
        venv_python = Path("/opt/neutron/venv/bin/python")
        if venv_python.is_file():
            res = subprocess.run(
                [
                    str(venv_python),
                    "-c",
                    "import importlib.metadata as m; print(m.version('eiq-neutron-sdk'))",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
        return None

    def _compile_neutron(self, generic_tflite: Path, compiled_tflite: Path) -> Path:
        cli = self._find_neutron_cli()
        neutron_ver = self._detect_neutron_sdk_version()
        if neutron_ver:
            print(f"eIQ Neutron SDK version: {neutron_ver}", flush=True)
        cmd = [
            cli,
            "--input",
            str(generic_tflite),
            "--output",
            str(compiled_tflite),
            "--target",
            self.target_soc,
        ]
        print(f"Compiling TFLite for {self.target_soc} with eIQ Neutron: {' '.join(cmd)}", flush=True)
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"eIQ Neutron compilation failed with exit code {res.returncode} for target '{self.target_soc}'."
            )
        if not compiled_tflite.is_file() or compiled_tflite.stat().st_size == 0:
            raise RuntimeError(
                f"eIQ Neutron compiler exited 0 but did not produce expected output: {compiled_tflite}"
            )
        return compiled_tflite

    def _inspect_tflite_io(self, model_path: Path) -> tuple[list[dict], list[dict]]:
        interpreter_cls = getattr(getattr(tf, "lite", None), "Interpreter", None)
        if interpreter_cls is None:
            return [], []
        interpreter = interpreter_cls(model_path=str(model_path))

        def _fmt_details(details: list[dict]) -> list[dict]:
            out: list[dict] = []
            for item in details or []:
                qp = item.get("quantization_parameters") or {}
                raw_scales = qp.get("scales")
                raw_zps = qp.get("zero_points")
                scales = [float(s) for s in raw_scales] if raw_scales is not None else []
                zero_points = [int(z) for z in raw_zps] if raw_zps is not None else []
                if not scales and isinstance(item.get("quantization"), (tuple, list)) and len(item["quantization"]) == 2:
                    sc, zp = item["quantization"]
                    if sc:
                        scales = [float(sc)]
                        zero_points = [int(zp)]
                raw_dtype = item.get("dtype")
                try:
                    import numpy as np

                    dtype_str = str(np.dtype(raw_dtype).name) if raw_dtype is not None else "unknown"
                except Exception:
                    dtype_str = str(raw_dtype) if raw_dtype is not None else "unknown"
                out.append(
                    {
                        "name": str(item.get("name") or ""),
                        "shape": [int(x) for x in (item.get("shape") if item.get("shape") is not None else [])],
                        "dtype": dtype_str,
                        "quantization": {
                            "scales": scales,
                            "zero_points": zero_points,
                        },
                    }
                )
            return out

        return _fmt_details(interpreter.get_input_details()), _fmt_details(interpreter.get_output_details())

    def _write_deployment_manifest(self, inspect_path: Path, output_path: Path) -> Path:
        inputs, outputs = self._inspect_tflite_io(inspect_path)
        cal_cfg = self.cfg.get("calibration") if isinstance(self.cfg.get("calibration"), dict) else {}
        prep_cfg = cal_cfg.get("preprocessing") if isinstance(cal_cfg.get("preprocessing"), dict) else {}
        norm_cfg = cal_cfg.get("normalization") if isinstance(cal_cfg.get("normalization"), dict) else {}

        if norm_cfg:
            norm_entry = {**norm_cfg, "scale": "[0, 255]", "formula": "(x - mean) / std"}
        else:
            norm_entry = {
                "preset": "zero_one",
                "mean": [0.0, 0.0, 0.0],
                "std": [255.0, 255.0, 255.0],
                "scale": "[0, 255]",
                "formula": "(x - mean) / std",
            }

        delegate_path = (
            "/usr/lib/libneutron_delegate.so"
            if self.target_soc == "imx95"
            else "/usr/lib/libvx_delegate.so"
        )
        neutron_ver = self._detect_neutron_sdk_version() if self.target_soc == "imx95" else None
        payload = {
            "target_soc": self.target_soc,
            "model_file": output_path.name,
            "inputs": inputs,
            "outputs": outputs,
            "preprocessing": {
                **prep_cfg,
                "normalization": norm_entry,
            },
            "runtime": {
                "neutron_sdk_version": neutron_ver,
                "delegate_path": delegate_path,
            },
            "board_benchmark_command": (
                f"benchmark_model --graph={output_path.name} "
                f"--external_delegate_path={delegate_path} --enable_op_profiling=true"
            ),
        }
        deployment_path = output_path.with_name(f"{output_path.stem}_deployment.json")
        deployment_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return deployment_path

    def convert(self) -> Path:
        output_dir, output_path = self._output_paths()
        output_dir.mkdir(parents=True, exist_ok=True)
        saved_model_dir = self._prepare_saved_model(output_dir)

        print(f"Quantizing SavedModel to TFLite ({self.precision_key})...", flush=True)
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        if self.precision_key == "int8":
            converter.representative_dataset = self.representative_dataset
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = self.dtype
            converter.inference_output_type = self.dtype
        elif self.precision_key == "float16":
            converter.target_spec.supported_types = [tf.float16]

        tflite_model = converter.convert()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.target_soc == "imx95":
            generic_path = output_path.with_name(f"{output_path.stem}_generic.tflite")
            generic_path.write_bytes(tflite_model)
            self._write_deployment_manifest(generic_path, output_path)
            self._compile_neutron(generic_path, output_path)
            print(f"Model compiled for {self.target_soc} to {output_path}", flush=True)
        else:
            output_path.write_bytes(tflite_model)
            self._write_deployment_manifest(output_path, output_path)
            print(f"Model converted to {output_path}", flush=True)
        return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert ONNX model to quantized NXP TFLite using a YAML config."
    )
    parser.add_argument(
        "--config",
        "-c",
        default="config.yaml",
        type=Path,
        help="Path to YAML config file.",
    )
    args = parser.parse_args()
    converter = Converter(args.config)
    converter.convert()


if __name__ == "__main__":
    main()
