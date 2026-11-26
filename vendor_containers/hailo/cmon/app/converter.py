from __future__ import annotations

from pathlib import Path
import json
import os

os.environ["LC_ALL"] = "C"
os.environ["LANG"] = "C"
os.environ["LANGUAGE"] = "C"
os.environ.setdefault("USER", "root")

import numpy as np
import yaml
import onnx
try:
    from hailo_sdk_client import ClientRunner
    from hailo_sdk_common.paths_manager.paths import SDKPaths
except ImportError:  # pragma: no cover - allows importing helper functions outside Hailo container
    ClientRunner = None  # type: ignore[assignment,misc]
    SDKPaths = None  # type: ignore[assignment,misc]

ROOT = Path(__file__).resolve().parent.parent


def _coerce_positive_float(val: object) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fval = float(val)
        return fval if fval > 0 else None
    if isinstance(val, str):
        cleaned = val.strip().lower().replace("fps", "").replace("ms", "").strip()
        try:
            fval = float(cleaned)
            return fval if fval > 0 else None
        except ValueError:
            return None
    return None


def _search_metric_keys(obj: object, candidate_keys: tuple[str, ...]) -> float | None:
    """Recursively search a nested dict/list for the first positive numeric value matching candidate_keys."""
    if isinstance(obj, dict):
        lower_map = {str(k).lower(): v for k, v in obj.items()}
        for key in candidate_keys:
            if key in lower_map:
                coerced = _coerce_positive_float(lower_map[key])
                if coerced is not None:
                    return coerced
        for v in obj.values():
            if isinstance(v, (dict, list)):
                found = _search_metric_keys(v, candidate_keys)
                if found is not None:
                    return found
    elif isinstance(obj, list):
        for item in obj:
            found = _search_metric_keys(item, candidate_keys)
            if found is not None:
                return found
    return None


def extract_hailo_profile_metrics(profile_export: object) -> tuple[float | None, float | None]:
    """
    Extract `(latency_ms, fps)` from `ClientRunner.profile()` output.

    `ClientRunner.profile()` returns `(summary_json, csv_table, latency_data, accuracy_data)`.
    Single-context models report FPS/latency directly in `summary_json` / `latency_data`;
    multi-context models without `runtime_data` may omit FPS/latency (returning `(None, None)`).
    """
    summary_obj: object = None
    latency_obj: object = None

    if isinstance(profile_export, (tuple, list)):
        if len(profile_export) >= 1:
            summary_obj = profile_export[0]
        if len(profile_export) >= 3:
            latency_obj = profile_export[2]
    else:
        summary_obj = profile_export

    if isinstance(summary_obj, (bytes, bytearray)):
        summary_obj = summary_obj.decode("utf-8", errors="replace")
    if isinstance(summary_obj, str):
        text = summary_obj.strip()
        if text.startswith("{") or text.startswith("["):
            try:
                summary_obj = json.loads(text)
            except json.JSONDecodeError:
                pass

    if isinstance(latency_obj, (bytes, bytearray)):
        latency_obj = latency_obj.decode("utf-8", errors="replace")
    if isinstance(latency_obj, str):
        text = latency_obj.strip()
        if text.startswith("{") or text.startswith("["):
            try:
                latency_obj = json.loads(text)
            except json.JSONDecodeError:
                pass

    fps = _search_metric_keys(
        summary_obj,
        ("fps", "hw_fps", "max_fps", "throughput", "frames_per_second", "stream_fps"),
    )
    latency_ms = _search_metric_keys(
        summary_obj,
        ("latency_ms", "hw_latency_ms", "total_latency_ms", "batch_latency_ms", "latency", "hw_latency", "total_latency"),
    )
    if latency_ms is None and latency_obj is not None:
        direct_lat = _coerce_positive_float(latency_obj)
        if direct_lat is not None:
            latency_ms = direct_lat
        else:
            latency_ms = _search_metric_keys(
                latency_obj,
                ("latency_ms", "hw_latency_ms", "total_latency_ms", "latency", "hw_latency", "total_latency"),
            )

    if fps is not None and latency_ms is None and fps > 0:
        latency_ms = 1000.0 / fps
    elif latency_ms is not None and fps is None and latency_ms > 0:
        fps = 1000.0 / latency_ms

    return latency_ms, fps


class Converter:
    def __init__(self, config: str | Path | dict):
        self._configure_sdk_path()
        if isinstance(config, dict):
            self.cfg = config
        else:
            self.cfg = self._load_yaml(config)

        self.io = None

    @staticmethod
    def _load_yaml(config: str | Path) -> dict:
        with open(config, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    @staticmethod
    def _configure_sdk_path() -> None:
        from hailo_sdk_common.paths_manager.paths import SDKPaths

        SDKPaths.is_release = property(lambda self: True)
        SDKPaths.is_internal = property(lambda self: False)

    @staticmethod
    def debug_sdk_paths() -> None:
        from hailo_sdk_common.paths_manager.paths import SDKPaths

        p = SDKPaths()
        print("is_release:", p.is_release)
        print("is_internal:", p.is_internal)
        print("compiler:", p.join_hailo_tools_path("build/compiler"))

    @property
    def workdir(self) -> Path:
        raw = self.cfg.get("project", {}).get("workdir", ".")
        if raw in (".", "", "/cmon", "/workspace/cmon"):
            return ROOT
        p = Path(raw)
        return p if p.is_absolute() else ROOT / p

    def _resolve(self, path: str | Path | None) -> Path | None:
        if path is None:
            return None
        p = Path(path).expanduser()
        if p.is_absolute():
            for prefix in (Path("/workspace/cmon"), Path("/cmon")):
                try:
                    return ROOT / p.relative_to(prefix)
                except ValueError:
                    pass
            return p
        return self.workdir / p

    def _onnx_path(self) -> Path | None:
        raw = (
            self.cfg.get("model", {}).get("path")
            or self.cfg.get("inputs", {}).get("onnx")
        )
        return self._resolve(raw)

    def _output_paths(self) -> tuple[Path, Path, Path, Path]:
        """Return (output_dir, parsed_har_path, optimized_har_path, hef_path) in one directory."""
        out_cfg = self.cfg.get("output", {}) or {}
        outputs_cfg = self.cfg.get("outputs", {}) or {}

        out_dir_raw = out_cfg.get("directory")
        out_name = (out_cfg.get("name") or "").strip()

        if out_dir_raw:
            out_dir = self._resolve(out_dir_raw) or (ROOT / "output")
        elif outputs_cfg.get("hef"):
            out_dir = (self._resolve(outputs_cfg["hef"]) or (ROOT / "output" / "model.hef")).parent
        else:
            out_dir = ROOT / "output"

        if not out_name:
            if outputs_cfg.get("hef"):
                out_name = Path(outputs_cfg["hef"]).stem
            elif self.cfg.get("parser", {}).get("net_name"):
                out_name = self.cfg["parser"]["net_name"]
            else:
                out_name = "model"

        parsed_har = out_dir / f"{out_name}.parsed.har"
        optimized_har = out_dir / f"{out_name}.optimized.har"
        hef_path = out_dir / f"{out_name}.hef"
        return out_dir, parsed_har, optimized_har, hef_path

    @staticmethod
    def _read_script(path: str | Path) -> str:
        return Path(path).read_text(encoding="utf-8")

    def _extract_onnx_io(self) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
        onnx_path = self._onnx_path()
        model = onnx.load(str(onnx_path))

        def tensor_shape(value_info) -> list[int]:
            dims = []
            for dim in value_info.type.tensor_type.shape.dim:
                if dim.dim_value > 0:
                    dims.append(dim.dim_value)
                else:
                    dims.append(1)
            return dims

        inputs = {
            node.name: tensor_shape(node)
            for node in model.graph.input
        }

        outputs = {
            node.name: tensor_shape(node)
            for node in model.graph.output
        }

        return inputs, outputs

    def _make_random_calib_dataset(self, io: tuple) -> np.ndarray:
        for _, val in io[0].items():
            h, w, c = val[-3:]
        return np.random.randint(
            0,
            256,
            size=(1024, h, w, c),
            dtype=np.uint8,
        )

    def _load_calib_dataset(self, io: tuple) -> np.ndarray:
        calib_cfg = self.cfg.get("inputs", {}).get("calibration", {}) or {}
        mode = calib_cfg.get("mode", "npy")

        if mode == "npy":
            cal_dir_raw = self.cfg.get("calibration", {}).get("directory")
            candidates: list[Path] = []
            if cal_dir_raw:
                cal_dir = self._resolve(cal_dir_raw)
                if cal_dir is not None:
                    candidates.append(cal_dir / "data.npy")
                    candidates.append(cal_dir)
            if calib_cfg.get("path"):
                resolved_cfg_path = self._resolve(calib_cfg["path"])
                if resolved_cfg_path is not None:
                    candidates.append(resolved_cfg_path)
            candidates.append(ROOT / "calibration" / "data.npy")
            candidates.append(ROOT / "calibration")

            resolved = next((c for c in candidates if c.exists()), None)
            if resolved is None:
                raise FileNotFoundError(
                    "Calibration data.npy not found in calibration/. Upload calibration images first."
                )
            if resolved.is_dir():
                data_npy = resolved / "data.npy"
                if data_npy.is_file():
                    dataset = np.load(data_npy)
                else:
                    files = sorted(resolved.glob("*.npy"))
                    if not files:
                        raise FileNotFoundError(f"No .npy calibration files found in {resolved}")
                    arrays = [np.load(f) for f in files]
                    dataset = np.concatenate(
                        [a if a.ndim == 4 else a[None] for a in arrays],
                        axis=0,
                    )
            else:
                dataset = np.load(resolved)
            return dataset

        if mode == "random":
            return self._make_random_calib_dataset(io)

        raise ValueError(f"Unsupported calibration mode: {mode}")

    def onnx2har(
        self,
        onnx_path: str | Path | None = None,
        output_har_path: str | Path | None = None,
    ) -> Path:
        _, default_parsed_har, _, _ = self._output_paths()
        onnx_path = self._resolve(onnx_path) if onnx_path else self._onnx_path()
        output_har_path = self._resolve(output_har_path) if output_har_path else default_parsed_har

        if onnx_path is None or not onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
        if output_har_path is None:
            raise ValueError("Parsed HAR output path is not configured")

        output_har_path.parent.mkdir(parents=True, exist_ok=True)

        runner = ClientRunner(hw_arch=self.cfg.get("hardware", {}).get("hw_arch", "hailo10h"))

        parser_cfg = dict(self.cfg.get("parser", {}) or {})
        model_inputs = self.cfg.get("model", {}).get("inputs") or []
        start_nodes = parser_cfg.get("start_node_names") or None
        net_input_shapes = parser_cfg.get("net_input_shapes") or None
        raw_end_nodes = parser_cfg.get("end_node_names")
        if isinstance(raw_end_nodes, str):
            end_nodes = [n.strip() for n in raw_end_nodes.split(",") if n.strip()] or None
        else:
            end_nodes = raw_end_nodes or None
        if len(model_inputs) == 1:
            inp = model_inputs[0]
            if inp.get("name") and inp.get("shape"):
                start_nodes = [inp["name"]]
                net_input_shapes = {inp["name"]: inp["shape"]}

        net_name = (
            self.cfg.get("output", {}).get("name")
            or parser_cfg.get("net_name")
            or "model"
        )

        runner.translate_onnx_model(
            str(onnx_path),
            net_name,
            start_node_names=start_nodes,
            end_node_names=end_nodes,
            net_input_shapes=net_input_shapes,
        )

        runner.save_har(str(output_har_path))
        return output_har_path

    def _extract_har_io(self, runner: ClientRunner):
        hn = runner.get_hn_dict()

        inputs = {}
        outputs = {}

        for name, layer in hn["layers"].items():
            shape = layer.get("output_shapes") or layer.get("output_shape")
            if shape is None:
                continue

            if isinstance(shape[0], list):
                shape = shape[0]

            if layer["type"] == "input_layer":
                inputs[name] = shape

            if layer.get("is_output", False):
                outputs[name] = shape

        return inputs, outputs

    def optimize_har(
        self,
        input_har_path: str | Path | None = None,
        output_har_path: str | Path | None = None,
    ) -> Path:
        _, default_parsed_har, default_optimized_har, _ = self._output_paths()
        input_har_path = self._resolve(input_har_path) if input_har_path else default_parsed_har
        output_har_path = self._resolve(output_har_path) if output_har_path else default_optimized_har

        if input_har_path is None or not input_har_path.is_file():
            raise FileNotFoundError(f"Input HAR not found: {input_har_path}")

        if output_har_path is None:
            raise ValueError("Output HAR path is not configured")

        output_har_path.parent.mkdir(parents=True, exist_ok=True)

        runner = ClientRunner(har=str(input_har_path))
        io = self._extract_har_io(runner)

        opt_cfg = self.cfg.get("optimize", {}) or {}
        script_parts: list[str] = []

        model_script_path = opt_cfg.get("model_script")
        if model_script_path:
            resolved_script_path = self._resolve(model_script_path)

            if resolved_script_path is None or not resolved_script_path.is_file():
                raise FileNotFoundError(
                    f"Model script not found: {resolved_script_path}"
                )

            script_parts.append(
                self._read_script(resolved_script_path).strip()
            )

        flavor = opt_cfg.get("flavor", {})
        if flavor:
            optimization_level = flavor.get("optimization_level", 2)
            compression_level = flavor.get("compression_level", 1)

            script_parts.append(
                "model_optimization_flavor("
                f"optimization_level={optimization_level}, "
                f"compression_level={compression_level}"
                ")"
            )

        if script_parts:
            effective_script = "\n".join(
                part for part in script_parts if part
            ) + "\n"

            runner.load_model_script(effective_script)

        calibration_dataset = self._load_calib_dataset(io)

        print(
            "Calibration dataset:",
            f"shape={calibration_dataset.shape},",
            f"dtype={calibration_dataset.dtype},",
            f"min={calibration_dataset.min()},",
            f"max={calibration_dataset.max()}",
        )

        runner.optimize(calibration_dataset)
        runner.save_har(str(output_har_path))

        return output_har_path

    def compile_har(
        self,
        input_har_path: str | Path | None = None,
        output_hef_path: str | Path | None = None,
    ) -> Path:
        _, _, default_optimized_har, default_hef = self._output_paths()
        input_har_path = self._resolve(input_har_path) if input_har_path else default_optimized_har
        output_hef_path = self._resolve(output_hef_path) if output_hef_path else default_hef

        if input_har_path is None or not input_har_path.is_file():
            raise FileNotFoundError(f"Optimized HAR not found: {input_har_path}")
        if output_hef_path is None:
            raise ValueError("Output HEF path is not configured")

        output_hef_path.parent.mkdir(parents=True, exist_ok=True)

        runner = ClientRunner(har=str(input_har_path))

        compile_cfg = self.cfg.get("compile", {}) or {}

        if compile_cfg.get("model_script"):
            runner.load_model_script(self._read_script(self._resolve(compile_cfg["model_script"])))

        elif compile_cfg.get("compiler_optimization_level"):
            runner.load_model_script(
                "performance_param("
                f"compiler_optimization_level={compile_cfg['compiler_optimization_level']}"
                ")\n"
            )

        hef = runner.compile()
        output_hef_path.write_bytes(hef)
        self.profile_har(
            har_path=input_har_path,
            hef_path=output_hef_path,
            runner=runner,
        )
        return output_hef_path

    def profile_har(
        self,
        har_path: str | Path | None = None,
        hef_path: str | Path | None = None,
        runner: ClientRunner | None = None,
    ) -> tuple[float | None, float | None]:
        """Run Hailo DFC profiler on the produced HAR/HEF and print latency (ms) and FPS."""
        try:
            active_runner = runner if runner is not None else ClientRunner(har=str(har_path))
            profile_cfg = self.cfg.get("profile", {}) or {}
            compile_cfg = self.cfg.get("compile", {}) or {}
            raw_runtime_data = profile_cfg.get("runtime_data") or compile_cfg.get("runtime_data")
            resolved_runtime_data = self._resolve(raw_runtime_data) if raw_runtime_data else None
            runtime_data_arg = (
                str(resolved_runtime_data)
                if resolved_runtime_data is not None and resolved_runtime_data.is_file()
                else None
            )
            hef_arg = (
                str(hef_path)
                if hef_path is not None and Path(hef_path).is_file()
                else None
            )
            try:
                profile_export = active_runner.profile(
                    hef_filename=hef_arg,
                    runtime_data=runtime_data_arg,
                )
            except Exception:
                fresh_runner = ClientRunner(har=str(har_path))
                profile_export = fresh_runner.profile()

            latency_ms, fps = extract_hailo_profile_metrics(profile_export)
            if latency_ms is not None and fps is not None:
                print(
                    f"Estimated latency: {latency_ms:.2f} ms | Throughput: {fps:.2f} FPS",
                    flush=True,
                )
                print(
                    f"HAILO_METRICS: latency_ms={latency_ms:.4f} fps={fps:.4f}",
                    flush=True,
                )
            else:
                print(
                    "Hailo HAR profile completed (FPS/latency not available without device runtime_data for multi-context models).",
                    flush=True,
                )
            return latency_ms, fps
        except Exception as exc:
            print(f"Warning: Skipping Hailo HAR performance profiling: {exc}", flush=True)
            return None, None

    def run_pipeline(self) -> Path:
        output_dir, parsed_har, optimized_har, hef_path = self._output_paths()
        output_dir.mkdir(parents=True, exist_ok=True)
        prev_cwd = Path.cwd()
        try:
            # Run inside output_dir so all Hailo DFC sidecar files/logs are saved alongside the final HEF binary.
            os.chdir(output_dir)
            inputs = self.cfg.get("inputs", {}) or {}
            onnx_file = self._onnx_path()

            if onnx_file:
                parsed = self.onnx2har(onnx_path=onnx_file, output_har_path=parsed_har)
                optimized = self.optimize_har(input_har_path=parsed, output_har_path=optimized_har)
                return self.compile_har(input_har_path=optimized, output_hef_path=hef_path)

            if inputs.get("har"):
                optimized = self.optimize_har(
                    input_har_path=self._resolve(inputs["har"]),
                    output_har_path=optimized_har,
                )
                return self.compile_har(input_har_path=optimized, output_hef_path=hef_path)

            if inputs.get("optimized_har"):
                return self.compile_har(
                    input_har_path=self._resolve(inputs["optimized_har"]),
                    output_hef_path=hef_path,
                )

            raise ValueError("No valid input provided: expected model.path, inputs.onnx, har, or optimized_har")
        finally:
            os.chdir(prev_cwd)
