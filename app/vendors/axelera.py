"""Axelera Metis (Voyager SDK / .axm) vendor adapter."""

from __future__ import annotations

import math
import os
from pathlib import Path

from app.core.model_inputs import validate_single_input
from app.core.normalization import (
    normalization_config_fields,
    validate_normalization_config,
)
from app.core.onnx_profiler import onnx_docker_image
from app.vendors.base import (
    VendorAdapter,
    onnx_analytics_config_fields,
    validate_positive_analytics_int,
)

AXELERA_AIPU_CORES: list[int] = [1, 2, 3, 4]


def _on_aipu_cores_change(val: object) -> dict[str, object]:
    if isinstance(val, bool):
        return {}
    try:
        cores = int(val)
        if isinstance(val, float) and not val.is_integer():
            return {}
    except (TypeError, ValueError):
        return {}
    if cores in AXELERA_AIPU_CORES:
        return {"target.resources_used": round(cores * 0.25, 2)}
    return {}


class AxeleraAdapter(VendorAdapter):
    """Adapter for the Axelera Metis (Voyager SDK) ONNX -> .axm conversion container."""

    @property
    def name(self) -> str:
        return "Axelera Metis (Voyager SDK)"

    @property
    def card_title(self) -> str:
        return "Axelera"

    @property
    def slug(self) -> str:
        return "axelera"

    @property
    def description(self) -> str:
        return "Metis AIPU / .axm — INT8"

    @property
    def icon(self) -> str:
        return "memory"

    @property
    def export_hint(self) -> str:
        return "Quantizes and compiles an ONNX model into an Axelera Metis .axm binary in the configured output directory."

    @property
    def config_fields(self) -> list[dict]:
        return [
            {
                "key": "target.aipu_cores_used",
                "label": "AIPU Cores Used",
                "type": "select",
                "options": list(AXELERA_AIPU_CORES),
                "default": 1,
                "required": True,
                "advanced": False,
                "on_change_updates": _on_aipu_cores_change,
                "help": "Number of Metis AIPU cores allocated to the compiled model (1–4).",
                "section": "Target",
                "icon": "memory",
            },
            {
                "key": "target.resources_used",
                "label": "Resources Used",
                "type": "number",
                "default": 0.25,
                "min": 0.05,
                "max": 1.0,
                "step": 0.05,
                "required": True,
                "advanced": True,
                "help": (
                    "Fraction of total Metis device memory/resources allocated "
                    "(in multiples of 0.25, e.g., 0.25 per core, 0.0 < resources_used <= 1.0)."
                ),
                "section": "Target",
                "icon": "memory",
            },
            self.calibration_folder_field(
                "Optional folder of .png, .jpg, or .jpeg calibration images (synthetic calibration data is generated automatically if no folder is uploaded)."
            ),
            *self.preprocessing_config_fields(),
            *onnx_analytics_config_fields(),
            {
                "key": "calibration.num_samples",
                "label": "Calibration Samples",
                "type": "number",
                "default": 32,
                "required": False,
                "advanced": True,
                "help": "Number of calibration images sampled during INT8 quantization.",
                "section": "Calibration",
                "icon": "tune",
            },
            *normalization_config_fields(
                "calibration.normalization",
                none_warning=(
                    "No normalization will be applied to calibration images. "
                    "Only use None if your ONNX model handles raw [0, 255] input internally."
                ),
            ),
            *self.output_fields(),
        ]

    def config_error(self, config: dict) -> str | None:
        path_err = self.path_config_error(config)
        if path_err:
            return path_err
        prep_err = self.preprocessing_config_error(config)
        if prep_err:
            return prep_err

        target = (config or {}).get("target")
        if target is not None and not isinstance(target, dict):
            return "Axelera 'target' configuration must be a YAML mapping (dict)."
        target_cfg = target or {}

        raw_cores = target_cfg.get("aipu_cores_used", 1)
        if isinstance(raw_cores, bool):
            return "Axelera 'target.aipu_cores_used' must be an integer between 1 and 4."
        try:
            cores = int(raw_cores)
            if isinstance(raw_cores, float) and not raw_cores.is_integer():
                raise ValueError("non-integer float")
        except (TypeError, ValueError):
            return "Axelera 'target.aipu_cores_used' must be an integer between 1 and 4."
        if cores not in AXELERA_AIPU_CORES:
            return f"Unsupported Axelera 'target.aipu_cores_used' value {cores} (expected 1, 2, 3, or 4)."

        raw_res = target_cfg.get("resources_used", 0.25)
        if isinstance(raw_res, bool):
            return "Axelera 'target.resources_used' must be one of 0.25, 0.5, 0.75, or 1.0."
        try:
            res = float(raw_res)
        except (TypeError, ValueError):
            return "Axelera 'target.resources_used' must be one of 0.25, 0.5, 0.75, or 1.0."
        valid_res_steps = (0.25, 0.5, 0.75, 1.0)
        if not math.isfinite(res) or not any(math.isclose(res, step, abs_tol=1e-9) for step in valid_res_steps):
            return (
                f"Axelera 'target.resources_used' must be a multiple of 0.25 "
                f"(0.25, 0.5, 0.75, or 1.0); got {raw_res!r}."
            )

        cal = (config or {}).get("calibration")
        if cal is not None and not isinstance(cal, dict):
            return "Axelera 'calibration' configuration must be a YAML mapping (dict)."
        cal_cfg = cal or {}

        if "num_samples" in cal_cfg and cal_cfg.get("num_samples") is not None:
            raw_num = cal_cfg.get("num_samples")
            if isinstance(raw_num, bool):
                return "Axelera 'calibration.num_samples' must be an integer >= 1."
            try:
                if isinstance(raw_num, float) and not raw_num.is_integer():
                    raise ValueError("non-integer float")
                num_samples = int(raw_num)
            except (TypeError, ValueError):
                return "Axelera 'calibration.num_samples' must be an integer >= 1."
            if num_samples < 1:
                return "Axelera 'calibration.num_samples' must be >= 1."

        if "normalization" in cal_cfg:
            norm_err = validate_normalization_config(cal_cfg.get("normalization"))
            if norm_err:
                return norm_err

        analytics_cfg = (config or {}).get("analytics")
        if analytics_cfg is not None:
            if not isinstance(analytics_cfg, dict):
                return "Axelera 'analytics' configuration must be a YAML mapping (dict)."
            dc_err = validate_positive_analytics_int(
                analytics_cfg.get("data_count"), "analytics.data_count", "Axelera"
            )
            if dc_err:
                return dc_err

        return None

    def validate_config(self, config: dict) -> str | None:
        """Validate `config` (including `model.inputs` via `validate_single_input` when present)."""
        err = self.config_error(config)
        if err:
            return err
        model_cfg = (config or {}).get("model")
        if isinstance(model_cfg, dict) and "inputs" in model_cfg and model_cfg.get("inputs") is not None:
            inp_err = self.input_error(model_cfg.get("inputs") or [])
            if inp_err:
                return inp_err
        return None

    @property
    def supports_analytics(self) -> bool:
        return True

    def analytics_docker_image(self) -> str:
        return onnx_docker_image()

    def analytics_docker_command(self, config_path: Path) -> list[str]:
        return ["python", "/opt/onnx_profiler/app/sensitivity.py", "--config", str(config_path)]

    def analytics_report_path(self, config: dict) -> Path:
        return self._resolve_analytics_output_file(config, "analytics_report.html")

    def analytics_summary_path(self, config: dict) -> Path:
        return self._resolve_analytics_output_file(config, "analytics_summary.json")

    def docker_image(self) -> str:
        return os.environ.get("AXELERA_IMAGE") or "axelera-local:1.9.0"

    def docker_command(self, config_path: Path) -> list[str]:
        return ["python3", "/workspace/cmon/app/convert.py", "--config", str(config_path)]

    def input_error(self, inputs: list[dict]) -> str | None:
        return validate_single_input(inputs, vendor_label="Axelera", require_4d_rgb=True)

    def summarize_settings(self, config: dict) -> str:
        cfg = config or {}
        target_cfg = cfg.get("target") or {}
        try:
            cores = int(target_cfg.get("aipu_cores_used", 1))
        except (TypeError, ValueError):
            cores = 1
        try:
            res = float(target_cfg.get("resources_used", 0.25))
        except (TypeError, ValueError):
            res = 0.25
        core_lbl = f"{cores} core" if cores == 1 else f"{cores} cores"
        return f"Metis ({core_lbl}, {res:g} res) · INT8"

    def artifact_candidates(
        self,
        out_dir: Path,
        out_name: str,
        config: dict,
    ) -> tuple[list[Path], list[Path]]:
        primary = [out_dir / f"{out_name}.axm"]
        companion = [out_dir / "compiler_config_final.toml"]
        return primary, companion

    def format_artifact_name(self, out_name: str, existing_primary: list[Path]) -> str:
        if existing_primary:
            return existing_primary[0].name
        return f"{out_name}.axm"
