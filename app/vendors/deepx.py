"""DEEPX (dx-com / DXNN) vendor adapter."""

from __future__ import annotations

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

DEEPX_TARGET_NPUS: list[str] = [
    "DX-M1",
]


class DeepxAdapter(VendorAdapter):
    """Adapter for the DEEPX ONNX -> .dxnn conversion container."""

    @property
    def name(self) -> str:
        return "DEEPX DX-COM"

    @property
    def card_title(self) -> str:
        return "DEEPX"

    @property
    def slug(self) -> str:
        return "deepx"

    @property
    def description(self) -> str:
        return "DX-COM / DXNN — INT8"

    @property
    def icon(self) -> str:
        return "precision_manufacturing"

    @property
    def export_hint(self) -> str:
        return "Compiles and quantizes an ONNX model into a DEEPX .dxnn NPU binary in the configured output directory."

    @property
    def requires_calibration_pngs(self) -> bool:
        return True

    @property
    def config_fields(self) -> list[dict]:
        return [
            {
                "key": "target.npu",
                "label": "Target NPU",
                "type": "select",
                "options": list(DEEPX_TARGET_NPUS),
                "default": DEEPX_TARGET_NPUS[0],
                "required": True,
                "advanced": False,
                "help": "Target DEEPX NPU processor architecture (e.g. DX-M1).",
                "section": "Target",
                "icon": "memory",
            },
            self.calibration_folder_field(
                "Optional folder of .png, .jpg, or .jpeg calibration images (synthetic calibration data is generated automatically if no folder is uploaded)."
            ),
            *self.preprocessing_config_fields(),
            *onnx_analytics_config_fields(),
            {
                "key": "calibration.method",
                "label": "Calibration Method",
                "type": "select",
                "options": ["ema", "minmax"],
                "default": "ema",
                "required": False,
                "advanced": True,
                "help": "Quantization calibration algorithm ('ema' recommended for most vision models).",
                "section": "Calibration",
                "icon": "tune",
            },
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
                    "No normalization step will be added to dx_config.json. "
                    "Only use None if your ONNX model handles raw [0, 255] input internally."
                ),
            ),
            *self.output_fields(
                "Directory where compiled .dxnn and dx_config.json artifacts are written.",
                advanced=True,
            ),
        ]

    def config_error(self, config: dict) -> str | None:
        path_err = self.path_config_error(config)
        if path_err:
            return path_err
        prep_err = self.preprocessing_config_error(config)
        if prep_err:
            return prep_err
        target = (config or {}).get("target") or {}
        npu = str(target.get("npu") or "").strip()
        if not npu:
            return "Select a DEEPX target NPU (target.npu) before exporting."
        if npu not in DEEPX_TARGET_NPUS:
            return f"Unsupported DEEPX target NPU '{npu}'. Only {', '.join(DEEPX_TARGET_NPUS)} is supported."
        cal = (config or {}).get("calibration") or {}
        method = str(cal.get("method") or "ema").strip().lower()
        if method not in ("ema", "minmax"):
            return f"Unsupported DEEPX calibration method '{method}' (expected 'ema' or 'minmax')."
        if isinstance(cal, dict) and "normalization" in cal:
            norm_err = validate_normalization_config(cal.get("normalization"))
            if norm_err:
                return norm_err
        analytics_cfg = (config or {}).get("analytics")
        if analytics_cfg is not None:
            if not isinstance(analytics_cfg, dict):
                return "DEEPX 'analytics' configuration must be a YAML mapping (dict)."
            dc_err = validate_positive_analytics_int(
                analytics_cfg.get("data_count"), "analytics.data_count", "DEEPX"
            )
            if dc_err:
                return dc_err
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
        return os.environ.get("DEEPX_IMAGE") or "deepx-local:1.0"

    def docker_command(self, config_path: Path) -> list[str]:
        return ["python3", "-m", "app.convert", "--config", str(config_path)]

    def input_error(self, inputs: list[dict]) -> str | None:
        return validate_single_input(inputs, vendor_label="DEEPX", require_4d_rgb=True)

    def summarize_settings(self, config: dict) -> str:
        cfg = config or {}
        target_cfg = cfg.get("target", {}) or {}
        cal_cfg = cfg.get("calibration", {}) or {}
        parts: list[str] = [
            str(target_cfg.get("npu") or "DX-M1"),
            "INT8",
        ]
        if cal_cfg.get("method"):
            parts.append(str(cal_cfg["method"]).upper())
        return " · ".join(parts)

    def artifact_candidates(
        self,
        out_dir: Path,
        out_name: str,
        config: dict,
    ) -> tuple[list[Path], list[Path]]:
        primary = [out_dir / f"{out_name}.dxnn"]
        companion = [out_dir / "dx_config.json"]
        return primary, companion

    def format_artifact_name(self, out_name: str, existing_primary: list[Path]) -> str:
        if existing_primary:
            return existing_primary[0].name
        return f"{out_name}.dxnn"
