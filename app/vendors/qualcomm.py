"""Qualcomm (QAIRT / QNN) vendor adapter."""

import os
from pathlib import Path

from app.core.model_inputs import validate_single_input
from app.core.normalization import (
    DEFAULT_NORMALIZATION_PRESET,
    normalization_config_fields,
    validate_normalization_config,
)
from app.core.onnx_profiler import onnx_docker_image
from app.vendors.base import (
    VendorAdapter,
    onnx_analytics_config_fields,
    validate_positive_analytics_int,
)


class QualcommAdapter(VendorAdapter):
    """Adapter for the Qualcomm QAIRT conversion container."""

    @property
    def name(self) -> str:
        return "Qualcomm QAIRT"

    @property
    def card_title(self) -> str:
        return "Qualcomm"

    @property
    def slug(self) -> str:
        return "qualcomm"

    @property
    def description(self) -> str:
        return "QAIRT / QNN — INT8, FP16"

    @property
    def icon(self) -> str:
        return "memory"

    @property
    def export_hint(self) -> str:
        return "Exports QNN .cpp and .bin files. Paths must be visible inside the conversion container."

    @property
    def config_fields(self) -> list[dict]:
        return [
            self.calibration_folder_field(
                "Optional folder of .png, .jpg, or .jpeg calibration images (synthetic calibration data is generated automatically if no folder is uploaded)."
            ),
            *self.preprocessing_config_fields(),
            *onnx_analytics_config_fields(),
            *normalization_config_fields(
                "calibration.normalization",
                none_warning=(
                    "No --custom_io uint8 input or normalization op will be added. "
                    "Uploaded image values remain on the [0, 255] scale after casting to the input dtype."
                ),
            ),
            *self.quantization_fields(advanced=True),
            *self.output_fields(),
        ]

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
        return os.environ.get("QAIRT_IMAGE") or "qairt-local:2.45"

    def docker_command(self, config_path: Path) -> list[str]:
        return ["python", "/workspace/cmon/app/convert.py", "--config", str(config_path)]

    def input_error(self, inputs: list[dict]) -> str | None:
        return validate_single_input(inputs, vendor_label="Qualcomm", require_4d_rgb=False)

    def config_error(self, config: dict) -> str | None:
        path_err = self.path_config_error(config)
        if path_err:
            return path_err
        prep_err = self.preprocessing_config_error(config)
        if prep_err:
            return prep_err
        quant = (config or {}).get("quantization") or {}
        w_bw = quant.get("weights_bitwidth", 8)
        a_bw = quant.get("act_bitwidth", 8)
        f_bw = quant.get("float_bitwidth", 16)
        if w_bw not in (4, 8, 16):
            return f"Qualcomm QAIRT does not support weights_bitwidth={w_bw} (expected 4, 8, or 16)."
        if a_bw not in (8, 16):
            return f"Qualcomm QAIRT does not support act_bitwidth={a_bw} (expected 8 or 16)."
        if f_bw not in (16, 32):
            return f"Qualcomm QAIRT does not support float_bitwidth={f_bw} (expected 16 or 32)."
        cal = (config or {}).get("calibration") or {}
        if isinstance(cal, dict) and "normalization" in cal:
            norm_cfg = cal.get("normalization")
            norm_err = validate_normalization_config(norm_cfg)
            if norm_err:
                return norm_err
            preset = (
                str(
                    (norm_cfg or {}).get("preset")
                    if (norm_cfg or {}).get("preset") is not None
                    else DEFAULT_NORMALIZATION_PRESET
                ).strip()
                or DEFAULT_NORMALIZATION_PRESET
            )
            input_shape = cal.get("input_shape")
            if preset != "none" and input_shape is not None:
                is_valid_4d_rgb = (
                    isinstance(input_shape, (list, tuple))
                    and len(input_shape) == 4
                    and all(not isinstance(d, bool) and isinstance(d, int) and d > 0 for d in input_shape)
                    and input_shape[0] == 1
                    and (input_shape[1] == 3 or input_shape[3] == 3)
                )
                if not is_valid_4d_rgb:
                    return (
                        "Qualcomm input normalization requires a 4D batch-1 RGB input shape "
                        "([1, 3, H, W] or [1, H, W, 3]). Set Input Normalization to 'None' for other shapes."
                    )
        analytics_cfg = (config or {}).get("analytics")
        if analytics_cfg is not None:
            if not isinstance(analytics_cfg, dict):
                return "Qualcomm 'analytics' configuration must be a YAML mapping (dict)."
            dc_err = validate_positive_analytics_int(
                analytics_cfg.get("data_count"), "analytics.data_count", "Qualcomm"
            )
            if dc_err:
                return dc_err
        return None

    def summarize_settings(self, config: dict) -> str:
        quant = (config or {}).get("quantization", {}) or {}
        parts: list[str] = []
        w_bits = quant.get("weights_bitwidth")
        a_bits = quant.get("act_bitwidth")
        f_bits = quant.get("float_bitwidth")
        if w_bits is not None and a_bits is not None:
            parts.append(f"W{w_bits}/A{a_bits}")
        if f_bits is not None:
            parts.append(f"FP{f_bits}")
        return " · ".join(parts) if parts else "Default"

    def artifact_candidates(
        self,
        out_dir: Path,
        out_name: str,
        config: dict,
    ) -> tuple[list[Path], list[Path]]:
        primary = [
            out_dir / f"{out_name}.cpp",
            out_dir / f"{out_name}.bin",
        ]
        return primary, []

    def require_all_primary_artifacts(self) -> bool:
        return True

    def format_artifact_name(self, out_name: str, existing_primary: list[Path]) -> str:
        if existing_primary:
            if len(existing_primary) > 1:
                return f"{out_name} (.cpp + .bin)"
            return existing_primary[0].name
        return f"{out_name}.cpp"
