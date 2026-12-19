"""NXP (eIQ / LiteRT / TFLite) vendor adapter."""

import os
from pathlib import Path

from app.core.calibration_pipeline import (
    DEFAULT_PREPROCESSING_CONFIG,
    generate_calibration_dataset,
    resolve_target_hw_dtype_and_layout,
)
from app.core.image_builder import (
    DEFAULT_NXP_NEUTRON_SDK_VERSION,
    NXP_NEUTRON_SDK_VERSIONS,
)
from app.core.model_inputs import extract_shape_hw_and_layout, validate_single_input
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


class NxpAdapter(VendorAdapter):
    """Adapter for the NXP ONNX -> TFLite conversion container."""

    @property
    def name(self) -> str:
        return "NXP eIQ"

    @property
    def card_title(self) -> str:
        return "NXP"

    @property
    def slug(self) -> str:
        return "nxp"

    @property
    def description(self) -> str:
        return "eIQ / LiteRT — INT8, FP16"

    @property
    def icon(self) -> str:
        return "settings_input_component"

    @property
    def export_hint(self) -> str:
        return "Exports quantized .tflite (LiteRT) and SavedModel artifacts into the configured output directory (compiles with eIQ Neutron for imx95)."

    @property
    def config_fields(self) -> list[dict]:
        return [
            {
                "key": "target.soc",
                "label": "Target SoC",
                "type": "select",
                "options": ["imx8mp", "imx95"],
                "default": "imx95",
                "required": False,
                "advanced": False,
                "help": "Target NXP SoC: imx8mp exports generic quantized .tflite; imx95 compiles INT8 .tflite for the eIQ Neutron NPU.",
                "section": "Target",
                "icon": "memory",
            },
            {
                "key": "target.runtime_profile",
                "label": "Neutron SDK / BSP",
                "type": "select",
                "options": list(NXP_NEUTRON_SDK_VERSIONS),
                "option_labels": {
                    "3.1.1": "Neutron SDK 3.1.1 (Yocto BSP matrix-verified)",
                    "3.3.0": "Neutron SDK 3.3.0 (Latest — requires 3.3.0 board runtime)",
                },
                "default": DEFAULT_NXP_NEUTRON_SDK_VERSION,
                "required": False,
                "advanced": False,
                "visible_when": ("target.soc", "imx95"),
                "help": "Selects the eiq-neutron-sdk container version matching your i.MX 95 board BSP runtime.",
                "section": "Target",
                "icon": "memory",
            },
            self.calibration_folder_field(
                "Optional folder of .png, .jpg, or .jpeg calibration images (synthetic calibration data is generated automatically if no folder is uploaded)."
            ),
            *self.preprocessing_config_fields(),
            {
                "key": "calibration.num_samples",
                "label": "Calibration Samples",
                "type": "number",
                "default": 100,
                "min": 1,
                "max": 1024,
                "step": 1,
                "required": False,
                "advanced": True,
                "help": "Maximum number of uploaded calibration images used for INT8 quantization (1–1024). Synthetic fallback stays at 32 samples.",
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
            *onnx_analytics_config_fields(),
            {
                "key": "quantization.weights_bitwidth",
                "label": "Weights Bitwidth",
                "type": "select",
                "options": [8, 16],
                "default": 8,
                "required": False,
                "advanced": True,
                "help": "Bit-width for weight quantization (8 for INT8, 16 for FP16; must match Activation Bitwidth).",
                "section": "Quantization",
                "icon": "compress",
            },
            {
                "key": "quantization.act_bitwidth",
                "label": "Activation Bitwidth",
                "type": "select",
                "options": [8, 16],
                "default": 8,
                "required": False,
                "advanced": True,
                "help": "Bit-width for activation quantization (8 for INT8, 16 for FP16; must match Weights Bitwidth).",
                "section": "Quantization",
                "icon": "compress",
            },
            *self.output_fields(),
        ]

    def config_error(self, config: dict) -> str | None:
        path_err = self.path_config_error(config)
        if path_err:
            return path_err
        prep_err = self.preprocessing_config_error(config)
        if prep_err:
            return prep_err
        cal = (config or {}).get("calibration")
        if isinstance(cal, dict):
            if "num_samples" in cal and cal.get("num_samples") is not None:
                raw_num = cal.get("num_samples")
                if isinstance(raw_num, bool):
                    return "NXP 'calibration.num_samples' must be an integer between 1 and 1024."
                try:
                    if isinstance(raw_num, float) and not raw_num.is_integer():
                        raise ValueError("non-integer float")
                    num_samples = int(raw_num)
                except (TypeError, ValueError):
                    return "NXP 'calibration.num_samples' must be an integer between 1 and 1024."
                if not (1 <= num_samples <= 1024):
                    return f"NXP 'calibration.num_samples' must be between 1 and 1024; got {num_samples}."
            if "normalization" in cal:
                norm_err = validate_normalization_config(cal.get("normalization"))
                if norm_err:
                    return norm_err
        target = (config or {}).get("target") or {}
        soc = str(target.get("soc") or "imx95").strip().lower()
        if soc not in ("imx8mp", "imx95"):
            return f"Unsupported NXP Target SoC '{soc}'. Select 'imx8mp' or 'imx95'."
        quant = (config or {}).get("quantization") or {}
        w_bw = quant.get("weights_bitwidth", 8)
        a_bw = quant.get("act_bitwidth", 8)
        if (w_bw, a_bw) not in ((8, 8), (16, 16)):
            return (
                f"NXP eIQ / LiteRT converter does not support W{w_bw}/A{a_bw}. "
                "Select W8/A8 (full INT8) or W16/A16 (FP16)."
            )
        if soc == "imx95":
            raw_profile = target.get("runtime_profile")
            profile = str(raw_profile if raw_profile is not None else DEFAULT_NXP_NEUTRON_SDK_VERSION).strip()
            if profile not in NXP_NEUTRON_SDK_VERSIONS:
                return (
                    f"Unsupported NXP i.MX 95 Neutron SDK profile '{profile}'. "
                    f"Select one of: {', '.join(NXP_NEUTRON_SDK_VERSIONS)}."
                )
            if (w_bw, a_bw) != (8, 8):
                return (
                    "NXP i.MX 95 (eIQ Neutron NPU) requires full INT8 quantization (W8/A8). "
                    "Select W8/A8 or switch Target SoC to 'imx8mp' for FP16."
                )
        analytics_cfg = (config or {}).get("analytics")
        if analytics_cfg is not None:
            if not isinstance(analytics_cfg, dict):
                return "NXP 'analytics' configuration must be a YAML mapping (dict)."
            dc_err = validate_positive_analytics_int(
                analytics_cfg.get("data_count"), "analytics.data_count", "NXP"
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

    def prepare_calibration(self, config: dict, dest_dir: Path | None = None) -> int:
        cal_dir = dest_dir or (self.cmon_dir / "calibration")
        images_dir = cal_dir / "images"
        target_h, target_w, dtype, layout = resolve_target_hw_dtype_and_layout(config, self.cmon_dir)
        cal_cfg = (config or {}).get("calibration") or {}
        prep_cfg = cal_cfg.get("preprocessing") if isinstance(cal_cfg, dict) else None
        prep = prep_cfg if isinstance(prep_cfg, dict) else {}
        norm_cfg = cal_cfg.get("normalization") if isinstance(cal_cfg, dict) else None
        raw_num = cal_cfg.get("num_samples") if isinstance(cal_cfg, dict) else None
        max_samples = int(raw_num) if raw_num is not None else self.max_calibration_samples
        return generate_calibration_dataset(
            images_dir=images_dir,
            output_dir=cal_dir,
            target_h=target_h,
            target_w=target_w,
            dtype=dtype,
            fmt=self.calibration_format,
            max_samples=max_samples,
            overwrite=True,
            layout=layout,
            use_cache=True,
            resize_strategy=str(prep.get("resize_strategy") or DEFAULT_PREPROCESSING_CONFIG["resize_strategy"]),
            interpolation=str(prep.get("interpolation") or DEFAULT_PREPROCESSING_CONFIG["interpolation"]),
            pad_value=int(prep["pad_value"]) if prep.get("pad_value") is not None else int(DEFAULT_PREPROCESSING_CONFIG["pad_value"]),
            pad_position=str(prep.get("pad_position") or DEFAULT_PREPROCESSING_CONFIG["pad_position"]),
            color_format=str(prep.get("color_format") or DEFAULT_PREPROCESSING_CONFIG["color_format"]),
            normalization=norm_cfg if isinstance(norm_cfg, dict) else None,
        )

    @property
    def synthetic_calibration_uses_num_samples(self) -> bool:
        return False

    def docker_image(self) -> str:
        return os.environ.get("NXP_IMAGE") or f"nxp-local:{DEFAULT_NXP_NEUTRON_SDK_VERSION}"

    def resolve_docker_image(self, config: dict | None = None) -> str:
        if isinstance(config, dict):
            target = config.get("target") or {}
            soc = str(target.get("soc") or "imx95").strip().lower()
            if soc == "imx95":
                raw_profile = target.get("runtime_profile")
                profile = str(raw_profile if raw_profile is not None else DEFAULT_NXP_NEUTRON_SDK_VERSION).strip()
                if profile in NXP_NEUTRON_SDK_VERSIONS:
                    return self.image_for_version(profile)
        return super().resolve_docker_image(config)

    def docker_command(self, config_path: Path) -> list[str]:
        return ["python", "/workspace/cmon/app/convert.py", "--config", str(config_path)]

    def input_error(self, inputs: list[dict]) -> str | None:
        return validate_single_input(inputs, vendor_label="NXP", require_4d_rgb=True)

    def sync_config_with_inputs(self, config: dict, model_path: str, inputs: list[dict]) -> dict:
        updated = super().sync_config_with_inputs(config, model_path, inputs)
        if inputs:
            try:
                _, _, layout = extract_shape_hw_and_layout(inputs[0].get("shape"))
                updated.setdefault("calibration", {})["layout"] = layout
            except ValueError:
                pass
        return updated

    def summarize_settings(self, config: dict) -> str:
        cfg = config or {}
        quant = cfg.get("quantization", {}) or {}
        parts: list[str] = []
        if cfg.get("quantization_weights"):
            parts.append(str(cfg["quantization_weights"]).upper())
        else:
            w_bits = quant.get("weights_bitwidth")
            a_bits = quant.get("act_bitwidth")
            if (w_bits, a_bits) == (8, 8):
                parts.append("INT8 (W8/A8)")
            elif (w_bits, a_bits) == (16, 16):
                parts.append("FP16 (W16/A16)")
            elif w_bits is not None and a_bits is not None:
                parts.append(f"W{w_bits}/A{a_bits}")
        target_cfg = cfg.get("target", {}) or {}
        target = target_cfg.get("soc") or (cfg.get("hardware", {}) or {}).get("soc")
        if target:
            parts.append(str(target))
            if str(target).strip().lower() == "imx95":
                profile = str(target_cfg.get("runtime_profile") or "").strip()
                if profile:
                    parts.append(f"Neutron {profile}")
        return " · ".join(parts) if parts else "Default"

    def artifact_candidates(
        self,
        out_dir: Path,
        out_name: str,
        config: dict,
    ) -> tuple[list[Path], list[Path]]:
        return [out_dir / f"{out_name}.tflite"], [out_dir / f"{out_name}_deployment.json"]

    def format_artifact_name(self, out_name: str, existing_primary: list[Path]) -> str:
        if existing_primary:
            return existing_primary[0].name
        return f"{out_name}.tflite"
