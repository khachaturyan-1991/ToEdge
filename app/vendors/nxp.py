"""NXP (eIQ / LiteRT / TFLite) vendor adapter."""

import os
from pathlib import Path

from app.core.model_inputs import validate_single_input
from app.vendors.base import VendorAdapter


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
        return "Exports quantized .tflite (LiteRT) and SavedModel artifacts into the configured output directory."

    @property
    def config_fields(self) -> list[dict]:
        return [
            self.calibration_folder_field(
                "Select a folder containing .png, .jpg, or .jpeg calibration images for TFLite INT8 quantization."
            ),
            {
                "key": "quantization.weights_bitwidth",
                "label": "Weights Bitwidth",
                "type": "select",
                "options": [8, 16],
                "default": 8,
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
                "help": "Bit-width for activation quantization (8 for INT8, 16 for FP16; must match Weights Bitwidth).",
                "section": "Quantization",
                "icon": "compress",
            },
            *self.output_fields(
                "Directory where compiled .tflite and SavedModel artifacts are written."
            ),
        ]

    def config_error(self, config: dict) -> str | None:
        path_err = self.path_config_error(config)
        if path_err:
            return path_err
        quant = (config or {}).get("quantization") or {}
        w_bw = quant.get("weights_bitwidth", 8)
        a_bw = quant.get("act_bitwidth", 8)
        if (w_bw, a_bw) not in ((8, 8), (16, 16)):
            return (
                f"NXP eIQ / LiteRT converter does not support W{w_bw}/A{a_bw}. "
                "Select W8/A8 (full INT8) or W16/A16 (FP16)."
            )
        return None

    def docker_image(self) -> str:
        return os.environ.get("NXP_IMAGE") or "nxp-local:1.0"

    def docker_command(self, config_path: Path) -> list[str]:
        return ["python", "/workspace/cmon/app/convert.py", "--config", str(config_path)]

    def input_error(self, inputs: list[dict]) -> str | None:
        return validate_single_input(inputs, vendor_label="NXP", require_4d_rgb=True)
