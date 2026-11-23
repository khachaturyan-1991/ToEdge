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
                "Select a folder containing .png, .jpg, or .jpeg calibration images for TFLite quantization."
            ),
            *self.quantization_fields(),
            *self.output_fields(
                "Directory where compiled .tflite and SavedModel artifacts are written."
            ),
        ]

    def docker_image(self) -> str:
        return os.environ.get("NXP_IMAGE") or "nxp-local:1.0"

    def docker_command(self, config_path: Path) -> list[str]:
        return ["python", "/workspace/cmon/app/convert.py", "--config", str(config_path)]

    def input_error(self, inputs: list[dict]) -> str | None:
        return validate_single_input(inputs, vendor_label="NXP", require_4d_rgb=True)
