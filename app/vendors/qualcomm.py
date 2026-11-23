"""Qualcomm (QAIRT / QNN) vendor adapter."""

import os
from pathlib import Path

from app.core.model_inputs import validate_single_input
from app.vendors.base import VendorAdapter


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
                "Select a folder containing .png, .jpg, or .jpeg calibration images to convert to .npy in calibration/."
            ),
            *self.quantization_fields(),
            *self.output_fields(),
        ]

    def docker_image(self) -> str:
        return os.environ.get("QAIRT_IMAGE") or "qairt-local:2.45"

    def docker_command(self, config_path: Path) -> list[str]:
        return ["python", "/workspace/cmon/app/convert.py", "--config", str(config_path)]

    def input_error(self, inputs: list[dict]) -> str | None:
        return validate_single_input(inputs, vendor_label="Qualcomm", require_4d_rgb=False)
