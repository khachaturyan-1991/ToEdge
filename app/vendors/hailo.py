"""Hailo (Dataflow Compiler) vendor adapter."""

import os
from pathlib import Path

from app.core.calibration_pipeline import CalibrationFormat
from app.core.model_inputs import validate_single_input
from app.vendors.base import VendorAdapter


class HailoAdapter(VendorAdapter):
    """Adapter for the Hailo Dataflow Compiler conversion container."""

    @property
    def name(self) -> str:
        return "Hailo DFC"

    @property
    def card_title(self) -> str:
        return "Hailo"

    @property
    def slug(self) -> str:
        return "hailo"

    @property
    def description(self) -> str:
        return "Dataflow Compiler — HEF"

    @property
    def icon(self) -> str:
        return "developer_board"

    @property
    def export_hint(self) -> str:
        return "Exports Hailo .har, .hef, and companion artifacts into the configured output directory."

    @property
    def calibration_format(self) -> CalibrationFormat:
        return "stacked_nhwc_uint8"

    @property
    def max_calibration_samples(self) -> int:
        return 1024

    @property
    def config_fields(self) -> list[dict]:
        return [
            self.calibration_folder_field(
                "Select a folder containing .png, .jpg, or .jpeg calibration images to compress into calibration/data.npy."
            ),
            {
                "key": "optimize.model_script",
                "label": "Model Script (.alls)",
                "type": "file",
                "accept": ".alls",
                "dest": "model_script.alls",
                "help": "Upload a Hailo model script (.alls) for optimization and quantization.",
                "section": "Calibration",
                "icon": "description",
            },
            {
                "key": "parser.end_node_names",
                "label": "End Node Names",
                "type": "text",
                "optional": True,
                "help": "Optional JSON list or comma-separated output node names (leave empty to use model outputs).",
                "section": "Parser",
                "icon": "account_tree",
            },
            *self.quantization_fields(),
            *self.output_fields(
                "Directory where compiled artifacts (.har, .hef, logs) are written."
            ),
        ]

    def sync_config_with_inputs(self, config: dict, model_path: str, inputs: list[dict]) -> dict:
        updated = super().sync_config_with_inputs(config, model_path, inputs)
        if isinstance(updated.get("inputs"), dict):
            updated["inputs"]["onnx"] = model_path
        if isinstance(updated.get("parser"), dict) and len(inputs) == 1:
            inp = inputs[0]
            updated["parser"]["start_node_names"] = [inp["name"]]
            updated["parser"]["net_input_shapes"] = {inp["name"]: inp["shape"]}
        return updated

    def prepare_calibration(self, config: dict, dest_dir: Path | None = None) -> int:
        if isinstance(config.get("inputs"), dict) and isinstance(config["inputs"].get("calibration"), dict):
            config["inputs"]["calibration"]["path"] = "calibration/data.npy"
        return super().prepare_calibration(config, dest_dir=dest_dir)

    def docker_image(self) -> str:
        return os.environ.get("HAILO_IMAGE") or "hailo-local:5.3"

    def docker_command(self, config_path: Path) -> list[str]:
        return ["python3", "-m", "app.main", "--config", str(config_path)]

    def input_error(self, inputs: list[dict]) -> str | None:
        return validate_single_input(inputs, vendor_label="Hailo", require_4d_rgb=True)
