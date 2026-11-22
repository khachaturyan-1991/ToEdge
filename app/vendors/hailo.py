"""Hailo (Dataflow Compiler) vendor adapter."""

from pathlib import Path

from app.vendors.base import VendorAdapter

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class HailoAdapter(VendorAdapter):
    """Adapter for the Hailo Dataflow Compiler conversion container."""

    @property
    def name(self) -> str:
        return "Hailo DFC"

    @property
    def slug(self) -> str:
        return "hailo"

    @property
    def config_template_path(self) -> Path:
        return PROJECT_ROOT / "config_templates" / "hailo.yaml"

    @property
    def active_config_path(self) -> Path:
        """Path to the live config consumed by the Hailo conversion container."""
        return PROJECT_ROOT / "vendor_containers" / "hailo" / "cmon" / "config.yaml"

    @property
    def config_fields(self) -> list[dict]:
        return [
            # ── Calibration ──
            {
                "key": "calibration.directory",
                "label": "Calibration Directory",
                "type": "folder",
                "help": "Select a folder containing .png, .jpg, or .jpeg calibration images to compress into calibration/data.npy.",
                "section": "Calibration",
                "icon": "tune",
            },
            # ── Model Script (.alls) ──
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
            # ── Quantization ──
            {
                "key": "quantization.weights_bitwidth",
                "label": "Weights Bitwidth",
                "type": "select",
                "options": [4, 8, 16],
                "help": "Bit-width for weight quantization.",
                "section": "Quantization",
                "icon": "compress",
            },
            {
                "key": "quantization.act_bitwidth",
                "label": "Activation Bitwidth",
                "type": "select",
                "options": [8, 16],
                "help": "Bit-width for activation quantization.",
                "section": "Quantization",
                "icon": "compress",
            },
            {
                "key": "quantization.float_bitwidth",
                "label": "Float Fallback Bitwidth",
                "type": "select",
                "options": [16, 32],
                "help": "Bit-width for layers kept in floating point.",
                "section": "Quantization",
                "icon": "compress",
            },
            # ── Output ──
            {
                "key": "output.directory",
                "label": "Output Directory",
                "type": "text",
                "help": "Directory where compiled artifacts (.har, .hef, logs) are written.",
                "section": "Output",
                "icon": "folder_open",
            },
            {
                "key": "output.name",
                "label": "Output Name",
                "type": "text",
                "help": "Base filename for the generated model.",
                "section": "Output",
                "icon": "folder_open",
            },
        ]

    def docker_image(self) -> str:
        return "hailo-local:5.3"

    def docker_volumes(self, job_dir: Path) -> dict:
        cmon = PROJECT_ROOT / "vendor_containers" / "hailo" / "cmon"
        return {
            str(cmon): {"bind": "/workspace/cmon", "mode": "rw"},
        }

    def docker_command(self, config_path: Path) -> list[str]:
        return ["python3", "-m", "app.main", "--config", str(config_path)]

    def input_error(self, inputs: list[dict]) -> str | None:
        from app.core.model_inputs import static_input_error

        error = static_input_error(inputs)
        if error:
            return error
        if len(inputs) != 1:
            return (
                "This model has multiple inputs. All input metadata has been saved, "
                "but the Hailo calibration script supports only one input. Export is disabled."
            )
        shape = inputs[0]["shape"]
        if not shape or len(shape) != 4 or shape[0] != 1 or (shape[1] != 3 and shape[3] != 3):
            return "Hailo image calibration requires a 4D RGB input shape ([1, 3, H, W] or [1, H, W, 3])."
        if inputs[0]["dtype"] not in ("float32", "float16"):
            return f"Hailo conversion does not support {inputs[0]['dtype']} inputs."
        return None
