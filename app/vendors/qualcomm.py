"""Qualcomm (QAIRT / QNN) vendor adapter."""

from pathlib import Path

from app.vendors.base import VendorAdapter

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class QualcommAdapter(VendorAdapter):
    """Adapter for the existing Qualcomm QAIRT conversion container."""

    @property
    def name(self) -> str:
        return "Qualcomm QAIRT"

    @property
    def slug(self) -> str:
        return "qualcomm"

    @property
    def config_template_path(self) -> Path:
        return PROJECT_ROOT / "config_templates" / "qualcomm.yaml"

    @property
    def active_config_path(self) -> Path:
        """Path to the live config consumed by the conversion container."""
        return PROJECT_ROOT / "vendor_containers" / "qualcomm" / "cmon" / "config.yaml"

    @property
    def config_fields(self) -> list[dict]:
        return [
            # ── Calibration ──
            {
                "key": "calibration.directory",
                "label": "Calibration Directory",
                "type": "folder",
                "help": "Select a folder containing .png, .jpg, or .jpeg calibration images to convert to .npy in calibration/.",
                "section": "Calibration",
                "icon": "tune",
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
                "help": "Directory where compiled artifacts are written.",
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
        return "qairt-local:2.45"

    def docker_volumes(self, job_dir: Path) -> dict:
        cmon = PROJECT_ROOT / "vendor_containers" / "qualcomm" / "cmon"
        return {
            str(cmon): {"bind": "/workspace/cmon", "mode": "rw"},
        }

    def docker_command(self, config_path: Path) -> list[str]:
        return ["python", "/workspace/cmon/app/convert.py", "--config", str(config_path)]

    def input_error(self, inputs: list[dict]) -> str | None:
        from app.core.model_inputs import static_input_error
        error = static_input_error(inputs)
        if error:
            return error
        if len(inputs) != 1:
            return ('This model has multiple inputs. All input metadata has been saved, but the existing '
                    'Qualcomm calibration scripts support only one input. Export is disabled.')
        if not inputs[0]['shape']:
            return 'The existing Qualcomm calibration script does not support scalar inputs.'
        if inputs[0]['dtype'] not in ('float32', 'float16'):
            return f"The existing Qualcomm calibration script does not support {inputs[0]['dtype']} inputs."
        return None
