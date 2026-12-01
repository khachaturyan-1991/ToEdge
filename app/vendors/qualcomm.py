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
                "Optional folder of .png, .jpg, or .jpeg calibration images (synthetic calibration data is generated automatically if no folder is uploaded)."
            ),
            *self.quantization_fields(advanced=True),
            *self.output_fields(advanced=True),
        ]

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
