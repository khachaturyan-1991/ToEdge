"""Qualcomm AI Hub (qai-hub) vendor adapter."""

from __future__ import annotations

import os
from pathlib import Path

from app.core.model_inputs import validate_single_input
from app.vendors.base import VendorAdapter

QAIHUB_TOKEN_VOLUME = "qaihub_config"

QAIHUB_TARGET_DEVICES: list[str] = [
    "Samsung Galaxy S24 (Family)",
    "Samsung Galaxy S24 Ultra",
    "Samsung Galaxy S25 (Family)",
    "Samsung Galaxy S26 (Family)",
    "Samsung Galaxy S23 (Family)",
    "Snapdragon X Elite CRD",
    "Snapdragon X Plus 8-Core CRD",
    "Snapdragon X2 Elite CRD",
    "Snapdragon 8 Elite Gen 6 QRD",
    "QCS8550 (Proxy)",
    "Dragonwing RB3 Gen 2 Vision Kit",
    "Dragonwing IQ-9075 EVK",
    "Dragonwing Q-6690 MTP",
    "SA8295P ADP",
    "SA8775P ADP",
    "Arduino VENTUNO Q",
]


class QaiHubAdapter(VendorAdapter):
    """Adapter for the Qualcomm AI Hub (qai-hub) conversion & profiling container."""

    @property
    def name(self) -> str:
        return "Qualcomm AI Hub"

    @property
    def card_title(self) -> str:
        return "Qualcomm AI Hub"

    @property
    def slug(self) -> str:
        return "qaihub"

    @property
    def description(self) -> str:
        return "AI Hub Cloud — QNN, TFLite, ONNX"

    @property
    def icon(self) -> str:
        return "cloud_upload"

    @property
    def export_hint(self) -> str:
        return "Submits and downloads compiled/profiled artifacts from Qualcomm AI Hub into the configured output directory."

    @property
    def uses_local_calibration(self) -> bool:
        return False

    @property
    def config_fields(self) -> list[dict]:
        return [
            {
                "key": "target.device",
                "label": "Target Device",
                "visible_when": lambda cfg: not str((cfg.get("target") or {}).get("chipset") or "").strip(),
                "type": "select",
                "options": list(QAIHUB_TARGET_DEVICES),
                "default": QAIHUB_TARGET_DEVICES[0],
                "required": True,
                "advanced": False,
                "help": "Qualcomm AI Hub target device for cloud compilation.",
                "section": "Target",
                "icon": "smartphone",
            },
            {
                "key": "target.os",
                "label": "Target OS Version",
                "type": "text",
                "default": "",
                "optional": True,
                "required": False,
                "advanced": True,
                "help": "Optional target OS version (e.g. '14' for Android 14; leave empty for device default).",
                "section": "Target",
                "icon": "settings",
            },
            {
                "key": "target.chipset",
                "label": "Target Chipset",
                "type": "text",
                "default": "",
                "optional": True,
                "required": False,
                "advanced": True,
                "help": "A chipset replaces the device name. The OS filter still applies. Clear to select a device.",
                "section": "Target",
                "icon": "memory",
            },
            {
                "key": "target.runtime",
                "label": "Target Runtime",
                "type": "select",
                "options": ["qnn_dlc", "precompiled_qnn_onnx", "tflite", "onnx"],
                "default": "qnn_dlc",
                "required": False,
                "advanced": True,
                "help": "Target runtime format for AI Hub compilation.",
                "section": "Target",
                "icon": "tune",
            },
            *self.output_fields(),
        ]

    def config_error(self, config: dict) -> str | None:
        path_err = self.path_config_error(config)
        if path_err:
            return path_err
        target = (config or {}).get("target") or {}
        device = str(target.get("device") or "").strip()
        if not device and not str(target.get("chipset") or "").strip():
            return "Select a Qualcomm AI Hub target device (target.device) before exporting."
        runtime = str(target.get("runtime") or "qnn_dlc").strip()
        if runtime not in ("qnn_dlc", "precompiled_qnn_onnx", "tflite", "onnx"):
            return (
                f"Unsupported Qualcomm AI Hub target runtime '{runtime}'. "
                "Choose one of: qnn_dlc, precompiled_qnn_onnx, tflite, onnx."
            )
        return None

    def docker_image(self) -> str:
        return os.environ.get("QAIHUB_IMAGE") or "qaihub-local:1.0"

    def docker_volumes(self, job_dir: Path) -> dict:
        volumes = super().docker_volumes(job_dir)
        volumes[QAIHUB_TOKEN_VOLUME] = {"bind": "/root/.qai_hub", "mode": "rw"}
        return volumes

    def docker_command(self, config_path: Path) -> list[str]:
        return ["python3", "-m", "app.convert", "--config", str(config_path)]

    def input_error(self, inputs: list[dict]) -> str | None:
        return validate_single_input(inputs, vendor_label="Qualcomm AI Hub", require_4d_rgb=False)

    def summarize_settings(self, config: dict) -> str:
        target_cfg = (config or {}).get("target", {}) or {}
        parts: list[str] = []
        chipset = str(target_cfg.get("chipset") or "").strip()
        if chipset:
            parts.append(f"chipset:{chipset}")
        elif target_cfg.get("device"):
            parts.append(str(target_cfg["device"]))
        if target_cfg.get("os"):
            parts.append(f"OS {target_cfg['os']}")
        if target_cfg.get("runtime"):
            parts.append(str(target_cfg["runtime"]))
        return " · ".join(parts) if parts else "Default"

    def artifact_candidates(
        self,
        out_dir: Path,
        out_name: str,
        config: dict,
    ) -> tuple[list[Path], list[Path]]:
        runtime = str(((config or {}).get("target", {}) or {}).get("runtime") or "qnn_dlc").strip()
        runtime_ext = {
            "qnn_dlc": ".dlc",
            "precompiled_qnn_onnx": ".onnx",
            "qnn_context_binary": ".onnx",
            "tflite": ".tflite",
            "onnx": ".onnx",
        }.get(runtime, ".bin")
        primary = list(dict.fromkeys([
            out_dir / f"{out_name}{runtime_ext}",
            out_dir / f"{out_name}.dlc",
            out_dir / f"{out_name}.bin",
            out_dir / f"{out_name}.tflite",
            out_dir / f"{out_name}.onnx",
            out_dir / f"{out_name}.zip",
        ]))
        return primary, []
