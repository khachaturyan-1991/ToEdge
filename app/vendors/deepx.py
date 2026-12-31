"""DEEPX (dx-com / DXNN) vendor adapter."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from app.core.model_inputs import validate_single_input
from app.core.normalization import (
    normalization_config_fields,
    validate_normalization_config,
)
from app.core.onnx_profiler import onnx_docker_image
from app.core.workspace_paths import resolve_cmon_path
from app.vendors.base import (
    VendorAdapter,
    onnx_analytics_config_fields,
    validate_positive_analytics_int,
)

DEEPX_TARGET_NPUS: list[str] = [
    "DX-M1",
]

DEEPX_PPU_TYPE_LABELS: dict[int, str] = {
    0: "0: YOLO_BASE (Anchor-based)",
    1: "1: YOLO_ANCHORFREE (Anchor-free YOLO)",
    2: "2: YOLOV8 (YOLOv8 / Anchor-free)",
}

DEEPX_PPU_SHORT_NAMES: dict[int, str] = {
    0: "YOLO_BASE",
    1: "YOLO_ANCHORFREE",
    2: "YOLOV8",
}

DEEPX_PPU_ACTIVATIONS: list[str] = ["Sigmoid", "Linear", "None"]


def _parse_strict_int(value: object, field_name: str, *, min_val: int | None = None) -> tuple[int | None, str | None]:
    if isinstance(value, bool) or value is None:
        return None, f"DEEPX '{field_name}' must be an integer."
    try:
        if isinstance(value, float) and not value.is_integer():
            raise ValueError("non-integer float")
        parsed = int(value)
    except (TypeError, ValueError):
        return None, f"DEEPX '{field_name}' must be an integer."
    if min_val is not None and parsed < min_val:
        return None, f"DEEPX '{field_name}' must be >= {min_val}; got {parsed}."
    return parsed, None


def validate_ppu_config(ppu_cfg: object, *, cmon_dir: Path | None = None) -> str | None:
    """Validate DEEPX `ppu` configuration matching `dx_com.PPUConfig` (v2.4.1)."""
    if ppu_cfg is None:
        return None
    if not isinstance(ppu_cfg, dict):
        return "DEEPX 'ppu' configuration must be a YAML mapping (dict)."
    if not bool(ppu_cfg.get("enabled")):
        return None

    raw_type = ppu_cfg.get("type", 1)
    ppu_type, type_err = _parse_strict_int(raw_type, "ppu.type")
    if type_err or ppu_type not in DEEPX_PPU_TYPE_LABELS:
        return (
            f"Unsupported DEEPX 'ppu.type' {raw_type!r} "
            f"(expected one of {list(DEEPX_PPU_TYPE_LABELS)})."
        )

    _, nc_err = _parse_strict_int(ppu_cfg.get("num_classes", 80), "ppu.num_classes", min_val=1)
    if nc_err:
        return nc_err

    raw_conf = ppu_cfg.get("conf_thres", 0.25)
    if isinstance(raw_conf, bool) or raw_conf is None:
        return "DEEPX 'ppu.conf_thres' must be a number between 0.0 and 1.0."
    try:
        conf_val = float(raw_conf)
    except (TypeError, ValueError):
        return "DEEPX 'ppu.conf_thres' must be a number between 0.0 and 1.0."
    if not math.isfinite(conf_val) or not (0.0 <= conf_val <= 1.0):
        return f"DEEPX 'ppu.conf_thres' must be between 0.0 and 1.0; got {conf_val}."

    raw_act = ppu_cfg.get("activation", "Sigmoid")
    act_str = str(raw_act if raw_act is not None else "None").strip() or "None"
    if act_str not in DEEPX_PPU_ACTIVATIONS:
        return (
            f"Unsupported DEEPX 'ppu.activation' {act_str!r} "
            f"(expected one of {', '.join(DEEPX_PPU_ACTIVATIONS)})."
        )

    _, topk_err = _parse_strict_int(ppu_cfg.get("topk", 100), "ppu.topk", min_val=1)
    if topk_err:
        return topk_err

    raw_layer = ppu_cfg.get("layer")
    if isinstance(raw_layer, str):
        s = raw_layer.strip()
        if not s:
            return "DEEPX 'ppu.layer' JSON file or mapping is required when PPU is enabled."
        if s.startswith(("{", "[")):
            try:
                layer_obj = json.loads(s)
            except (json.JSONDecodeError, ValueError) as exc:
                return f"DEEPX 'ppu.layer' must be valid JSON: {exc}"
        else:
            layer_path = Path(s)
            if layer_path.suffix.lower() != ".json":
                return f"DEEPX 'ppu.layer' file must have a .json extension (got '{layer_path.name}')."
            if cmon_dir is not None:
                try:
                    resolved = resolve_cmon_path(cmon_dir, s)
                except ValueError as exc:
                    return f"Invalid DEEPX 'ppu.layer' path '{s}': {exc}"
                if not resolved.is_file():
                    return f"DEEPX 'ppu.layer' JSON file not found: '{s}'."
                try:
                    content = resolved.read_text(encoding="utf-8")
                except OSError as exc:
                    return f"Could not read DEEPX 'ppu.layer' JSON file '{s}': {exc}"
                if not content.strip():
                    return f"DEEPX 'ppu.layer' JSON file '{s}' is empty."
                try:
                    layer_obj = json.loads(content)
                except (json.JSONDecodeError, ValueError) as exc:
                    return f"Invalid JSON syntax in '{layer_path.name}': {exc}"
            else:
                return None
    else:
        layer_obj = raw_layer

    if not layer_obj:
        return "DEEPX 'ppu.layer' JSON mapping is required when PPU is enabled."

    if ppu_type in (1, 2):
        if not isinstance(layer_obj, list):
            return (
                "DEEPX 'ppu.layer' must be a JSON list of detection head dicts "
                "(e.g. [{\"cls_conf\": [\"...\"], \"bbox\": [\"...\"]}]) for PPU types 1 and 2."
            )
        for idx, head in enumerate(layer_obj):
            if not isinstance(head, dict) or "cls_conf" not in head or "bbox" not in head:
                return (
                    f"DEEPX 'ppu.layer[{idx}]' must be an object containing 'cls_conf' and 'bbox' keys."
                )
    elif ppu_type == 0:
        if not isinstance(layer_obj, dict):
            return (
                "DEEPX 'ppu.layer' must be a JSON dict mapping layer keys (e.g. "
                "'cls_conf', 'bbox', 'obj_conf') with 'num_anchors' for PPU type 0 (YOLO_BASE)."
            )

    return None


class DeepxAdapter(VendorAdapter):
    """Adapter for the DEEPX ONNX -> .dxnn conversion container."""

    @property
    def name(self) -> str:
        return "DEEPX DX-COM"

    @property
    def card_title(self) -> str:
        return "DEEPX"

    @property
    def slug(self) -> str:
        return "deepx"

    @property
    def description(self) -> str:
        return "DX-COM / DXNN — INT8"

    @property
    def icon(self) -> str:
        return "precision_manufacturing"

    @property
    def export_hint(self) -> str:
        return "Compiles and quantizes an ONNX model into a DEEPX .dxnn NPU binary in the configured output directory."

    @property
    def requires_calibration_pngs(self) -> bool:
        return True

    @property
    def config_fields(self) -> list[dict]:
        return [
            {
                "key": "target.npu",
                "label": "Target NPU",
                "type": "select",
                "options": list(DEEPX_TARGET_NPUS),
                "default": DEEPX_TARGET_NPUS[0],
                "required": True,
                "advanced": False,
                "help": "Target DEEPX NPU processor architecture (e.g. DX-M1).",
                "section": "Target",
                "icon": "memory",
            },
            self.calibration_folder_field(
                "Optional folder of .png, .jpg, or .jpeg calibration images (synthetic calibration data is generated automatically if no folder is uploaded)."
            ),
            *self.preprocessing_config_fields(),
            *onnx_analytics_config_fields(),
            {
                "key": "calibration.method",
                "label": "Calibration Method",
                "type": "select",
                "options": ["ema", "minmax"],
                "default": "ema",
                "required": False,
                "advanced": True,
                "help": "Quantization calibration algorithm ('ema' recommended for most vision models).",
                "section": "Calibration",
                "icon": "tune",
            },
            {
                "key": "calibration.num_samples",
                "label": "Calibration Samples",
                "min": 1,
                "step": 1,
                "type": "number",
                "default": 32,
                "required": False,
                "advanced": True,
                "help": "Number of calibration images sampled during INT8 quantization.",
                "section": "Calibration",
                "icon": "tune",
            },
            *normalization_config_fields(
                "calibration.normalization",
                none_warning=(
                    "No normalization step will be added to dx_config.json. "
                    "Only use None if your ONNX model handles raw [0, 255] input internally."
                ),
            ),
            {
                "key": "ppu.enabled",
                "label": "Enable NPU Post-Processing (PPU)",
                "type": "checkbox",
                "default": False,
                "checked_value": True,
                "unchecked_value": False,
                "required": False,
                "advanced": True,
                "help": "Compile on-chip YOLO post-processing (PPU) into the .dxnn binary.",
                "section": "PPU",
                "icon": "tune",
            },
            {
                "key": "ppu.type",
                "label": "PPU Architecture Type",
                "type": "select",
                "options": list(DEEPX_PPU_TYPE_LABELS.keys()),
                "option_labels": dict(DEEPX_PPU_TYPE_LABELS),
                "default": 1,
                "required": False,
                "advanced": True,
                "visible_when": ("ppu.enabled", True),
                "help": "DEEPX PPU type: 0=YOLO_BASE (anchor-based), 1=YOLO_ANCHORFREE, 2=YOLOV8.",
                "section": "PPU",
                "icon": "tune",
            },
            {
                "key": "ppu.num_classes",
                "label": "Number of Classes",
                "type": "number",
                "default": 80,
                "min": 1,
                "step": 1,
                "required": False,
                "advanced": True,
                "visible_when": ("ppu.enabled", True),
                "help": "Number of detection classes (e.g. 80 for COCO).",
                "section": "PPU",
                "icon": "tune",
            },
            {
                "key": "ppu.conf_thres",
                "label": "Confidence Threshold",
                "type": "number",
                "default": 0.25,
                "min": 0.0,
                "max": 1.0,
                "step": 0.01,
                "required": False,
                "advanced": True,
                "visible_when": ("ppu.enabled", True),
                "help": "Detection confidence score threshold in [0.0, 1.0] (e.g. 0.25).",
                "section": "PPU",
                "icon": "tune",
            },
            {
                "key": "ppu.activation",
                "label": "Score Activation",
                "type": "select",
                "options": list(DEEPX_PPU_ACTIVATIONS),
                "default": "Sigmoid",
                "required": False,
                "advanced": True,
                "visible_when": ("ppu.enabled", True),
                "help": "Activation applied to PPU class/objectness scores (Sigmoid, Linear, or None).",
                "section": "PPU",
                "icon": "tune",
            },
            {
                "key": "ppu.topk",
                "label": "Top-K Detections",
                "type": "number",
                "default": 100,
                "min": 1,
                "step": 1,
                "required": False,
                "advanced": True,
                "visible_when": ("ppu.enabled", True),
                "help": "Maximum number of detections kept per frame by the PPU.",
                "section": "PPU",
                "icon": "tune",
            },
            {
                "key": "ppu.layer",
                "label": "Detection Head Layer Map (JSON)",
                "type": "file",
                "accept": ".json",
                "dest": "ppu_layer.json",
                "accept_json_types": (dict, list),
                "default": "",
                "optional": True,
                "required": False,
                "advanced": True,
                "visible_when": ("ppu.enabled", True),
                "help": (
                    "Upload a .json detection head tensor mapping required by dx_com PPUConfig: list of head objects "
                    "with 'cls_conf' and 'bbox' for types 1/2 (e.g. [{\"cls_conf\": [\"out0\"], \"bbox\": [\"out1\"]}]), "
                    "or a dict with 'num_anchors' for type 0."
                ),
                "section": "PPU",
                "icon": "tune",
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
        target = (config or {}).get("target") or {}
        npu = str(target.get("npu") or "").strip()
        if not npu:
            return "Select a DEEPX target NPU (target.npu) before exporting."
        if npu not in DEEPX_TARGET_NPUS:
            return f"Unsupported DEEPX target NPU '{npu}'. Only {', '.join(DEEPX_TARGET_NPUS)} is supported."
        cal = (config or {}).get("calibration") or {}
        if cal.get("num_samples") is not None:
            _, error = _parse_strict_int(cal["num_samples"], "calibration.num_samples", min_val=1)
            if error:
                return error
        method = str(cal.get("method") or "ema").strip().lower()
        if method not in ("ema", "minmax"):
            return f"Unsupported DEEPX calibration method '{method}' (expected 'ema' or 'minmax')."
        if isinstance(cal, dict) and "normalization" in cal:
            norm_err = validate_normalization_config(cal.get("normalization"))
            if norm_err:
                return norm_err
        analytics_cfg = (config or {}).get("analytics")
        if analytics_cfg is not None:
            if not isinstance(analytics_cfg, dict):
                return "DEEPX 'analytics' configuration must be a YAML mapping (dict)."
            dc_err = validate_positive_analytics_int(
                analytics_cfg.get("data_count"), "analytics.data_count", "DEEPX"
            )
            if dc_err:
                return dc_err
        if isinstance(config, dict) and "ppu" in config:
            ppu_err = validate_ppu_config(config.get("ppu"), cmon_dir=self.cmon_dir)
            if ppu_err:
                return ppu_err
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

    def docker_image(self) -> str:
        return os.environ.get("DEEPX_IMAGE") or "deepx-local:1.0"

    def docker_command(self, config_path: Path) -> list[str]:
        return ["python3", "-m", "app.convert", "--config", str(config_path)]

    def input_error(self, inputs: list[dict]) -> str | None:
        return validate_single_input(inputs, vendor_label="DEEPX", require_4d_rgb=True)

    def summarize_settings(self, config: dict) -> str:
        cfg = config or {}
        target_cfg = cfg.get("target", {}) or {}
        cal_cfg = cfg.get("calibration", {}) or {}
        parts: list[str] = [
            str(target_cfg.get("npu") or "DX-M1"),
            "INT8",
        ]
        if cal_cfg.get("method"):
            parts.append(str(cal_cfg["method"]).upper())
        ppu_cfg = cfg.get("ppu")
        if isinstance(ppu_cfg, dict) and bool(ppu_cfg.get("enabled")):
            try:
                ptype = int(ppu_cfg.get("type", 1))
            except (TypeError, ValueError):
                ptype = 1
            label = DEEPX_PPU_SHORT_NAMES.get(ptype, f"type {ptype}")
            parts.append(f"PPU ({label})")
        return " · ".join(parts)

    def artifact_candidates(
        self,
        out_dir: Path,
        out_name: str,
        config: dict,
    ) -> tuple[list[Path], list[Path]]:
        primary = [out_dir / f"{out_name}.dxnn"]
        companion = [out_dir / "dx_config.json"]
        return primary, companion

    def format_artifact_name(self, out_name: str, existing_primary: list[Path]) -> str:
        if existing_primary:
            return existing_primary[0].name
        return f"{out_name}.dxnn"
