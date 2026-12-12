"""Hailo (Dataflow Compiler) vendor adapter."""

import math
import os
import re
from pathlib import Path

from app.core.calibration_pipeline import CalibrationFormat
from app.core.model_inputs import validate_single_input
from app.core.normalization import (
    NORMALIZATION_PRESET_LABELS as HAILO_NORMALIZATION_LABELS,
    NORMALIZATION_PRESETS as HAILO_NORMALIZATION_PRESETS,
    normalization_config_fields,
    parse_rgb_float_triplet,
    validate_normalization_config,
)
from app.core.workspace_paths import resolve_cmon_path
from app.vendors.base import VendorAdapter

OPTIMIZATION_LEVEL_LABELS: dict[int, str] = {
    0: "0: Equalization",
    1: "1: +Bias Correction",
    2: "2: +Finetune (≥1024 imgs)",
    3: "3: +AdaRound (≥256 imgs)",
    4: "4: +AdaRound Max (≥1024 imgs)",
}

COMPRESSION_LEVEL_LABELS: dict[int, str] = {
    0: "0: 0% 4-bit",
    1: "1: 20% 4-bit",
    2: "2: 40% 4-bit",
    3: "3: 60% 4-bit",
    4: "4: 80% 4-bit",
    5: "5: 100% 4-bit",
}

HAILO_CHIPS_DFC_3: list[str] = ["hailo8", "hailo8l", "hailo8r"]
HAILO_CHIPS_DFC_5: list[str] = ["hailo10h", "hailo15h", "hailo15l"]

HAILO_NORMALIZATION_NONE_WARNING = (
    "Calibration data stays uint8 [0, 255]. "
    "Only use None if your ONNX model handles raw [0, 255] input internally."
)


def _validate_positive_int(value: object, field_key: str) -> str | None:
    """Validate that `value` (if present) represents an integer >= 1."""
    if value is None:
        return None
    if isinstance(value, bool):
        return f"Hailo '{field_key}' must be an integer >= 1, got {value!r}."
    if isinstance(value, int):
        if value < 1:
            return f"Hailo '{field_key}' must be an integer >= 1, got {value}."
        return None
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer() or int(value) < 1:
            return f"Hailo '{field_key}' must be an integer >= 1, got {value!r}."
        return None
    if isinstance(value, str):
        s = value.strip()
        if not s or not re.fullmatch(r"[+-]?\d+", s) or int(s) < 1:
            return f"Hailo '{field_key}' must be an integer >= 1, got {value!r}."
        return None
    return f"Hailo '{field_key}' must be an integer >= 1, got {value!r}."


def supported_hailo_chips(sdk_version: str | None = None) -> list[str]:
    """
    Return compatible Hailo target chip architectures (`hardware.hw_arch`) for a given Hailo DFC version.

    - DFC 3.x -> Hailo-8 family: ['hailo8', 'hailo8l', 'hailo8r']
    - DFC 5.x (default) -> Hailo-10 / Hailo-15 family: ['hailo10h', 'hailo15h', 'hailo15l']
    """
    raw = str(sdk_version or "").strip()
    if ":" in raw:
        raw = raw.split(":", 1)[1].strip()
    raw = raw.lstrip("vV")
    match = re.match(r"^(\d+)", raw)
    if match:
        major = int(match.group(1))
        if major == 3:
            return list(HAILO_CHIPS_DFC_3)
        if major == 4:
            return ["hailo15h", "hailo15l", *HAILO_CHIPS_DFC_3]
        if major >= 5:
            return list(HAILO_CHIPS_DFC_5)
    return list(HAILO_CHIPS_DFC_5)


def parse_alls_flavor(alls_path: Path) -> dict[str, int]:
    """Extract optimization_level (0..4) and compression_level (0..5) from model_optimization_flavor(...) in a .alls file."""
    if not alls_path.is_file():
        return {}
    try:
        raw_text = alls_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}

    cleaned_lines = [
        line.split("#", 1)[0]
        for line in raw_text.splitlines()
        if not line.lstrip().startswith("#")
    ]
    cleaned_text = "\n".join(cleaned_lines)

    result: dict[str, int] = {}
    for match in re.finditer(r"model_optimization_flavor\s*\(([^)]*)\)", cleaned_text):
        args_str = match.group(1)
        opt_match = re.search(r"\boptimization_level\s*=\s*(-?\d+)", args_str)
        if opt_match:
            result["optimization_level"] = max(0, min(4, int(opt_match.group(1))))
        comp_match = re.search(r"\bcompression_level\s*=\s*(-?\d+)", args_str)
        if comp_match:
            result["compression_level"] = max(0, min(5, int(comp_match.group(1))))
    return result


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
            {
                "key": "hardware.hw_arch",
                "label": "Target Chip Architecture",
                "type": "select",
                "options": list(HAILO_CHIPS_DFC_5),
                "default": HAILO_CHIPS_DFC_5[0],
                "options_for_version": supported_hailo_chips,
                "required": True,
                "advanced": False,
                "help": "Target Hailo NPU architecture compatible with the selected Hailo DFC container version.",
                "section": "Hardware",
                "icon": "memory",
            },
            self.calibration_folder_field(
                "Optional folder of .png, .jpg, or .jpeg calibration images (synthetic calibration data is generated automatically if no folder is uploaded)."
            ),
            *self.preprocessing_config_fields(),
            *normalization_config_fields(
                "optimize.normalization",
                none_warning=HAILO_NORMALIZATION_NONE_WARNING,
                section="Calibration",
                icon="tune",
                advanced=False,
            ),
            {
                "key": "analytics.data_count",
                "label": "Calibration Sample Count",
                "type": "number",
                "default": 16,
                "required": False,
                "advanced": False,
                "help": "Number of calibration samples used for layer noise analysis (16–64 recommended; higher is slower on CPU).",
                "section": "Analytics",
                "icon": "analytics",
            },
            {
                "key": "analytics.batch_size",
                "label": "Analysis Batch Size",
                "type": "number",
                "default": 2,
                "required": False,
                "advanced": False,
                "help": "Batch size for noise analysis.",
                "section": "Analytics",
                "icon": "analytics",
            },
            {
                "key": "analytics.action",
                "type": "analytics_panel",
                "section": "Analytics",
                "icon": "analytics",
                "label": "Layer Noise & Sensitivity Analysis",
                "optional": True,
                "required": False,
                "advanced": False,
                "help": (
                    "Runs Parse → Optimize → analyze-noise and generates the interactive Hailo Profiler HTML report "
                    "(SNR, weight/activation histograms) without compiling a .hef."
                ),
            },
            {
                "key": "optimize.model_script",
                "label": "Model Script (.alls)",
                "type": "file",
                "accept": ".alls",
                "dest": "model_script.alls",
                "default": "model_script.alls",
                "optional": True,
                "required": False,
                "advanced": True,
                "on_upload": self.apply_alls_flavor,
                "help": "Upload a Hailo model script (.alls) for optimization and quantization (default script applies standard [0, 255] RGB normalization).",
                "section": "Calibration",
                "icon": "description",
            },
            {
                "key": "optimize.flavor.optimization_level",
                "label": "Optimization Level",
                "type": "slider",
                "min": 0,
                "max": 4,
                "step": 1,
                "default": 2,
                "required": False,
                "advanced": True,
                "level_labels": OPTIMIZATION_LEVEL_LABELS,
                "help": "Controls quantization effort and required calibration dataset size (0–4).",
                "section": "Calibration",
                "icon": "tune",
            },
            {
                "key": "optimize.flavor.compression_level",
                "label": "Compression Level",
                "type": "slider",
                "min": 0,
                "max": 5,
                "step": 1,
                "default": 1,
                "required": False,
                "advanced": True,
                "level_labels": COMPRESSION_LEVEL_LABELS,
                "help": "Controls percentage of weights compressed from 8-bit to 4-bit (0–5).",
                "section": "Calibration",
                "icon": "compress",
            },
            {
                "key": "optimize.layer_overrides",
                "label": "Per-Layer .alls Overrides",
                "type": "text",
                "default": [],
                "optional": True,
                "required": False,
                "advanced": True,
                "help": "Optional list of .alls override commands (e.g. quantization_param(layer, precision_mode=a16_w16)) applied in memory.",
                "section": "Calibration",
                "icon": "tune",
            },
            {
                "key": "parser.end_node_names",
                "label": "End Node Names",
                "type": "text",
                "default": [],
                "optional": True,
                "required": False,
                "advanced": True,
                "help": "Optional JSON list or comma-separated output node names (leave empty to use model outputs).",
                "section": "Parser",
                "icon": "account_tree",
            },
            {
                "key": "compile.compiler_optimization_level",
                "label": "Compiler Optimization Level",
                "type": "select",
                "options": ["0", "1", "2", "max"],
                "default": "max",
                "required": False,
                "advanced": True,
                "help": "Compiler search effort (0=first feasible, 1=default, 2/max=exhaustive search for max FPS).",
                "section": "Compile",
                "icon": "speed",
            },
            *self.output_fields(
                "Directory where compiled artifacts (.har, .hef, logs) are written.",
                advanced=True,
            ),
        ]

    def config_error(self, config: dict) -> str | None:
        path_err = self.path_config_error(config)
        if path_err:
            return path_err
        prep_err = self.preprocessing_config_error(config)
        if prep_err:
            return prep_err
        hw_cfg = (config or {}).get("hardware") or {}
        hw_arch = str(hw_cfg.get("hw_arch") or "").strip()
        if not hw_arch:
            return "Select a Hailo target chip architecture (hardware.hw_arch) before exporting."
        allowed_all = set(HAILO_CHIPS_DFC_3) | set(HAILO_CHIPS_DFC_5)
        if hw_arch not in allowed_all:
            return f"Unsupported Hailo target chip architecture '{hw_arch}'."
        compile_cfg = (config or {}).get("compile") or {}
        comp_lvl = compile_cfg.get("compiler_optimization_level")
        if comp_lvl is not None and str(comp_lvl).strip() != "":
            if str(comp_lvl).strip() not in ("0", "1", "2", "max"):
                return (
                    f"Unsupported Hailo compiler_optimization_level '{comp_lvl}' "
                    "(expected '0', '1', '2', or 'max')."
                )
        opt_cfg = (config or {}).get("optimize") or {}
        if isinstance(opt_cfg, dict) and "normalization" in opt_cfg:
            norm_err = validate_normalization_config(opt_cfg.get("normalization"))
            if norm_err:
                return norm_err
        if isinstance(opt_cfg, dict) and "layer_overrides" in opt_cfg:
            raw_overrides = opt_cfg.get("layer_overrides")
            if raw_overrides is not None:
                if isinstance(raw_overrides, str):
                    override_lines = [ln.strip() for ln in raw_overrides.splitlines() if ln.strip()]
                elif isinstance(raw_overrides, list):
                    if not all(isinstance(item, str) for item in raw_overrides):
                        return "Hailo 'optimize.layer_overrides' must be a list of strings."
                    override_lines = [item.strip() for item in raw_overrides if item.strip()]
                else:
                    return "Hailo 'optimize.layer_overrides' must be a list of strings or a newline-separated string."
                for line in override_lines:
                    if "\x00" in line or "\n" in line or "\r" in line:
                        return "Hailo 'optimize.layer_overrides' contains invalid control characters."
                    if any(ch in line for ch in (";", "`", "$")):
                        return f"Invalid Hailo .alls override syntax (unsafe character): {line!r}"
                    if line.count("(") != line.count(")"):
                        return f"Malformed Hailo .alls override (unbalanced parentheses): {line!r}"
                    if not re.fullmatch(
                        r"[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^;`$]*\)|=\s*[A-Za-z_][A-Za-z0-9_]*\s*\([^;`$]*\))\s*",
                        line,
                    ):
                        return f"Invalid Hailo .alls override syntax: {line!r}"
        analytics_cfg = (config or {}).get("analytics")
        if analytics_cfg is not None:
            if not isinstance(analytics_cfg, dict):
                return "Hailo 'analytics' configuration must be a YAML mapping (dict)."
            dc_err = _validate_positive_int(analytics_cfg.get("data_count"), "analytics.data_count")
            if dc_err:
                return dc_err
            bs_err = _validate_positive_int(analytics_cfg.get("batch_size"), "analytics.batch_size")
            if bs_err:
                return bs_err
        return None

    def sync_config_with_inputs(self, config: dict, model_path: str, inputs: list[dict]) -> dict:
        updated = super().sync_config_with_inputs(config, model_path, inputs)
        if isinstance(updated.get("inputs"), dict):
            updated["inputs"]["onnx"] = model_path
        if isinstance(updated.get("parser"), dict) and len(inputs) == 1:
            inp = inputs[0]
            updated["parser"]["start_node_names"] = [inp["name"]]
            updated["parser"]["net_input_shapes"] = {inp["name"]: inp["shape"]}
        return updated

    def on_model_uploaded(self, config: dict, model_profile: dict | None) -> dict[str, object]:
        """Set default `compression_level` (0 if < 20M params, else 1) unless `.alls` already sets it."""
        if not isinstance(model_profile, dict):
            return {}
        prof = model_profile.get("profile") if isinstance(model_profile.get("profile"), dict) else model_profile
        params = prof.get("params") if isinstance(prof, dict) else None
        total_params = params.get("total_params") if isinstance(params, dict) else None
        if isinstance(total_params, bool) or not isinstance(total_params, (int, float)):
            return {}

        raw_script = str(((config or {}).get("optimize") or {}).get("model_script") or "model_script.alls").strip()
        if raw_script:
            try:
                alls_path = resolve_cmon_path(self.cmon_dir, raw_script)
            except ValueError:
                alls_path = None
            if alls_path is not None and alls_path.is_file():
                flavor = parse_alls_flavor(alls_path)
                if "compression_level" in flavor:
                    return {}

        default_comp = 0 if int(total_params) < 20_000_000 else 1
        return {"optimize.flavor.compression_level": default_comp}

    def prepare_calibration(self, config: dict, dest_dir: Path | None = None) -> int:
        if isinstance(config.get("inputs"), dict) and isinstance(config["inputs"].get("calibration"), dict):
            config["inputs"]["calibration"]["path"] = "calibration/data.npy"
        return super().prepare_calibration(config, dest_dir=dest_dir)

    def prepare_synthetic_calibration(
        self,
        config: dict,
        dest_dir: Path | None = None,
        inputs: list[dict] | None = None,
        seed: int = 42,
    ) -> int:
        if isinstance(config.get("inputs"), dict) and isinstance(config["inputs"].get("calibration"), dict):
            config["inputs"]["calibration"]["path"] = "calibration/data.npy"
        return super().prepare_synthetic_calibration(config, dest_dir=dest_dir, inputs=inputs, seed=seed)

    def docker_image(self) -> str:
        return os.environ.get("HAILO_IMAGE") or "hailo-local:5.3"

    def docker_command(self, config_path: Path) -> list[str]:
        return ["python3", "-m", "app.convert", "--config", str(config_path)]

    @property
    def supports_analytics(self) -> bool:
        return True

    def analytics_docker_command(self, config_path: Path) -> list[str]:
        return [*self.docker_command(config_path), "--analyze-only"]

    def _analytics_output_file(self, config: dict | None, filename: str) -> Path:
        out_cfg = (config or {}).get("output")
        raw_dir = "output/"
        if isinstance(out_cfg, dict) and str(out_cfg.get("directory") or "").strip():
            raw_dir = str(out_cfg["directory"]).strip()
        out_dir = resolve_cmon_path(self.cmon_dir, raw_dir)
        return resolve_cmon_path(self.cmon_dir, out_dir / filename)

    def analytics_report_path(self, config: dict) -> Path:
        return self._analytics_output_file(config, "analytics_report.html")

    def analytics_summary_path(self, config: dict) -> Path:
        return self._analytics_output_file(config, "analytics_summary.json")

    def suggest_analytics_overrides(self, summary: dict | None, config: dict) -> dict:
        """
        Suggest 16-bit (`precision_mode=a16_w16`) `.alls` overrides for `< 10 dB` layers
        when supported by the target `hardware.hw_arch`. Never auto-applies overrides.
        """
        if not isinstance(summary, dict):
            return {}
        raw_low = summary.get("low_snr_layers")
        if not isinstance(raw_low, list) or not raw_low:
            return {}

        hw_arch = str(((config or {}).get("hardware") or {}).get("hw_arch") or "").strip().lower()
        if hw_arch == "hailo15l":
            return {
                "target_key": "optimize.layer_overrides",
                "lines": [],
                "note": "16-bit (a16_w16) overrides are not supported on Hailo-15L.",
            }

        unsupported_types = {"input_layer", "output_layer", "const", "constant"}
        lines: list[str] = []
        seen_names: set[str] = set()
        for item in raw_low:
            if not isinstance(item, dict):
                continue
            lname = str(item.get("name") or "").strip()
            if not lname or lname in seen_names:
                continue
            ltype = str(item.get("layer_type") or "unknown").strip().lower()
            if ltype in unsupported_types:
                continue
            seen_names.add(lname)
            lines.append(f"quantization_param({lname}, precision_mode=a16_w16)")

        if not lines:
            return {}
        return {
            "target_key": "optimize.layer_overrides",
            "lines": lines,
            "note": None,
        }

    def apply_alls_flavor(self, alls_path: Path) -> dict[str, int]:
        """Return config key updates for optimization_level and compression_level parsed from a .alls script."""
        parsed = parse_alls_flavor(alls_path)
        updates: dict[str, int] = {}
        if "optimization_level" in parsed:
            updates["optimize.flavor.optimization_level"] = parsed["optimization_level"]
        if "compression_level" in parsed:
            updates["optimize.flavor.compression_level"] = parsed["compression_level"]
        return updates

    def input_error(self, inputs: list[dict]) -> str | None:
        return validate_single_input(inputs, vendor_label="Hailo", require_4d_rgb=True)

    def summarize_settings(self, config: dict) -> str:
        cfg = config or {}
        parts: list[str] = []
        hw_arch = (cfg.get("hardware", {}) or {}).get("hw_arch")
        if hw_arch:
            parts.append(str(hw_arch))
        flavor = (cfg.get("optimize", {}) or {}).get("flavor", {}) or {}
        opt_lvl = flavor.get("optimization_level")
        comp_lvl = flavor.get("compression_level")
        if opt_lvl is not None or comp_lvl is not None:
            parts.append(
                f"Opt {opt_lvl if opt_lvl is not None else 2} / Comp {comp_lvl if comp_lvl is not None else 1}"
            )
        return " · ".join(parts) if parts else "Default"

    def artifact_candidates(
        self,
        out_dir: Path,
        out_name: str,
        config: dict,
    ) -> tuple[list[Path], list[Path]]:
        primary = [out_dir / f"{out_name}.hef"]
        companion = [
            out_dir / f"{out_name}.optimized.har",
            out_dir / f"{out_name}.parsed.har",
        ]
        return primary, companion

    def format_artifact_name(self, out_name: str, existing_primary: list[Path]) -> str:
        if existing_primary:
            return existing_primary[0].name
        return f"{out_name}.hef"
