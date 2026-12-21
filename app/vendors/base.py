"""Abstract base class and shared defaults for vendor adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
import math
from pathlib import Path
import re
from typing import Literal

from app.core.calibration_pipeline import (
    COLOR_FORMATS,
    CalibrationFormat,
    DEFAULT_PREPROCESSING_CONFIG,
    DEFAULT_SYNTHETIC_SAMPLES,
    INTERPOLATION_MODES,
    PAD_POSITIONS,
    RESIZE_STRATEGIES,
    generate_calibration_dataset,
    generate_synthetic_calibration_dataset,
    resolve_target_hw_and_dtype,
    resolve_target_hw_dtype_and_layout,
)
from app.core.config import get_nested, load_config, set_nested
from app.core.docker_runner import format_image_reference, parse_image_repo_and_version
from app.core.model_inputs import config_with_inputs, extract_shape_hw_and_layout, inspect_inputs
from app.core.onnx_profiler import onnx_docker_image
from app.core.workspace_paths import resolve_cmon_path, validate_output_name

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def onnx_analytics_config_fields(default_data_count: int = 8) -> list[dict]:
    """Return the shared ONNX quantization sensitivity `Analytics` section field descriptors."""
    return [
        {
            "key": "analytics.data_count",
            "label": "Calibration Sample Count",
            "type": "number",
            "default": default_data_count,
            "required": False,
            "advanced": False,
            "help": (
                "Number of calibration samples used for AIMET-ONNX quantization sensitivity analysis "
                "(8–32 recommended; higher is slower on CPU)."
            ),
            "section": "Analytics",
            "icon": "analytics",
        },
        {
            "key": "analytics.action",
            "type": "analytics_panel",
            "section": "Analytics",
            "icon": "analytics",
            "label": "Quantization Sensitivity Analysis",
            "optional": True,
            "required": False,
            "advanced": False,
            "help": (
                "Runs AIMET-ONNX QuantAnalyzer to measure per-layer SQNR (dB), MSE loss, and "
                "activation/weight histograms without running a full vendor compile."
            ),
        },
    ]


def validate_positive_analytics_int(value: object, field_key: str, vendor_label: str) -> str | None:
    """Validate that `value` (when provided) is an integer >= 1."""
    if value is None:
        return None
    if isinstance(value, bool):
        return f"{vendor_label} '{field_key}' must be an integer >= 1, got {value!r}."
    if isinstance(value, int):
        if value < 1:
            return f"{vendor_label} '{field_key}' must be an integer >= 1, got {value}."
        return None
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer() or int(value) < 1:
            return f"{vendor_label} '{field_key}' must be an integer >= 1, got {value!r}."
        return None
    if isinstance(value, str):
        s = value.strip()
        if not s or not re.fullmatch(r"[+-]?\d+", s) or int(s) < 1:
            return f"{vendor_label} '{field_key}' must be an integer >= 1, got {value!r}."
        return None
    return f"{vendor_label} '{field_key}' must be an integer >= 1, got {value!r}."


def validate_preprocessing_config(prep_cfg: object) -> str | None:
    """Validate `calibration.preprocessing` settings and return an error message if invalid, else None."""
    if prep_cfg is None:
        return None
    if not isinstance(prep_cfg, dict):
        return "Calibration 'preprocessing' configuration must be a YAML mapping (dict)."

    strategy = prep_cfg.get("resize_strategy")
    if strategy is not None:
        norm_s = str(strategy).strip().lower()
        if norm_s not in RESIZE_STRATEGIES:
            return (
                f"Unsupported calibration.preprocessing.resize_strategy {strategy!r} "
                f"(expected one of {', '.join(RESIZE_STRATEGIES)})."
            )

    interp = prep_cfg.get("interpolation")
    if interp is not None:
        norm_i = str(interp).strip().lower()
        if norm_i not in INTERPOLATION_MODES:
            return (
                f"Unsupported calibration.preprocessing.interpolation {interp!r} "
                f"(expected one of {', '.join(INTERPOLATION_MODES)})."
            )

    pad_val = prep_cfg.get("pad_value")
    if pad_val is not None:
        if isinstance(pad_val, bool):
            return f"calibration.preprocessing.pad_value must be an integer in 0..255, got {pad_val!r}."
        if isinstance(pad_val, float):
            if not math.isfinite(pad_val) or not pad_val.is_integer():
                return f"calibration.preprocessing.pad_value must be an integer in 0..255, got {pad_val!r}."
            parsed_pad = int(pad_val)
        elif isinstance(pad_val, int):
            parsed_pad = pad_val
        elif isinstance(pad_val, str):
            s = pad_val.strip()
            if not s or not re.fullmatch(r"[+-]?\d+", s):
                return f"calibration.preprocessing.pad_value must be an integer in 0..255, got {pad_val!r}."
            parsed_pad = int(s)
        else:
            return f"calibration.preprocessing.pad_value must be an integer in 0..255, got {pad_val!r}."
        if not (0 <= parsed_pad <= 255):
            return f"calibration.preprocessing.pad_value must be in range 0..255, got {parsed_pad}."

    pad_pos = prep_cfg.get("pad_position")
    if pad_pos is not None:
        norm_p = str(pad_pos).strip().lower()
        if norm_p not in PAD_POSITIONS:
            return (
                f"Unsupported calibration.preprocessing.pad_position {pad_pos!r} "
                f"(expected one of {', '.join(PAD_POSITIONS)})."
            )

    color_fmt = prep_cfg.get("color_format")
    if color_fmt is not None:
        norm_c = str(color_fmt).strip().lower()
        if norm_c not in COLOR_FORMATS:
            return (
                f"Unsupported calibration.preprocessing.color_format {color_fmt!r} "
                f"(expected one of {', '.join(COLOR_FORMATS)})."
            )

    return None


def preprocessing_config_fields(
    *,
    section: str = "Image Preprocessing",
    icon: str = "tune",
    advanced: bool = False,
) -> list[dict]:
    """Return shared Calibration image preprocessing field specs for local calibration vendors."""
    return [
        {
            "key": "calibration.preprocessing.resize_strategy",
            "label": "Resize Strategy",
            "type": "select",
            "options": list(RESIZE_STRATEGIES),
            "option_labels": {
                "letterbox": "Letterbox (aspect-preserving + pad)",
                "center_crop": "Center Crop (aspect-preserving)",
                "stretch": "Stretch (direct resize)",
            },
            "default": DEFAULT_PREPROCESSING_CONFIG["resize_strategy"],
            "required": False,
            "advanced": advanced,
            "help": "How uploaded calibration images are resized to match the model's input resolution.",
            "section": section,
            "icon": icon,
        },
        {
            "key": "calibration.preprocessing.interpolation",
            "label": "Interpolation",
            "type": "select",
            "options": list(INTERPOLATION_MODES),
            "option_labels": {
                "nearest": "Nearest",
                "bilinear": "Bilinear",
                "bicubic": "Bicubic",
            },
            "default": DEFAULT_PREPROCESSING_CONFIG["interpolation"],
            "required": False,
            "advanced": advanced,
            "help": "Resampling filter used during image resizing.",
            "section": section,
            "icon": icon,
        },
        {
            "key": "calibration.preprocessing.pad_value",
            "label": "Pad Value (0–255)",
            "type": "number",
            "default": DEFAULT_PREPROCESSING_CONFIG["pad_value"],
            "required": False,
            "advanced": advanced,
            "visible_when": ("calibration.preprocessing.resize_strategy", "letterbox"),
            "help": "Constant fill value (0–255) applied to letterbox padding borders.",
            "section": section,
            "icon": icon,
        },
        {
            "key": "calibration.preprocessing.pad_position",
            "label": "Pad Position",
            "type": "select",
            "options": list(PAD_POSITIONS),
            "option_labels": {
                "center": "Center",
                "top_left": "Top-Left",
            },
            "default": DEFAULT_PREPROCESSING_CONFIG["pad_position"],
            "required": False,
            "advanced": advanced,
            "visible_when": ("calibration.preprocessing.resize_strategy", "letterbox"),
            "help": "Placement of the resized image inside the letterbox canvas.",
            "section": section,
            "icon": icon,
        },
        {
            "key": "calibration.preprocessing.color_format",
            "label": "Color Format",
            "type": "select",
            "options": list(COLOR_FORMATS),
            "option_labels": {
                "rgb": "RGB",
                "bgr": "BGR",
            },
            "default": DEFAULT_PREPROCESSING_CONFIG["color_format"],
            "required": False,
            "advanced": advanced,
            "help": "Channel order emitted in prepared calibration tensors.",
            "section": section,
            "icon": icon,
        },
    ]


class VendorAdapter(ABC):
    """Single contract between the ToEdge UI/Core and any vendor backend."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable vendor name shown in the UI."""

    @property
    @abstractmethod
    def slug(self) -> str:
        """URL-safe identifier (e.g. 'qualcomm', 'hailo')."""

    @property
    def card_title(self) -> str:
        """Title displayed on the landing page vendor card."""
        return self.name

    @property
    def description(self) -> str:
        """Short subtitle displayed on the landing page vendor card."""
        return ""

    @property
    def icon(self) -> str:
        """Material icon name for the landing page vendor card."""
        return "memory"

    @property
    def enabled(self) -> bool:
        """Whether this vendor is selectable in the UI."""
        return True

    @property
    def export_hint(self) -> str:
        """Helper text shown below the Export button describing generated artifacts."""
        return "Exports compiled model artifacts into the configured output directory."

    def to_registry_entry(self) -> dict:
        """Build the vendor registry entry consumed by the UI landing grid and routes."""
        return {
            "name": self.card_title,
            "desc": self.description,
            "icon": self.icon,
            "adapter": self,
            "enabled": self.enabled,
        }

    def summarize_settings(self, config: dict) -> str:
        """Create a concise summary of effective quantization, target, and optimization settings for a run."""
        quant = (config or {}).get("quantization", {}) or {}
        w_bits = quant.get("weights_bitwidth")
        a_bits = quant.get("act_bitwidth")
        if w_bits is not None and a_bits is not None:
            return f"W{w_bits}/A{a_bits}"
        return "Default"

    def artifact_candidates(
        self,
        out_dir: Path,
        out_name: str,
        config: dict,
    ) -> tuple[list[Path], list[Path]]:
        """Return `(primary_candidates, companion_candidates)` expected in `out_dir` for `out_name`."""
        return [], []

    def require_all_primary_artifacts(self) -> bool:
        """Return True if all primary candidate files must be present (e.g. Qualcomm .cpp + .bin pair)."""
        return False

    def format_artifact_name(self, out_name: str, existing_primary: list[Path]) -> str:
        """Return display name for discovered primary artifacts (or expected default filename)."""
        if existing_primary:
            return existing_primary[0].name
        return out_name

    @property
    def config_template_path(self) -> Path:
        """Path to the default YAML config template for this vendor."""
        return PROJECT_ROOT / "config_templates" / f"{self.slug}.yaml"

    @property
    def active_config_path(self) -> Path:
        """Path to the live config consumed by the conversion container."""
        return PROJECT_ROOT / "vendor_containers" / self.slug / "cmon" / "config.yaml"

    @property
    def cmon_dir(self) -> Path:
        """Host path to this vendor's cmon workspace (follows active_config_path overrides in tests)."""
        return self.active_config_path.parent

    @property
    def calibration_format(self) -> CalibrationFormat:
        """Output format produced by the calibration image preprocessing pipeline."""
        return "individual_nchw_float"

    @property
    def max_calibration_samples(self) -> int:
        """Maximum number of images sampled when building calibration tensors."""
        return 100

    @property
    def uses_local_calibration(self) -> bool:
        """Return True if this vendor worker consumes a local calibration dataset."""
        return any(f.get("key") == "calibration.directory" for f in self.config_fields)

    @property
    def requires_calibration_pngs(self) -> bool:
        """Return True if synthetic calibration should also emit `(W, H)` `.png` images alongside `.npy`."""
        return False

    @property
    @abstractmethod
    def config_fields(self) -> list[dict]:
        """Return an ordered list of field descriptors for the UI."""

    @abstractmethod
    def input_error(self, inputs: list[dict]) -> str | None:
        """Return a blocking error message if the inspected ONNX inputs are unsupported, else None."""

    def config_error(self, config: dict) -> str | None:
        """Return a blocking error message if the vendor configuration has unsupported option combinations, else None."""
        return self.path_config_error(config)

    def path_config_error(self, config: dict) -> str | None:
        """Validate that configured output name, output directory, and calibration directory stay within workspace bounds."""
        cfg = config or {}
        out_cfg = cfg.get("output") or {}
        if isinstance(out_cfg, dict):
            raw_name = out_cfg.get("name")
            if raw_name is not None and str(raw_name).strip():
                try:
                    validate_output_name(str(raw_name))
                except ValueError as exc:
                    return str(exc)
            raw_dir = out_cfg.get("directory")
            if raw_dir is not None and str(raw_dir).strip():
                try:
                    resolve_cmon_path(self.cmon_dir, str(raw_dir))
                except ValueError as exc:
                    return str(exc)
        cal_cfg = cfg.get("calibration") or {}
        if isinstance(cal_cfg, dict):
            raw_cal = cal_cfg.get("directory")
            if raw_cal is not None and str(raw_cal).strip():
                try:
                    resolve_cmon_path(self.cmon_dir, str(raw_cal))
                except ValueError as exc:
                    return str(exc)
        return None

    def sync_config_with_inputs(self, config: dict, model_path: str, inputs: list[dict]) -> dict:
        """Update canonical model/calibration keys and any vendor-specific YAML keys."""
        return config_with_inputs(config, model_path, inputs)

    def on_model_uploaded(self, config: dict, model_profile: dict | None) -> dict[str, object]:
        """Optional hook called after ONNX upload & profiling; returns `{dotted_key: value}` config updates."""
        return {}

    def preprocessing_config_error(self, config: dict) -> str | None:
        """Validate `calibration.preprocessing` if present in `config`."""
        cal_cfg = (config or {}).get("calibration")
        if isinstance(cal_cfg, dict) and "preprocessing" in cal_cfg:
            return validate_preprocessing_config(cal_cfg.get("preprocessing"))
        return None

    @staticmethod
    def preprocessing_config_fields(
        *,
        section: str = "Image Preprocessing",
        icon: str = "tune",
        advanced: bool = False,
    ) -> list[dict]:
        """Convenience static accessor for `preprocessing_config_fields()`."""
        return preprocessing_config_fields(section=section, icon=icon, advanced=advanced)

    def prepare_calibration(self, config: dict, dest_dir: Path | None = None) -> int:
        """Convert staged calibration/images/* into vendor .npy tensor(s) in dest_dir."""
        cal_dir = dest_dir or (self.cmon_dir / "calibration")
        images_dir = cal_dir / "images"
        target_h, target_w, dtype, layout = resolve_target_hw_dtype_and_layout(config, self.cmon_dir)
        cal_cfg = (config or {}).get("calibration") or {}
        prep_cfg = cal_cfg.get("preprocessing") if isinstance(cal_cfg, dict) else None
        prep = prep_cfg if isinstance(prep_cfg, dict) else {}
        norm_cfg = cal_cfg.get("normalization") if isinstance(cal_cfg, dict) else None
        return generate_calibration_dataset(
            images_dir=images_dir,
            output_dir=cal_dir,
            target_h=target_h,
            target_w=target_w,
            dtype=dtype,
            fmt=self.calibration_format,
            max_samples=self.max_calibration_samples,
            overwrite=True,
            layout=layout,
            use_cache=True,
            resize_strategy=str(prep.get("resize_strategy") or DEFAULT_PREPROCESSING_CONFIG["resize_strategy"]),
            interpolation=str(prep.get("interpolation") or DEFAULT_PREPROCESSING_CONFIG["interpolation"]),
            pad_value=int(prep["pad_value"]) if prep.get("pad_value") is not None else int(DEFAULT_PREPROCESSING_CONFIG["pad_value"]),
            pad_position=str(prep.get("pad_position") or DEFAULT_PREPROCESSING_CONFIG["pad_position"]),
            color_format=str(prep.get("color_format") or DEFAULT_PREPROCESSING_CONFIG["color_format"]),
            normalization=norm_cfg if isinstance(norm_cfg, dict) else None,
        )

    def prepare_synthetic_calibration(
        self,
        config: dict,
        dest_dir: Path | None = None,
        inputs: list[dict] | None = None,
        seed: int = 42,
    ) -> int:
        """Generate a deterministic synthetic calibration dataset matching the ONNX input tensor."""
        cal_dir = dest_dir or (self.cmon_dir / "calibration")
        resolved_inputs = inputs
        if not resolved_inputs:
            model_cfg = (config or {}).get("model") or {}
            if model_cfg.get("inputs"):
                resolved_inputs = list(model_cfg["inputs"])
            elif model_cfg.get("path"):
                model_file = resolve_cmon_path(self.cmon_dir, str(model_cfg["path"]))
                resolved_inputs = inspect_inputs(model_file)
        if not resolved_inputs:
            raise ValueError("Cannot generate synthetic calibration without an inspected ONNX input tensor.")

        inp = resolved_inputs[0]
        shape = inp["shape"]
        dtype = inp.get("dtype", "float32")
        try:
            _, _, layout = extract_shape_hw_and_layout(shape)
        except ValueError:
            layout = "NCHW"

        raw_num = (
            ((config or {}).get("calibration") or {}).get("num_samples")
            if getattr(self, "synthetic_calibration_uses_num_samples", True)
            else None
        )
        try:
            num_samples = int(raw_num) if raw_num is not None else DEFAULT_SYNTHETIC_SAMPLES
        except (TypeError, ValueError):
            num_samples = DEFAULT_SYNTHETIC_SAMPLES
        num_samples = max(1, min(num_samples, self.max_calibration_samples))

        return generate_synthetic_calibration_dataset(
            output_dir=cal_dir,
            shape=shape,
            dtype=dtype,
            fmt=self.calibration_format,
            num_samples=num_samples,
            seed=seed,
            layout=layout,  # type: ignore[arg-type]
            write_pngs=self.requires_calibration_pngs,
        )

    @staticmethod
    def calibration_folder_field(help_text: str) -> dict:
        return {
            "key": "calibration.directory",
            "label": "Calibration Directory",
            "type": "folder",
            "advanced": False,
            "required": False,
            "optional": True,
            "default": "calibration/",
            "help": help_text,
            "section": "Calibration",
            "icon": "tune",
        }

    @staticmethod
    def quantization_fields(advanced: bool = True) -> list[dict]:
        return [
            {
                "key": "quantization.weights_bitwidth",
                "label": "Weights Bitwidth",
                "type": "select",
                "options": [4, 8, 16],
                "default": 8,
                "advanced": advanced,
                "required": False,
                "help": "Bit-width for weight quantization.",
                "section": "Quantization",
                "icon": "compress",
            },
            {
                "key": "quantization.act_bitwidth",
                "label": "Activation Bitwidth",
                "type": "select",
                "options": [8, 16],
                "default": 8,
                "advanced": advanced,
                "required": False,
                "help": "Bit-width for activation quantization.",
                "section": "Quantization",
                "icon": "compress",
            },
            {
                "key": "quantization.float_bitwidth",
                "label": "Float Fallback Bitwidth",
                "type": "select",
                "options": [16, 32],
                "default": 16,
                "advanced": advanced,
                "required": False,
                "help": "Bit-width for layers kept in floating point.",
                "section": "Quantization",
                "icon": "compress",
            },
        ]

    @staticmethod
    def output_fields(advanced: bool = False) -> list[dict]:
        return [
            {
                "key": "output.name",
                "label": "Output Name",
                "type": "text",
                "default": "model",
                "advanced": advanced,
                "required": False,
                "help": "Base filename for the generated model.",
                "section": "Output",
                "icon": "folder_open",
            },
            {
                "key": "output.note",
                "label": "Export Note",
                "type": "text",
                "default": "",
                "optional": True,
                "required": False,
                "advanced": True,
                "help": "Optional note saved as note.txt alongside the exported run artifacts.",
                "section": "Output",
                "icon": "description",
            },
        ]

    def load_template_defaults(self) -> dict:
        """Load the baseline configuration dict from `config_templates/<slug>.yaml`."""
        try:
            if self.config_template_path.is_file():
                return load_config(str(self.config_template_path))
        except Exception:
            pass
        return {}

    def default_for_field(
        self,
        field: dict,
        template_cfg: dict | None = None,
        docker_version: str | None = None,
    ) -> object:
        """Return the resolved default value for `field` from `config_templates/<slug>.yaml` or `field['default']`."""
        tpl = template_cfg if template_cfg is not None else self.load_template_defaults()
        val = get_nested(tpl, field["key"]) if isinstance(tpl, dict) else None
        if val is None and "default" in field:
            val = field["default"]
        options_fn = field.get("options_for_version")
        if callable(options_fn):
            allowed = list(options_fn(docker_version))
            if allowed and val not in allowed:
                val = allowed[0]
        return deepcopy(val)

    @staticmethod
    def _has_explicit_key(mapping: dict, dotted_key: str) -> bool:
        cur: object = mapping
        for part in dotted_key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return False
            cur = cur[part]
        return True

    def apply_config_defaults(
        self,
        config: dict,
        *,
        advanced_only: bool = False,
        docker_version: str | None = None,
    ) -> dict:
        """
        Populate omitted configuration keys from `config_templates/<slug>.yaml` and `config_fields`
        without overwriting keys already explicitly present in `config` (such as an intentionally empty string).
        """
        tpl = self.load_template_defaults()
        eff_ver = docker_version or str((config or {}).get("docker_version") or "").strip() or None

        def _merge_missing_sections(dst: dict, src: dict, prefix: str = "") -> None:
            for k, v in src.items():
                if not prefix and k == "model":
                    continue
                dotted = f"{prefix}.{k}" if prefix else k
                if isinstance(v, dict):
                    existing = dst.get(k)
                    if existing is None:
                        if not advanced_only or not any(
                            not f.get("advanced", False) and (f["key"] == dotted or f["key"].startswith(f"{dotted}."))
                            for f in self.config_fields
                        ):
                            dst[k] = deepcopy(v)
                        else:
                            sub: dict = {}
                            _merge_missing_sections(sub, v, dotted)
                            if sub:
                                dst[k] = sub
                    elif isinstance(existing, dict):
                        _merge_missing_sections(existing, v, dotted)
                else:
                    if k not in dst:
                        is_non_adv_field = any(
                            f["key"] == dotted and not f.get("advanced", False)
                            for f in self.config_fields
                        )
                        if not (advanced_only and is_non_adv_field):
                            dst[k] = deepcopy(v)

        if isinstance(tpl, dict):
            _merge_missing_sections(config, tpl)

        for field in self.config_fields:
            if advanced_only and not field.get("advanced", False):
                continue
            key = field["key"]
            if not self._has_explicit_key(config, key):
                default_val = self.default_for_field(field, template_cfg=tpl, docker_version=eff_ver)
                if default_val is not None:
                    set_nested(config, key, default_val)
        return config

    def count_modified_advanced_fields(self, config: dict) -> int:
        """Count how many `'advanced': True` fields in `config` differ from `config_templates/<slug>.yaml` defaults."""
        tpl = self.load_template_defaults()
        eff_ver = str((config or {}).get("docker_version") or "").strip() or None
        modified = 0
        for field in self.config_fields:
            if not field.get("advanced", False):
                continue
            key = field["key"]
            default_val = self.default_for_field(field, template_cfg=tpl, docker_version=eff_ver)
            cur_val = get_nested(config, key)
            if cur_val is None:
                continue
            ftype = field.get("type")
            if key == "optimize.model_script":
                cur_str = str(cur_val or "").strip()
                def_str = str(default_val or "model_script.alls").strip()
                if cur_str and cur_str != def_str:
                    modified += 1
                elif cur_str == def_str and def_str:
                    try:
                        local_script = resolve_cmon_path(self.cmon_dir, cur_str)
                        bundled_script = PROJECT_ROOT / "vendor_containers" / self.slug / "cmon" / def_str
                        if (
                            local_script.is_file()
                            and bundled_script.is_file()
                            and local_script.resolve() != bundled_script.resolve()
                            and local_script.read_bytes() != bundled_script.read_bytes()
                        ):
                            modified += 1
                    except Exception:
                        pass
                continue
            if key.endswith(".directory"):
                if str(cur_val).strip().rstrip("/") != str(default_val or "").strip().rstrip("/"):
                    modified += 1
                continue
            if ftype in ("number", "slider") or isinstance(default_val, (int, float)) and not isinstance(default_val, bool):
                try:
                    if float(cur_val) != float(default_val):
                        modified += 1
                except (TypeError, ValueError):
                    if cur_val != default_val:
                        modified += 1
                continue
            if isinstance(default_val, list):
                norm_cur = (
                    [x for x in cur_val if str(x).strip()]
                    if isinstance(cur_val, list)
                    else [s.strip() for s in str(cur_val).split(",") if s.strip()]
                    if str(cur_val or "").strip()
                    else []
                )
                norm_def = [x for x in default_val if str(x).strip()]
                if norm_cur != norm_def:
                    modified += 1
                continue
            if str(cur_val if cur_val is not None else "").strip() != str(default_val if default_val is not None else "").strip():
                modified += 1
        return modified

    def has_advanced_config_error(self, config: dict) -> bool:
        """Return True if `config` has a validation error attributable to an `'advanced': True` setting."""
        tpl = self.load_template_defaults()
        eff_ver = str((config or {}).get("docker_version") or "").strip() or None
        probe = deepcopy(config or {})
        for field in self.config_fields:
            if field.get("advanced", False):
                continue
            def_val = self.default_for_field(field, template_cfg=tpl, docker_version=eff_ver)
            if def_val is not None:
                set_nested(probe, field["key"], def_val)
        if self.config_error(probe) is not None:
            return True
        if any(f.get("key") == "optimize.model_script" and f.get("advanced", False) for f in self.config_fields):
            raw_script = str(get_nested(probe, "optimize.model_script") or "").strip()
            if raw_script:
                try:
                    sp = resolve_cmon_path(self.cmon_dir, raw_script)
                except ValueError:
                    return True
                if not (sp.is_file() and sp.stat().st_size > 0):
                    bundled = PROJECT_ROOT / "vendor_containers" / self.slug / "cmon" / "model_script.alls"
                    if not (raw_script == "model_script.alls" and bundled.is_file() and bundled.stat().st_size > 0):
                        return True
        return False

    @abstractmethod
    def docker_image(self) -> str:
        """Return the default Docker image name used for conversion."""

    def image_repo(self) -> str:
        """Return the Docker image repository prefix (e.g. 'qairt-local', 'localhost:5000/qairt-local')."""
        repo, _ = parse_image_repo_and_version(self.docker_image())
        return repo

    def default_image_version(self) -> str:
        """Return the default tag/digest version portion of docker_image()."""
        _, ver = parse_image_repo_and_version(self.docker_image())
        return ver or "latest"

    def image_for_version(self, version: str | None = None) -> str:
        """Build `<image_repo>:<version>` (or `@sha256:...`) for a selected version tag."""
        ver = str(version or "").strip()
        if not ver:
            return self.docker_image()
        return format_image_reference(self.image_repo(), ver)

    def resolve_docker_image(self, config: dict | None = None) -> str:
        """Resolve the active Docker image tag from config['docker_version'] or default docker_image()."""
        if isinstance(config, dict):
            selected = str(config.get("docker_version") or "").strip()
            if selected:
                return self.image_for_version(selected)
        return self.docker_image()

    def on_docker_version_change(self, config: dict, version: str | None) -> dict[str, tuple[list, object]]:
        """
        Reconcile version-dependent fields when the selected SDK/container version changes.

        Returns `{field_key: (allowed_options, selected_value)}` for any field in
        `config_fields` that defines an `options_for_version` callable.
        """
        updates: dict[str, tuple[list, object]] = {}
        for field in self.config_fields:
            options_fn = field.get("options_for_version")
            if not callable(options_fn):
                continue
            key = field["key"]
            allowed = list(options_fn(version))
            if not allowed:
                continue
            has_key = self._has_explicit_key(config, key)
            current = get_nested(config, key)
            if has_key and (current is None or (isinstance(current, str) and not current.strip())):
                updates[key] = (allowed, "")
                continue
            chosen = current if current in allowed else allowed[0]
            set_nested(config, key, chosen)
            updates[key] = (allowed, chosen)
        return updates

    def docker_volumes(self, job_dir: Path) -> dict:
        """Return volume mounts for the conversion container."""
        return {
            str(self.cmon_dir): {"bind": "/workspace/cmon", "mode": "rw"},
        }

    @abstractmethod
    def docker_command(self, config_path: Path) -> list[str]:
        """Return the command to execute inside the conversion container."""

    @property
    def supports_analytics(self) -> bool:
        """Return True if this vendor supports pre-compile layer noise / sensitivity analytics."""
        return False

    def analytics_docker_image(self) -> str:
        """Return the Docker image used to execute analytics (defaults to the vendor's conversion image)."""
        return self.docker_image()

    def analytics_image_requirement_label(self) -> str | None:
        """
        Return a display label for the required analytics container when different from the vendor's
        primary SDK container (e.g. `'ONNX Utilities (onnx-local:1.0)'`), else None.
        """
        if not self.supports_analytics:
            return None
        analytics_img = self.analytics_docker_image()
        onnx_img = onnx_docker_image()
        analytics_repo, _ = parse_image_repo_and_version(analytics_img)
        onnx_repo, _ = parse_image_repo_and_version(onnx_img)
        if analytics_img == onnx_img or (analytics_repo and analytics_repo == onnx_repo):
            return f"ONNX Utilities ({analytics_img})"
        if analytics_img != self.docker_image():
            return analytics_img
        return None

    @staticmethod
    def onnx_analytics_config_fields(default_data_count: int = 8) -> list[dict]:
        """Convenience static accessor for `onnx_analytics_config_fields()`."""
        return onnx_analytics_config_fields(default_data_count=default_data_count)

    def _resolve_analytics_output_file(self, config: dict | None, filename: str) -> Path:
        """Resolve `<output.directory>/<filename>` safely within `self.cmon_dir`."""
        out_cfg = (config or {}).get("output")
        raw_dir = "output/"
        if isinstance(out_cfg, dict) and str(out_cfg.get("directory") or "").strip():
            raw_dir = str(out_cfg["directory"]).strip()
        out_dir = resolve_cmon_path(self.cmon_dir, raw_dir)
        return resolve_cmon_path(self.cmon_dir, out_dir / filename)

    def analytics_docker_command(self, config_path: Path) -> list[str] | None:
        """Return the container command to run layer noise / sensitivity analytics, or None if unsupported."""
        return None

    def analytics_report_path(self, config: dict) -> Path | None:
        """Return the host path to the generated HTML analytics report, or None if unsupported."""
        return None

    def analytics_summary_path(self, config: dict) -> Path | None:
        """Return the host path to the generated JSON analytics summary, or None if unsupported."""
        return None

    def suggest_analytics_overrides(self, summary: dict | None, config: dict) -> dict:
        """
        Optional hook returning analytics-driven override suggestions:
        `{"target_key": str, "lines": list[str], "note": str | None}` (or `{}` if none).
        """
        return {}

    def build_effective_script(self, config: dict) -> dict | None:
        """
        Optional hook returning the effective compiler script preview/download payload:
        `{"uploaded_text": str, "effective_text": str, "changed": bool, "filename": str}`.
        Returns `None` for vendors without a generated/patched model script.
        """
        return None

    @property
    def supports_preflight(self) -> bool:
        """Return True if this vendor supports an in-container environment preflight check."""
        return False

    def run_preflight(self, force_refresh: bool = False, config: dict | None = None) -> dict | None:
        """
        Optional hook executing an environment preflight probe inside the vendor container.

        `config` selects the SDK version (`docker_version`) to probe; without it the default image is used.
        """
        return None

    def evaluate_effective_settings(
        self,
        config: dict,
        preflight: dict | None,
        dataset_size: int | None,
    ) -> dict | None:
        """Optional hook contrasting requested vs. effective optimization settings."""
        return None
