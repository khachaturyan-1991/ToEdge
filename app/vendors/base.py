"""Abstract base class and shared defaults for vendor adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

from app.core.calibration_pipeline import (
    CalibrationFormat,
    generate_calibration_dataset,
    resolve_target_hw_and_dtype,
    resolve_target_hw_dtype_and_layout,
)
from app.core.config import get_nested, set_nested
from app.core.docker_runner import format_image_reference, parse_image_repo_and_version
from app.core.model_inputs import config_with_inputs
from app.core.workspace_paths import resolve_cmon_path, validate_output_name

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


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

    def prepare_calibration(self, config: dict, dest_dir: Path | None = None) -> int:
        """Convert staged calibration/images/* into vendor .npy tensor(s) in dest_dir."""
        cal_dir = dest_dir or (self.cmon_dir / "calibration")
        images_dir = cal_dir / "images"
        target_h, target_w, dtype, layout = resolve_target_hw_dtype_and_layout(config, self.cmon_dir)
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
        )

    @staticmethod
    def calibration_folder_field(help_text: str) -> dict:
        return {
            "key": "calibration.directory",
            "label": "Calibration Directory",
            "type": "folder",
            "help": help_text,
            "section": "Calibration",
            "icon": "tune",
        }

    @staticmethod
    def quantization_fields() -> list[dict]:
        return [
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
        ]

    @staticmethod
    def output_fields(dir_help: str = "Directory where compiled artifacts are written.") -> list[dict]:
        return [
            {
                "key": "output.directory",
                "label": "Output Directory",
                "type": "text",
                "help": dir_help,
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
            current = get_nested(config, key)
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
