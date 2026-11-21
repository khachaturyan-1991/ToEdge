"""Abstract base class for vendor adapters."""

from abc import ABC, abstractmethod
from pathlib import Path


class VendorAdapter(ABC):
    """Common interface that every vendor adapter must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable vendor name shown in the UI."""

    @property
    @abstractmethod
    def slug(self) -> str:
        """URL-safe identifier (e.g. 'qualcomm', 'hailo')."""

    @property
    @abstractmethod
    def config_template_path(self) -> Path:
        """Path to the default YAML config template for this vendor."""

    @property
    @abstractmethod
    def config_fields(self) -> list[dict]:
        """Return a list of field descriptors for the UI.

        Each dict should contain:
            key   – dotted YAML path  (e.g. 'quantization.weights_bitwidth')
            label – human-readable label
            type  – 'text' | 'number' | 'select' | 'path'
            options – (optional) list of choices for 'select' type
            help  – (optional) tooltip text
        """

    @abstractmethod
    def docker_image(self) -> str:
        """Return the Docker image name used for conversion."""

    @abstractmethod
    def docker_volumes(self, job_dir: Path) -> dict:
        """Return volume mounts for the conversion container."""

    @abstractmethod
    def docker_command(self, config_path: Path) -> list[str]:
        """Return the command to execute inside the conversion container."""
