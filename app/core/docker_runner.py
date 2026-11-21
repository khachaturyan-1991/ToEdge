"""Docker execution and monitoring abstraction (placeholder)."""

from __future__ import annotations

from pathlib import Path


class DockerRunner:
    """Thin wrapper around the Docker SDK for running vendor containers.

    This is scaffolding for Phase 2.  No containers are started yet.
    """

    def run_container(
        self,
        image: str,
        command: list[str] | None = None,
        volumes: dict | None = None,
        environment: dict | None = None,
        working_dir: str | None = None,
    ) -> str:
        """Launch a conversion container and return the container ID."""
        raise NotImplementedError("Docker execution will be added in Phase 2.")

    def stream_logs(self, container_id: str):
        """Yield log lines from a running container."""
        raise NotImplementedError

    def wait(self, container_id: str) -> int:
        """Block until the container exits and return its exit code."""
        raise NotImplementedError
