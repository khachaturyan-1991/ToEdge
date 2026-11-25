"""Background Docker image builder for vendor SDK containers (/install page)."""

from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import shutil
from threading import Lock

import docker

from app.core.docker_runner import format_docker_error, normalize_workspace_ownership

_BUILD_LOCKS_GUARD = Lock()
_BUILD_LOCKS: dict[str, Lock] = {}

QUALCOMM_QAIRT_VERSIONS: list[str] = [
    "2.45.0.260326",
]


def get_build_lock(vendor_slug: str) -> Lock:
    """Return a per-vendor build lock so concurrent builds of the same vendor are prevented."""
    with _BUILD_LOCKS_GUARD:
        lock = _BUILD_LOCKS.get(vendor_slug)
        if lock is None:
            lock = Lock()
            _BUILD_LOCKS[vendor_slug] = lock
        return lock


def available_disk_gb(path: str | Path = "/workspace") -> float:
    """Return available disk space in GiB for `/workspace` (falling back to repository root)."""
    target = Path(path)
    if not target.exists():
        target = Path(__file__).resolve().parent.parent.parent
    usage = shutil.disk_usage(target)
    return usage.free / (1024 ** 3)


def find_hailo_wheels(hailo_dir: Path) -> list[Path]:
    """Return sorted .whl files present in vendor_containers/hailo/."""
    if not hailo_dir.is_dir():
        return []
    return sorted(p for p in hailo_dir.glob("*.whl") if p.is_file())


class ImageBuildJob:
    """Stream a vendor Dockerfile build via the Docker low-level API."""

    def __init__(
        self,
        vendor_slug: str,
        context_dir: Path,
        tag: str,
        buildargs: dict[str, str] | None = None,
    ):
        self.vendor_slug = vendor_slug
        self.context_dir = Path(context_dir)
        self.tag = tag
        self.buildargs = dict(buildargs or {})
        self.status = "pending"
        self.logs: deque[str] = deque(maxlen=1500)
        self.error: str | None = None

    def start(self, client_factory=docker.from_env) -> None:
        build_lock = get_build_lock(self.vendor_slug)
        if not build_lock.acquire(blocking=False):
            self.status = "failed"
            self.error = f"Another {self.vendor_slug} SDK build is already running."
            return

        client = None
        try:
            self.status = "running"
            dockerfile = self.context_dir / "Dockerfile"
            if not dockerfile.is_file():
                raise FileNotFoundError(f"Dockerfile not found at {dockerfile}")

            platform = os.environ.get("TARGET_PLATFORM") or "linux/amd64"
            self.logs.append(
                f"Building {self.tag} from {self.context_dir} (platform={platform})...\n"
            )
            client = client_factory()
            stream = client.api.build(
                path=str(self.context_dir),
                dockerfile="Dockerfile",
                tag=self.tag,
                buildargs=self.buildargs,
                platform=platform,
                rm=True,
                decode=True,
            )
            for chunk in stream:
                if not isinstance(chunk, dict):
                    continue
                if "stream" in chunk and chunk["stream"]:
                    self.logs.append(str(chunk["stream"]))
                elif "status" in chunk and chunk["status"]:
                    progress = chunk.get("progress", "")
                    line = f"{chunk['status']} {progress}".strip() + "\n"
                    self.logs.append(line)
                if "error" in chunk or "errorDetail" in chunk:
                    detail = chunk.get("error") or chunk.get("errorDetail", {}).get(
                        "message", "Docker build failed."
                    )
                    raise RuntimeError(str(detail).strip())

            self.logs.append(f"\nSuccessfully built and tagged {self.tag}\n")
            self.status = "completed"
        except Exception as exc:
            self.error = format_docker_error(exc)
            self.logs.append(f"\nBuild failed: {self.error}\n")
            self.status = "failed"
        finally:
            normalize_workspace_ownership(self.context_dir)
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
            build_lock.release()
