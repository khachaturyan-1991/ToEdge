"""Background Docker image builder for vendor SDK containers (/install page)."""

from __future__ import annotations

from collections import deque
import hashlib
import os
from pathlib import Path
import re
import shutil
from threading import Lock
import time
import zipfile

import docker

from app.core.docker_runner import (
    format_docker_error,
    invalidate_image_check_cache,
    normalize_workspace_ownership,
    parse_image_repo_and_version,
)

_BUILD_LOCKS_GUARD = Lock()
_BUILD_LOCKS: dict[str, Lock] = {}
_ACTIVE_BUILD_JOBS: dict[str, "ImageBuildJob"] = {}
_QAIHUB_TOKEN_LOCK = Lock()


def redact_secret(text: str, secret: str | None) -> str:
    """Replace any occurrence of `secret` in `text` with '***REDACTED***'."""
    cleaned_text = str(text or "")
    cleaned_secret = str(secret or "").strip()
    if not cleaned_secret:
        return cleaned_text
    return cleaned_text.replace(cleaned_secret, "***REDACTED***")

DEFAULT_DX_COM_VERSION = "2.4.1"
DEFAULT_AXELERA_SDK_VERSION = "1.9.0"
DEFAULT_NXP_NEUTRON_SDK_VERSION = "3.3.0"
NXP_NEUTRON_SDK_VERSIONS: tuple[str, ...] = ("3.3.0", "3.1.1")

SUPPORTED_SDK_VERSIONS: dict[str, tuple[str, ...]] = {
    "qualcomm": ("2.45", "2.45.0.260326"),
    "qaihub": ("1.0", "0.28.0"),
    "hailo": ("5.3", "5.3.0", "5.5", "5.5.0"),
    "nxp": ("3.3.0", "3.1.1", "1.0"),
    "deepx": ("1.0", "2.5.0", "2.4.1", "2.4.0", "2.3.0"),
    "axelera": ("1.9.0",),
}


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file in 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def is_supported_sdk_version(vendor_slug: str, version: str | None) -> bool:
    """Return True if `version` is in the tested/supported set for `vendor_slug`."""
    ver = str(version or "").strip().lstrip("vV")
    if not ver:
        return False
    supported = SUPPORTED_SDK_VERSIONS.get(vendor_slug, ())
    return ver in supported or any(ver.startswith(f"{s}.") for s in supported)

QUALCOMM_QAIRT_VERSIONS: list[str] = [
    "v2.43.0",
    "v2.44.0",
    "v2.45.0",
    "v2.46.0",
    "v2.47.0",
    "v2.48.0",
    "v2.49.0",
    "v2.50.0",
    "v2.51.0",
    "v2.52.0",
]


def normalize_qairt_build_version(version: str) -> str:
    """Return the QAIRT_VERSION build-arg value (stripping any leading 'v' for Qualcomm URL paths)."""
    cleaned = str(version or "").strip()
    if cleaned.lower().startswith("v"):
        cleaned = cleaned[1:]
    return cleaned or "2.45.0.260326"


def extract_hailo_wheel_version(whl_filename: str | Path) -> str:
    """
    Extract the SDK version string from a Hailo Dataflow Compiler .whl filename.

    Example: 'hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl' -> '5.3.0'.
    """
    name = Path(str(whl_filename or "").replace("\\", "/")).name
    match = re.match(r"^hailo_dataflow_compiler-([^-]+)-.*\.whl$", name, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip()
    generic = re.match(r"^[^-]+-([^-]+)-.*\.whl$", name, flags=re.IGNORECASE)
    if generic:
        return generic.group(1).strip()
    return "5.3"


def _analytics_uses_image(job, tag: str) -> bool:
    """
    Return True when a running analytics job uses (or may still be resolving) image `tag`.

    A job that has not resolved its image yet is treated as a user, so a rebuild never
    pulls an image out from under a worker that is about to start.
    """
    target = getattr(job, "target_image", None)
    return target is None or target == tag


def get_build_lock(vendor_slug: str) -> Lock:
    """Return a per-vendor build lock so concurrent builds of the same vendor are coordinated."""
    with _BUILD_LOCKS_GUARD:
        lock = _BUILD_LOCKS.get(vendor_slug)
        if lock is None:
            lock = Lock()
            _BUILD_LOCKS[vendor_slug] = lock
        return lock


def get_active_build_job(vendor_slug: str) -> "ImageBuildJob | None":
    """Return the currently running ImageBuildJob for `vendor_slug`, if any."""
    with _BUILD_LOCKS_GUARD:
        job = _ACTIVE_BUILD_JOBS.get(vendor_slug)
        if job is not None and job.status == "running" and not job.cancelled:
            return job
        return None


def cancel_active_build(vendor_slug: str) -> bool:
    """Cancel any currently running ImageBuildJob for `vendor_slug`."""
    with _BUILD_LOCKS_GUARD:
        job = _ACTIVE_BUILD_JOBS.get(vendor_slug)
    if job is not None:
        job.cancel()
        return True
    return False


def _default_build_client():
    """Create a Docker client with a generous timeout for multi-GB SDK image builds."""
    timeout_raw = (os.environ.get("DOCKER_BUILD_TIMEOUT") or "").strip()
    try:
        timeout_sec = max(60, int(timeout_raw)) if timeout_raw else 3600
    except ValueError:
        timeout_sec = 3600
    return docker.from_env(timeout=timeout_sec)


def _sanitize_dockerignore(text: str, *, strip_suffixes: tuple[str, ...]) -> str:
    """Strip transient archive exclusions left behind by any interrupted build."""
    kept: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        lower = stripped.lower()
        if stripped == ".*.part":
            continue
        if strip_suffixes and not stripped.startswith("*") and lower.endswith(strip_suffixes):
            continue
        kept.append(raw_line)
    return "\n".join(kept).rstrip("\n") + ("\n" if kept else "")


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


def extract_qualcomm_zip_version(zip_filename: str | Path) -> str:
    """
    Extract the SDK version string from a Qualcomm QAIRT .zip filename.

    Examples:
    - 'v2.45.0.260326.zip' -> '2.45.0.260326'
    - 'qairt-v2.50.0.zip' -> '2.50.0'
    """
    name = Path(str(zip_filename or "").replace("\\", "/")).name
    stem = Path(name).stem
    match = re.search(r"v?(\d+(?:\.\d+)+)", stem, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return "2.45"


def find_qualcomm_zips(qualcomm_dir: Path) -> list[Path]:
    """Return sorted .zip files present in vendor_containers/qualcomm/."""
    if not qualcomm_dir.is_dir():
        return []
    return sorted(p for p in qualcomm_dir.glob("*.zip") if p.is_file())


def configure_qaihub_token(
    api_token: str,
    image: str = "qaihub-local:1.0",
    volume_name: str = "qaihub_config",
    client_factory=docker.from_env,
) -> None:
    """
    Configure `qai-hub` inside the persistent Docker volume mounted at `/root/.qai_hub`
    without storing the raw token in `.env` or `config.yaml`.

    Checks the `qai-hub configure` exit status, verifies `/root/.qai_hub/client.ini` was
    actually updated with the new token, serializes writes, and redacts the token from any errors.
    """
    token = str(api_token or "").strip()
    if not token:
        raise ValueError("Enter a non-empty Qualcomm AI Hub API token.")
    if any(ch in token for ch in ("\n", "\r", "\x00")):
        raise ValueError("Invalid characters in Qualcomm AI Hub API token.")

    with _QAIHUB_TOKEN_LOCK:
        client = None
        try:
            client = client_factory()
            client.images.get(image)
            platform = os.environ.get("TARGET_PLATFORM") or "linux/amd64"
            script = """python - <<'PY'
import configparser
import os
import pathlib
import subprocess
import sys

tok = os.environ["QAI_HUB_API_TOKEN"].strip()
ini = pathlib.Path.home() / ".qai_hub" / "client.ini"
ini.parent.mkdir(parents=True, exist_ok=True)
res = subprocess.run(
    ["qai-hub", "configure", "--api_token", tok],
    capture_output=True,
    text=True,
)
if res.returncode != 0:
    raw_err = res.stderr or res.stdout or "qai-hub configure failed"
    safe_err = raw_err.replace(tok, "***REDACTED***").strip()
    sys.stderr.write(safe_err + "\\n")
    sys.exit(res.returncode)

cp = configparser.ConfigParser()
if ini.is_file():
    cp.read(ini, encoding="utf-8")
actual = cp.get("api", "api_token", fallback="").strip() if cp.has_section("api") else ""
if actual != tok:
    sys.stderr.write("qai-hub configure exited 0 but did not update client.ini api_token.\\n")
    sys.exit(2)

ini.chmod(0o600)
sys.exit(0)
PY"""
            client.containers.run(
                image,
                command=["bash", "-lc", script],
                volumes={volume_name: {"bind": "/root/.qai_hub", "mode": "rw"}},
                environment={"QAI_HUB_API_TOKEN": token},
                platform=platform,
                remove=True,
            )
        except Exception as exc:
            safe_msg = redact_secret(format_docker_error(exc), token)
            raise RuntimeError(safe_msg) from None
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass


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
        self.cancelled = False
        self._client = None
        self._stream = None

    def cancel(self) -> None:
        """Abort an in-flight Docker build stream so a fresh installation can proceed immediately."""
        self.cancelled = True
        stream = self._stream
        self._stream = None
        if stream is not None and hasattr(stream, "close"):
            try:
                stream.close()
            except Exception:
                pass
        client = self._client
        self._client = None
        if client is not None:
            try:
                api = getattr(client, "api", None)
                if api is not None and hasattr(api, "close"):
                    api.close()
            except Exception:
                pass
            try:
                client.close()
            except Exception:
                pass

    def _acquire_build_slot(self, wait_timeout: float = 3.0) -> Lock:
        """Cancel any prior build for this vendor and acquire (or rotate) the per-vendor build lock."""
        cancel_active_build(self.vendor_slug)
        lock = get_build_lock(self.vendor_slug)
        acquired = lock.acquire(timeout=max(0.05, float(wait_timeout)))
        if not acquired:
            with _BUILD_LOCKS_GUARD:
                current = _BUILD_LOCKS.get(self.vendor_slug)
                if current is lock:
                    fresh = Lock()
                    fresh.acquire()
                    _BUILD_LOCKS[self.vendor_slug] = fresh
                    lock = fresh
                elif current is not None and current.acquire(blocking=False):
                    lock = current
                else:
                    fresh = Lock()
                    fresh.acquire()
                    _BUILD_LOCKS[self.vendor_slug] = fresh
                    lock = fresh
                _ACTIVE_BUILD_JOBS[self.vendor_slug] = self
            self.logs.append(
                f"Cleared stale {self.vendor_slug} build lock to start a clean installation.\n"
            )
            return lock
        with _BUILD_LOCKS_GUARD:
            _ACTIVE_BUILD_JOBS[self.vendor_slug] = self
        return lock

    def _cleanup_stale_context_tempfiles(self) -> None:
        """Remove stale partial upload `.part` files left in the build context."""
        if not self.context_dir.is_dir():
            return
        cutoff = time.time() - 300.0
        for part_file in self.context_dir.glob(".*.part"):
            try:
                if part_file.is_file() and part_file.stat().st_mtime < cutoff:
                    part_file.unlink(missing_ok=True)
            except OSError:
                pass

    def _target_image_tags(self, images) -> set[str]:
        """Return the target tag plus any alias tags that point at the same image object."""
        tags: set[str] = {self.tag}
        for img in images:
            img_tags = [t for t in (getattr(img, "tags", None) or []) if isinstance(t, str)]
            if self.tag in img_tags:
                tags.update(t for t in img_tags if not t.endswith(":<none>"))
        return tags

    def _cleanup_previous_installation(self, client) -> None:
        """
        Free the target tag before a (re)build without touching other installed SDK versions.

        Only the image being rebuilt (and alias tags of that same image) is removed, so
        `qairt-local:2.45` survives a build of `qairt-local:2.52`. Running containers are never
        force-removed: they may be export or analytics workers that share the image.
        """
        try:
            images = client.images.list()
        except Exception:
            images = None
        target_tags = self._target_image_tags(images) if isinstance(images, (list, tuple)) else {self.tag}

        # 1. Remove leftover, non-running containers of this vendor's build or of the target image
        try:
            containers = client.containers.list(all=True)
        except Exception:
            containers = None
        if isinstance(containers, (list, tuple)):
            for container in containers:
                try:
                    cname = str(getattr(container, "name", "") or "").lstrip("/")
                    if getattr(container, "status", None) == "running":
                        continue
                    attrs = getattr(container, "attrs", None) or {}
                    labels = dict((attrs.get("Config") or {}).get("Labels") or {})
                    cimage_tags = list(getattr(getattr(container, "image", None), "tags", None) or [])
                    matches_vendor = (
                        cname in {f"{self.vendor_slug}-dev", f"toedge-{self.vendor_slug}-build"}
                        or labels.get("toedge.vendor") == self.vendor_slug
                        or any(isinstance(t, str) and t in target_tags for t in cimage_tags)
                    )
                    if matches_vendor:
                        container.remove(force=True)
                        self.logs.append(f"Removed leftover container {cname or getattr(container, 'short_id', '')}\n")
                except Exception:
                    pass

        # 2. Remove only the image being rebuilt so other installed versions stay usable
        if isinstance(images, (list, tuple)):
            tags_to_remove: list[str] = []
            for img in images:
                for tag in getattr(img, "tags", None) or []:
                    if not isinstance(tag, str) or tag.endswith(":<none>"):
                        continue
                    if tag in target_tags and tag not in tags_to_remove:
                        tags_to_remove.append(tag)
            for tag in tags_to_remove:
                try:
                    client.images.remove(image=tag, force=True)
                    self.logs.append(f"Removed previous SDK image {tag}\n")
                except docker.errors.ImageNotFound:
                    continue
                except Exception as exc:
                    self.logs.append(f"Warning: could not remove {tag}: {format_docker_error(exc)}\n")

            # 3. Prune dangling layers left behind by any previous failed build
            try:
                client.images.prune(filters={"dangling": True})
            except Exception:
                pass

    def start(self, client_factory=None, *, wait_timeout: float = 3.0) -> None:
        from app.core.analytics import list_active_analytics_jobs
        from app.core.converter import is_vendor_export_running

        if is_vendor_export_running(self.vendor_slug):
            self.status = "failed"
            self.error = f"Cannot install {self.vendor_slug} SDK while an export job is running."
            return
        if any(
            job.status == "running" and _analytics_uses_image(job, self.tag)
            for job in list_active_analytics_jobs()
        ):
            self.status = "failed"
            self.error = f"Cannot rebuild {self.tag} while a layer-noise analysis is using it."
            return

        acquired_lock = self._acquire_build_slot(wait_timeout=wait_timeout)
        client = None
        dockerignore_path = self.context_dir / ".dockerignore"
        clean_dockerignore: str | None = None
        had_dockerignore = False
        modified_dockerignore = False
        try:
            if self.cancelled:
                self.status = "cancelled"
                self.error = "Installation superseded by a newer build request."
                return

            self.status = "running"
            self._cleanup_stale_context_tempfiles()

            dockerfile = self.context_dir / "Dockerfile"
            if not dockerfile.is_file():
                raise FileNotFoundError(f"Dockerfile not found at {dockerfile}")

            had_dockerignore = dockerignore_path.is_file()
            if had_dockerignore:
                raw_ignore = dockerignore_path.read_text(encoding="utf-8")
                strip_exts: list[str] = []
                if "QAIRT_ZIP" in self.buildargs:
                    strip_exts.append(".zip")
                if "HAILO_WHL" in self.buildargs:
                    strip_exts.append(".whl")
                clean_dockerignore = _sanitize_dockerignore(
                    raw_ignore, strip_suffixes=tuple(strip_exts)
                )
                if clean_dockerignore != raw_ignore:
                    dockerignore_path.write_text(clean_dockerignore, encoding="utf-8")

            extra_ignore_entries: list[str] = [".*.part"]
            if "QAIRT_ZIP" in self.buildargs:
                zip_name = self.buildargs["QAIRT_ZIP"]
                zip_path = self.context_dir / zip_name
                if not zip_path.is_file():
                    raise FileNotFoundError(f"QAIRT_ZIP archive not found at {zip_path}")
                with zipfile.ZipFile(zip_path, "r") as zf:
                    if not zf.namelist():
                        raise ValueError(f"QAIRT_ZIP archive is empty: {zip_path}")
                computed_sha = compute_sha256(zip_path)
                expected_sha = str(self.buildargs.get("QAIRT_SHA256") or "").strip().lower()
                if expected_sha and computed_sha.lower() != expected_sha:
                    raise ValueError(
                        f"QAIRT_ZIP SHA-256 mismatch: expected {expected_sha}, got {computed_sha}."
                    )
                self.buildargs["QAIRT_SHA256"] = computed_sha
                other_zips = [p.name for p in find_qualcomm_zips(self.context_dir) if p.name != zip_name]
                extra_ignore_entries.extend(other_zips)

            if "HAILO_WHL" in self.buildargs:
                whl_name = self.buildargs["HAILO_WHL"]
                whl_path = self.context_dir / whl_name
                if not whl_path.is_file():
                    raise FileNotFoundError(f"HAILO_WHL wheel not found at {whl_path}")
                with zipfile.ZipFile(whl_path, "r") as zf:
                    if not zf.namelist():
                        raise ValueError(f"HAILO_WHL wheel is empty: {whl_path}")
                other_whls = [p.name for p in find_hailo_wheels(self.context_dir) if p.name != whl_name]
                extra_ignore_entries.extend(other_whls)

            if len(extra_ignore_entries) > 1 or had_dockerignore:
                base_ignore = (clean_dockerignore or "").rstrip("\n")
                extra_lines = "\n".join(extra_ignore_entries)
                dockerignore_path.write_text(
                    f"{base_ignore}\n{extra_lines}\n".lstrip("\n"), encoding="utf-8"
                )
                modified_dockerignore = True

            factory = client_factory if client_factory is not None else _default_build_client
            client = factory()
            self._client = client

            self._cleanup_previous_installation(client)
            if self.cancelled:
                self.status = "cancelled"
                self.error = "Installation superseded by a newer build request."
                return

            platform = os.environ.get("TARGET_PLATFORM") or "linux/amd64"
            self.logs.append(
                f"Building {self.tag} from {self.context_dir} (platform={platform})...\n"
            )
            stream = client.api.build(
                path=str(self.context_dir),
                dockerfile="Dockerfile",
                tag=self.tag,
                buildargs=self.buildargs,
                platform=platform,
                rm=True,
                forcerm=True,
                decode=True,
            )
            self._stream = stream
            for chunk in stream:
                if self.cancelled:
                    self.status = "cancelled"
                    self.error = "Installation superseded by a newer build request."
                    return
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
            if self.cancelled:
                self.status = "cancelled"
                self.error = "Installation superseded by a newer build request."
                self.logs.append("\nPrevious build cancelled.\n")
            else:
                self.error = format_docker_error(exc)
                self.logs.append(f"\nBuild failed: {self.error}\n")
                self.status = "failed"
                if client is not None:
                    try:
                        images = client.images.list()
                        if isinstance(images, (list, tuple)):
                            client.images.prune(filters={"dangling": True})
                    except Exception:
                        pass
        finally:
            invalidate_image_check_cache()
            self._stream = None
            self._client = None
            if modified_dockerignore:
                try:
                    if not had_dockerignore:
                        dockerignore_path.unlink(missing_ok=True)
                    else:
                        dockerignore_path.write_text(clean_dockerignore or "", encoding="utf-8")
                except OSError:
                    pass
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
            with _BUILD_LOCKS_GUARD:
                if _ACTIVE_BUILD_JOBS.get(self.vendor_slug) is self:
                    _ACTIVE_BUILD_JOBS.pop(self.vendor_slug, None)
            try:
                acquired_lock.release()
            except RuntimeError:
                pass
