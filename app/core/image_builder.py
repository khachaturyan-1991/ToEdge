"""Background Docker image builder for vendor SDK containers (/install page)."""

from __future__ import annotations

from collections import deque
import hashlib
import os
from pathlib import Path
import re
import shutil
from threading import Lock
import zipfile

import docker

from app.core.docker_runner import format_docker_error, normalize_workspace_ownership

_BUILD_LOCKS_GUARD = Lock()
_BUILD_LOCKS: dict[str, Lock] = {}
_QAIHUB_TOKEN_LOCK = Lock()


def redact_secret(text: str, secret: str | None) -> str:
    """Replace any occurrence of `secret` in `text` with '***REDACTED***'."""
    cleaned_text = str(text or "")
    cleaned_secret = str(secret or "").strip()
    if not cleaned_secret:
        return cleaned_text
    return cleaned_text.replace(cleaned_secret, "***REDACTED***")

SUPPORTED_SDK_VERSIONS: dict[str, tuple[str, ...]] = {
    "qualcomm": ("2.45", "2.45.0.260326"),
    "qaihub": ("1.0", "0.28.0"),
    "hailo": ("5.3", "5.3.0"),
    "nxp": ("1.0",),
    "deepx": ("1.0", "2.1.0"),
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
            script = (
                "python -c 'import configparser, os, pathlib, subprocess, sys; "
                "tok = os.environ[\"QAI_HUB_API_TOKEN\"].strip(); "
                "ini = pathlib.Path.home() / \".qai_hub\" / \"client.ini\"; "
                "ini.parent.mkdir(parents=True, exist_ok=True); "
                "res = subprocess.run([\"qai-hub\", \"configure\", \"--api_token\", tok], capture_output=True, text=True); "
                "if res.returncode != 0: "
                "    err = ((res.stderr or res.stdout or \"qai-hub configure failed\").replace(tok, \"***REDACTED***\")).strip(); "
                "    sys.stderr.write(err + \"\\n\"); "
                "    sys.exit(res.returncode); "
                "cp = configparser.ConfigParser(); "
                "cp.read(ini, encoding=\"utf-8\") if ini.is_file() else None; "
                "actual = cp.get(\"api\", \"api_token\", fallback=\"\").strip() if cp.has_section(\"api\") else \"\"; "
                "if actual != tok: "
                "    sys.stderr.write(\"qai-hub configure exited 0 but did not update client.ini api_token.\\n\"); "
                "    sys.exit(2); "
                "ini.chmod(0o600); "
                "sys.exit(0)'"
            )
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
            if "QAIRT_ZIP" in self.buildargs:
                zip_path = self.context_dir / self.buildargs["QAIRT_ZIP"]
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
            if "HAILO_WHL" in self.buildargs:
                whl_path = self.context_dir / self.buildargs["HAILO_WHL"]
                if not whl_path.is_file():
                    raise FileNotFoundError(f"HAILO_WHL wheel not found at {whl_path}")
                with zipfile.ZipFile(whl_path, "r") as zf:
                    if not zf.namelist():
                        raise ValueError(f"HAILO_WHL wheel is empty: {whl_path}")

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
