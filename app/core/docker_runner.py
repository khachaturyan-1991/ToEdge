"""Docker execution, host bind-mount translation, workspace ownership normalization, and daemon diagnostics."""
from pathlib import Path
import os
import re
import stat
import threading
import time

import docker


def detect_host_uid_gid(reference_path: Path | str | None = None) -> tuple[int, int]:
    """
    Determine the target host (UID, GID) for bind-mounted files.

    Prefers HOST_UID/HOST_GID (or PUID/PGID) environment variables, then falls back
    to the owner of `reference_path` on disk, and finally the current process UID/GID.
    """
    env_uid = (os.environ.get("HOST_UID") or os.environ.get("PUID") or "").strip()
    env_gid = (os.environ.get("HOST_GID") or os.environ.get("PGID") or "").strip()

    uid: int | None = int(env_uid) if env_uid.isdigit() else None
    gid: int | None = int(env_gid) if env_gid.isdigit() else None

    if (uid is None or gid is None) and reference_path is not None:
        try:
            st = Path(reference_path).stat()
            if uid is None and st.st_uid != 0:
                uid = int(st.st_uid)
            if gid is None and st.st_gid != 0:
                gid = int(st.st_gid)
        except OSError:
            pass

    if uid is None:
        uid = os.getuid() if hasattr(os, "getuid") else 0
    if gid is None:
        gid = os.getgid() if hasattr(os, "getgid") else 0
    return uid, gid


def normalize_workspace_ownership(
    target_path: Path | str,
    reference_path: Path | str | None = None,
    *,
    widen_world_read: bool = False,
) -> None:
    """
    Repair host UID/GID ownership and owner read/write bits under a bind-mounted path
    without widening restrictive (`0600` / `0700`) group/other permissions unless
    `widen_world_read=True` is explicitly requested.

    Ensures the owner has read/write access (and execute on directories) so the host user
    can always read/delete container-produced files, and chowns root-created artifacts back
    to the host user's UID/GID when running as root.
    """
    root = Path(target_path)
    if not root.exists():
        return
    uid, gid = detect_host_uid_gid(reference_path or root)
    is_root_proc = hasattr(os, "geteuid") and os.geteuid() == 0

    def _fix_single(p: Path) -> None:
        try:
            if p.is_symlink():
                return
            st = p.stat()
            if p.is_dir():
                desired_mode = st.st_mode | stat.S_IRWXU
                if widen_world_read:
                    desired_mode |= stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH
            else:
                desired_mode = st.st_mode | stat.S_IRUSR | stat.S_IWUSR
                if widen_world_read:
                    desired_mode |= stat.S_IRGRP | stat.S_IROTH
            if (st.st_mode & 0o777) != (desired_mode & 0o777):
                p.chmod(desired_mode & 0o777)
            if is_root_proc and (uid != 0 or gid != 0) and (st.st_uid == 0 or st.st_gid == 0):
                os.chown(p, uid, gid)
        except OSError:
            pass

    _fix_single(root)
    if root.is_dir():
        for dirpath, dirnames, filenames in os.walk(root):
            base = Path(dirpath)
            for dname in dirnames:
                _fix_single(base / dname)
            for fname in filenames:
                _fix_single(base / fname)


def format_docker_error(exc: Exception) -> str:
    """Turn low-level Docker socket or daemon exceptions into clear, actionable messages."""
    raw = str(exc).strip()
    lower = raw.lower()
    if isinstance(exc, PermissionError) or "permission denied" in lower or "operation not permitted" in lower:
        return (
            "Docker socket permission denied (/var/run/docker.sock). "
            "Ensure the Docker daemon is running and the container/user has read-write access to /var/run/docker.sock."
        )
    if (
        "cannot connect to the docker daemon" in lower
        or "connection refused" in lower
        or ("docker.sock" in lower and "no such file" in lower)
    ):
        return (
            "Cannot connect to the Docker daemon. "
            "Start Docker Desktop (or the docker service) and verify /var/run/docker.sock is accessible."
        )
    return raw


def check_docker_daemon(client_factory=docker.from_env) -> str | None:
    """Return None if the Docker daemon is reachable, else an actionable diagnostic message."""
    client = None
    try:
        client = client_factory()
        if hasattr(client, "ping"):
            client.ping()
        return None
    except Exception as exc:
        return format_docker_error(exc)
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


def is_docker_gpu_available(client=None) -> bool:
    """Return True if the local Docker daemon advertises an NVIDIA GPU runtime."""
    owns = False
    try:
        if client is None:
            client = docker.from_env()
            owns = True
        info = client.info()
        if not isinstance(info, dict):
            return False
        runtimes = info.get("Runtimes")
        if isinstance(runtimes, dict) and any("nvidia" in str(k).lower() for k in runtimes):
            return True
        return False
    except Exception:
        return False
    finally:
        if owns and client is not None:
            try:
                client.close()
            except Exception:
                pass


class DockerRunner:
    def __init__(self):
        try:
            self.client = docker.from_env()
        except Exception as exc:
            raise RuntimeError(format_docker_error(exc)) from exc

    def host_path(self, path: str) -> str:
        """Translate UI-container paths to paths understood by the host daemon (leaving named volumes as-is)."""
        raw = str(path)
        if "/" not in raw and "\\" not in raw and not raw.startswith(".") and not raw.startswith("~"):
            return raw
        if not Path('/.dockerenv').exists():
            return str(Path(path).resolve())
        mounts = self.client.containers.get(os.environ['HOSTNAME']).attrs['Mounts']
        for mount in sorted(mounts, key=lambda m: len(m['Destination']), reverse=True):
            try:
                suffix = Path(path).relative_to(mount['Destination'])
            except ValueError:
                continue
            if mount['Type'] == 'bind':
                return str(Path(mount['Source']) / suffix)
        raise ValueError(f'No host bind mount found for {path}')

    def run_container(self, image, command=None, volumes=None, environment=None,
                      working_dir=None, name=None, mem_limit=None, labels=None,
                      use_gpu: bool = False) -> str:
        # Require an explicitly installed image; never download during an export.
        try:
            self.client.images.get(image)
        except docker.errors.ImageNotFound as exc:
            raise RuntimeError(
                f"Vendor Docker image '{image}' is not installed. Build it on the Install SDKs (/install) page first."
            ) from exc
        except Exception as exc:
            raise RuntimeError(format_docker_error(exc)) from exc

        if name:
            try:
                existing = self.client.containers.get(name)
            except docker.errors.NotFound:
                existing = None
            if existing is not None:
                if existing.status == 'running':
                    raise RuntimeError(f"Export container '{name}' is already running.")
                existing.remove(force=True)

        ref_path = next((Path(p) for p in (volumes or {}).keys()), None)
        host_uid, host_gid = detect_host_uid_gid(ref_path)
        env = dict(environment or {})
        env.setdefault("HOST_UID", str(host_uid))
        env.setdefault("HOST_GID", str(host_gid))

        effective_mem_limit = mem_limit or (os.environ.get('WORKER_MEM_LIMIT') or '').strip() or None
        translated = {self.host_path(path): spec for path, spec in (volumes or {}).items()}
        run_kwargs = dict(
            volumes=translated,
            environment=env,
            working_dir=working_dir,
            name=name,
            detach=True,
            init=True,
            platform=os.environ.get('TARGET_PLATFORM') or 'linux/amd64',
        )
        if labels:
            run_kwargs['labels'] = dict(labels)
        if effective_mem_limit:
            run_kwargs['mem_limit'] = effective_mem_limit
        if use_gpu:
            run_kwargs['device_requests'] = [
                docker.types.DeviceRequest(count=-1, capabilities=[['gpu']])
            ]
            try:
                container = self.client.containers.run(image, command, **run_kwargs)
                return container.id
            except Exception as exc:
                print(
                    f"Warning: GPU passthrough unavailable ({exc}); falling back to CPU-only mode.",
                    flush=True,
                )
                run_kwargs.pop('device_requests', None)
        container = self.client.containers.run(image, command, **run_kwargs)
        return container.id

    def stream_logs(self, container_id):
        yield from self.client.containers.get(container_id).logs(stream=True, follow=True)

    def wait(self, container_id, timeout: float | None = None) -> int:
        container = self.client.containers.get(container_id)
        if timeout is not None:
            try:
                return container.wait(timeout=timeout)['StatusCode']
            except TypeError:
                return container.wait()['StatusCode']
        return container.wait()['StatusCode']

    def stop(self, container_id, timeout: int = 3):
        container = self.client.containers.get(container_id)
        if hasattr(container, "stop"):
            container.stop(timeout=timeout)

    def container_status(self, container_id) -> tuple[str | None, int | None]:
        """Return `(status, exit_code)` for `container_id`, or `('not_found', None)` if absent."""
        try:
            container = self.client.containers.get(container_id)
            if hasattr(container, "reload"):
                try:
                    container.reload()
                except Exception:
                    pass
            status = getattr(container, "status", None)
            attrs = getattr(container, "attrs", None) or {}
            state = attrs.get("State") if isinstance(attrs, dict) else None
            exit_code = state.get("ExitCode") if isinstance(state, dict) else None
            return status, exit_code
        except docker.errors.NotFound:
            return "not_found", None

    def remove(self, container_id):
        self.client.containers.get(container_id).remove()

    def close(self):
        self.client.close()


def parse_image_reference(image: str) -> dict[str, str | None]:
    """
    Parse a Docker image reference (`[host[:port]/]repo[:tag][@sha256:digest]`) into
    `{'repo': str, 'tag': str | None, 'digest': str | None, 'version': str}`.

    Correctly handles registry ports (`localhost:5000/qairt-local:2.45`) and digest
    references (`qairt-local@sha256:...` or `localhost:5000/qairt-local:2.45@sha256:...`).
    """
    raw = str(image or "").strip()
    if not raw:
        return {"repo": "", "tag": None, "digest": None, "version": "latest"}

    digest: str | None = None
    ref_part = raw
    if "@" in raw:
        ref_part, digest_part = raw.split("@", 1)
        digest = digest_part.strip() or None

    last_slash = ref_part.rfind("/")
    last_colon = ref_part.rfind(":")
    if last_colon > last_slash:
        repo = ref_part[:last_colon].strip()
        tag = ref_part[last_colon + 1 :].strip() or None
    else:
        repo = ref_part.strip()
        tag = None

    version = tag or (digest if digest else "latest")
    return {
        "repo": repo,
        "tag": tag,
        "digest": digest,
        "version": version,
    }


def parse_image_repo_and_version(image: str) -> tuple[str, str]:
    """Split a Docker image reference into `(repo, version)` handling registry ports and digests."""
    parsed = parse_image_reference(image)
    return str(parsed["repo"] or ""), str(parsed["version"] or "latest")


def format_image_reference(repo: str, version: str | None = None) -> str:
    """Format a Docker image reference from `repo` and `version` (tag, digest, or full reference)."""
    clean_repo = str(repo or "").strip()
    ver = str(version or "").strip()
    if not ver:
        return f"{clean_repo}:latest" if clean_repo else ""
    if ver.startswith("sha256:"):
        return f"{clean_repo}@{ver}"
    if "@" in ver:
        return ver if "/" in ver or ver.startswith(clean_repo) else f"{clean_repo}@{ver.split('@', 1)[1]}"
    parsed_ver = parse_image_reference(ver)
    if parsed_ver["tag"] is not None and parsed_ver["repo"]:
        return ver
    return f"{clean_repo}:{ver}"


def _version_sort_key(version: str) -> tuple:
    """Natural sort key for version strings (e.g. 'v2.52.0' > 'v2.45.0' > '2.43.0')."""
    cleaned = version.lstrip("vV")
    parts: list[tuple[int, int | str]] = []
    for token in re.split(r"[._-]", cleaned):
        if token.isdigit():
            parts.append((1, int(token)))
        else:
            parts.append((0, token))
    return (tuple(parts), version)


def list_installed_vendor_versions(
    image_or_repo: str,
    client_factory=docker.from_env,
) -> list[str]:
    """
    Return all locally installed version tags for a vendor's image repository,
    sorted newest-first (e.g. `['v2.52.0', '2.45']` for `'qairt-local'`).
    """
    repo, _ = parse_image_repo_and_version(image_or_repo)
    if not repo:
        return []
    prefix = f"{repo}:"
    client = None
    versions: set[str] = set()
    try:
        client = client_factory()
        for img in client.images.list():
            for tag in getattr(img, "tags", None) or []:
                if isinstance(tag, str) and tag.startswith(prefix):
                    ver = tag[len(prefix) :].strip()
                    if ver and ver != "<none>":
                        versions.add(ver)
    except Exception:
        return []
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
    return sorted(versions, key=_version_sort_key, reverse=True)


IMAGE_CHECK_TTL_S = 3.0
_IMAGE_CHECK_CACHE: dict[tuple[str, bool], tuple[float, str | None]] = {}
_IMAGE_CHECK_LOCK = threading.Lock()


def invalidate_image_check_cache() -> None:
    """Forget cached image-availability results (call after building or removing images)."""
    with _IMAGE_CHECK_LOCK:
        _IMAGE_CHECK_CACHE.clear()


def check_vendor_image(
    image: str,
    client_factory=None,
    *,
    allow_any_repo_tag: bool = False,
) -> str | None:
    """
    Return None if Docker is reachable and `image` exists locally, else a warning string.

    By default (`allow_any_repo_tag=False`), verifies the exact requested image tag or digest.
    When `allow_any_repo_tag=True` (e.g. landing page vendor readiness summary), accepts any
    installed version tag for the same repository.

    Without an explicit `client_factory`, results are cached for `IMAGE_CHECK_TTL_S` seconds because
    the UI re-checks on every config change; builds and removals invalidate the cache.
    """
    if client_factory is not None:
        return _check_vendor_image_uncached(image, client_factory, allow_any_repo_tag=allow_any_repo_tag)
    key = (str(image), bool(allow_any_repo_tag))
    now = time.monotonic()
    with _IMAGE_CHECK_LOCK:
        cached = _IMAGE_CHECK_CACHE.get(key)
        if cached is not None and now - cached[0] < IMAGE_CHECK_TTL_S:
            return cached[1]
    result = _check_vendor_image_uncached(image, docker.from_env, allow_any_repo_tag=allow_any_repo_tag)
    with _IMAGE_CHECK_LOCK:
        _IMAGE_CHECK_CACHE[key] = (time.monotonic(), result)
    return result


def _check_vendor_image_uncached(image: str, client_factory, *, allow_any_repo_tag: bool) -> str | None:
    client = None
    try:
        client = client_factory()
    except Exception as exc:
        return format_docker_error(exc)
    try:
        client.images.get(image)
        return None
    except docker.errors.ImageNotFound:
        if allow_any_repo_tag:
            repo, _ = parse_image_repo_and_version(image)
            prefix = f"{repo}:"
            try:
                for img in client.images.list():
                    for tag in getattr(img, "tags", None) or []:
                        if isinstance(tag, str) and tag.startswith(prefix):
                            return None
            except Exception:
                pass
        return f"Vendor Docker image '{image}' is not built yet. Build it before clicking Export."
    except Exception as exc:
        msg = format_docker_error(exc)
        if msg != str(exc).strip():
            return msg
        return f"Vendor Docker image '{image}' is not built yet. Build it before clicking Export."
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


def remove_vendor_images(
    image_or_repo: str,
    version: str | None = None,
    client_factory=docker.from_env,
    *,
    vendor_slug: str | None = None,
    force: bool = True,
) -> list[str]:
    """
    Remove locally installed Docker image(s) for a vendor repository.

    Coordinates with active export and build locks when `vendor_slug` is provided so
    in-flight conversions or SDK builds cannot be invalidated mid-run.
    If `version` is None or 'all', all `<repo>:<tag>` images for that vendor are removed.
    Otherwise only `<repo>:<version>` is removed. Returns the list of removed tags.
    """
    repo, default_ver = parse_image_repo_and_version(image_or_repo)
    if not repo:
        raise ValueError("Invalid vendor image repository.")

    export_lock = None
    build_lock = None
    if vendor_slug:
        from app.core.converter import get_export_lock
        from app.core.image_builder import get_build_lock

        export_lock = get_export_lock(vendor_slug)
        if not export_lock.acquire(blocking=False):
            raise RuntimeError(
                f"Cannot remove {vendor_slug} SDK image while an export job is running."
            )
        build_lock = get_build_lock(vendor_slug)
        if not build_lock.acquire(blocking=False):
            export_lock.release()
            raise RuntimeError(
                f"Cannot remove {vendor_slug} SDK image while an SDK build is running."
            )

    target_ver = str(version or "").strip()
    remove_all = not target_ver or target_ver.lower() == "all"

    client = None
    removed: list[str] = []
    try:
        client = client_factory()
        if not remove_all:
            tags_to_remove = [format_image_reference(repo, target_ver)]
        else:
            prefix = f"{repo}:"
            found: list[str] = []
            for img in client.images.list():
                for tag in getattr(img, "tags", None) or []:
                    if isinstance(tag, str) and tag.startswith(prefix) and not tag.endswith(":<none>"):
                        if tag not in found:
                            found.append(tag)
            tags_to_remove = found or [format_image_reference(repo, default_ver)]

        for tag in tags_to_remove:
            try:
                client.images.remove(image=tag, force=force)
                removed.append(tag)
            except docker.errors.ImageNotFound:
                continue
        return removed
    except Exception as exc:
        raise RuntimeError(format_docker_error(exc)) from exc
    finally:
        invalidate_image_check_cache()
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        if build_lock is not None:
            build_lock.release()
        if export_lock is not None:
            export_lock.release()


def inspect_image_provenance(
    image: str,
    client_factory=docker.from_env,
) -> dict:
    """
    Inspect a local Docker image's ID, RepoDigests, and SDK labels for run provenance tracking.
    Returns a metadata dict gracefully even if the image or daemon is unavailable.
    """
    info: dict = {
        "image": str(image or ""),
        "image_id": None,
        "repo_digests": [],
        "labels": {},
        "sdk_version": None,
    }
    client = None
    try:
        client = client_factory()
        img = client.images.get(image)
        raw_attrs = getattr(img, "attrs", None)
        attrs = raw_attrs if isinstance(raw_attrs, dict) else {}
        raw_id = getattr(img, "id", None)
        info["image_id"] = (
            raw_id if isinstance(raw_id, str)
            else attrs.get("Id") if isinstance(attrs.get("Id"), str)
            else None
        )
        raw_digests = attrs.get("RepoDigests")
        info["repo_digests"] = (
            [str(d) for d in raw_digests] if isinstance(raw_digests, (list, tuple)) else []
        )
        raw_cfg = attrs.get("Config")
        raw_labels = raw_cfg.get("Labels") if isinstance(raw_cfg, dict) else None
        labels = (
            {str(k): str(v) for k, v in raw_labels.items()}
            if isinstance(raw_labels, dict)
            else {}
        )
        info["labels"] = labels
        if labels.get("toedge.sdk_version"):
            info["sdk_version"] = str(labels["toedge.sdk_version"])
    except Exception:
        pass
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
    return info
