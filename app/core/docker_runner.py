"""Docker execution, host bind-mount translation, workspace ownership normalization, and daemon diagnostics."""
from pathlib import Path
import os
import re
import stat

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
) -> None:
    """
    Normalize permissions and UID/GID ownership under a bind-mounted directory.

    Ensures directories are 0755 and files are at least 0644, and chowns root-created
    artifacts back to the host user's UID/GID so host users never need `sudo`.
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
                desired_mode = st.st_mode | stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH
            else:
                desired_mode = st.st_mode | stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH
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
                      working_dir=None, name=None, mem_limit=None, labels=None) -> str:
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


def parse_image_repo_and_version(image: str) -> tuple[str, str]:
    """Split a Docker image reference `<repo>:<version>` into `(repo, version)`."""
    raw = str(image or "").strip()
    if ":" in raw:
        repo, ver = raw.split(":", 1)
        return repo.strip(), ver.strip() or "latest"
    return raw, "latest"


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


def check_vendor_image(image: str, client_factory=docker.from_env) -> str | None:
    """Return None if Docker is reachable and the image (or any version of its repo) exists locally, else a warning string."""
    client = None
    try:
        client = client_factory()
    except Exception as exc:
        return format_docker_error(exc)
    try:
        client.images.get(image)
        return None
    except docker.errors.ImageNotFound:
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
) -> list[str]:
    """
    Remove locally installed Docker image(s) for a vendor repository.

    If `version` is None or 'all', all `<repo>:<tag>` images for that vendor are removed.
    Otherwise only `<repo>:<version>` is removed. Returns the list of removed tags.
    """
    repo, default_ver = parse_image_repo_and_version(image_or_repo)
    if not repo:
        raise ValueError("Invalid vendor image repository.")

    target_ver = str(version or "").strip()
    remove_all = not target_ver or target_ver.lower() == "all"

    client = None
    removed: list[str] = []
    try:
        client = client_factory()
        if not remove_all:
            tags_to_remove = [f"{repo}:{target_ver}"]
        else:
            prefix = f"{repo}:"
            found: list[str] = []
            for img in client.images.list():
                for tag in getattr(img, "tags", None) or []:
                    if isinstance(tag, str) and tag.startswith(prefix) and not tag.endswith(":<none>"):
                        if tag not in found:
                            found.append(tag)
            tags_to_remove = found or [f"{repo}:{default_ver}"]

        for tag in tags_to_remove:
            try:
                client.images.remove(image=tag, force=True)
                removed.append(tag)
            except docker.errors.ImageNotFound:
                continue
        return removed
    except Exception as exc:
        raise RuntimeError(format_docker_error(exc)) from exc
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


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
        attrs = getattr(img, "attrs", None) or {}
        info["image_id"] = getattr(img, "id", None) or attrs.get("Id")
        info["repo_digests"] = list(attrs.get("RepoDigests") or [])
        labels = dict((attrs.get("Config") or {}).get("Labels") or {})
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
