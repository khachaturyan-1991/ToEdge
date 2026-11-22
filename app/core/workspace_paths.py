"""Canonical path resolution between host cmon workspaces and container mounts."""

from pathlib import Path

CONTAINER_CMON_PREFIXES = (
    Path("/workspace/cmon"),
    Path("/cmon"),
)


def resolve_cmon_path(cmon_root: Path, value: str | Path) -> Path:
    """Resolve a relative or container-mounted (/workspace/cmon, /cmon) path to host cmon_root."""
    path = Path(value).expanduser()
    if path.is_absolute():
        for prefix in CONTAINER_CMON_PREFIXES:
            try:
                return cmon_root / path.relative_to(prefix)
            except ValueError:
                continue
        return path
    return cmon_root / path
