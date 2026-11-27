"""Canonical path resolution and workspace containment enforcement between host cmon workspaces and container mounts."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONTAINER_CMON_PREFIXES = (
    Path("/workspace/cmon"),
    Path("/cmon"),
)


def validate_output_name(name: str | None, default: str = "model") -> str:
    """Validate that an output model base name is a single safe filename component without path traversal."""
    cleaned = str(name if name is not None else default).strip() or default
    if (
        "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or cleaned in (".", "..")
        or ".." in Path(cleaned).parts
    ):
        raise ValueError(
            f"Invalid output name {name!r}: must be a single filename without directory separators or '..'."
        )
    return cleaned


def resolve_cmon_path(
    cmon_root: Path,
    value: str | Path,
    *,
    enforce_containment: bool = True,
) -> Path:
    """
    Resolve a relative or container-mounted (`/workspace/cmon`, `/cmon`) path against `cmon_root`.

    When `enforce_containment=True` (default), rejects `'..'` traversal components, arbitrary
    outside absolute paths, and symlinks that resolve outside `cmon_root`.
    """
    raw_str = str(value or "").strip()
    if not raw_str:
        raise ValueError("Path value cannot be empty.")
    if "\x00" in raw_str:
        raise ValueError("Path contains invalid null byte.")

    normalized_str = raw_str.replace("\\", "/")
    raw_path = Path(normalized_str)
    if enforce_containment and ".." in raw_path.parts:
        raise ValueError(f"Path traversal ('..') is not allowed in workspace path: {value!r}")

    root_resolved = Path(cmon_root).resolve()
    candidate: Path | None = None

    if raw_path.is_absolute():
        for prefix in CONTAINER_CMON_PREFIXES:
            try:
                rel = raw_path.relative_to(prefix)
                candidate = Path(cmon_root) / rel
                break
            except ValueError:
                continue
        if candidate is None:
            candidate = raw_path
    else:
        candidate = Path(cmon_root) / raw_path

    if enforce_containment:
        resolved_candidate = candidate.resolve()
        try:
            resolved_candidate.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(
                f"Path {value!r} resolves outside workspace directory {root_resolved}."
            ) from exc

    return candidate


def is_approved_artifact_path(
    target_path: str | Path,
    *,
    extra_roots: tuple[Path, ...] = (),
) -> bool:
    """
    Return True if `target_path` is strictly contained within an approved vendor workspace
    (or an explicit `extra_roots` directory for isolated test databases) and does not escape via symlinks.
    """
    raw_str = str(target_path or "").strip()
    if not raw_str or "\x00" in raw_str:
        return False
    norm = Path(raw_str.replace("\\", "/"))
    if ".." in norm.parts:
        return False
    try:
        resolved = norm.resolve()
    except OSError:
        return False

    approved_roots: list[Path] = []
    vc_dir = PROJECT_ROOT / "vendor_containers"
    if vc_dir.is_dir():
        for cmon_out in vc_dir.glob("*/cmon/output"):
            try:
                approved_roots.append(cmon_out.resolve())
            except OSError:
                pass
        for cmon_root in vc_dir.glob("*/cmon"):
            try:
                approved_roots.append(cmon_root.resolve())
            except OSError:
                pass

    for extra in extra_roots:
        try:
            r = Path(extra).resolve()
            if r != Path("/"):
                approved_roots.append(r)
        except OSError:
            pass

    for root in approved_roots:
        try:
            rel = resolved.relative_to(root)
            if rel.parts:
                return True
        except ValueError:
            continue
    return False
