"""Configurable upload size/count limits, disk-space checks, and archive integrity validation."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import zipfile

DEFAULT_MAX_ONNX_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
DEFAULT_MAX_SDK_ARCHIVE_BYTES = 16 * 1024 * 1024 * 1024  # 16 GiB
DEFAULT_MAX_CALIBRATION_IMAGE_BYTES = 32 * 1024 * 1024  # 32 MiB per image
DEFAULT_MAX_CALIBRATION_TOTAL_BYTES = 1024 * 1024 * 1024  # 1 GiB aggregate
DEFAULT_MAX_CALIBRATION_FILE_COUNT = 2048
DEFAULT_MAX_SCRIPT_BYTES = 2 * 1024 * 1024  # 2 MiB
DEFAULT_MIN_FREE_DISK_BYTES = 256 * 1024 * 1024  # 256 MiB headroom


def _env_int(name: str, default: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    if raw.isdigit():
        val = int(raw)
        if val > 0:
            return val
    return default


def max_onnx_upload_bytes() -> int:
    return _env_int("TOEDGE_MAX_ONNX_BYTES", DEFAULT_MAX_ONNX_BYTES)


def max_sdk_archive_bytes() -> int:
    return _env_int("TOEDGE_MAX_SDK_ARCHIVE_BYTES", DEFAULT_MAX_SDK_ARCHIVE_BYTES)


def max_calibration_image_bytes() -> int:
    return _env_int("TOEDGE_MAX_CALIBRATION_IMAGE_BYTES", DEFAULT_MAX_CALIBRATION_IMAGE_BYTES)


def max_calibration_total_bytes() -> int:
    return _env_int("TOEDGE_MAX_CALIBRATION_TOTAL_BYTES", DEFAULT_MAX_CALIBRATION_TOTAL_BYTES)


def max_calibration_file_count() -> int:
    return _env_int("TOEDGE_MAX_CALIBRATION_FILE_COUNT", DEFAULT_MAX_CALIBRATION_FILE_COUNT)


def max_script_upload_bytes() -> int:
    return _env_int("TOEDGE_MAX_SCRIPT_BYTES", DEFAULT_MAX_SCRIPT_BYTES)


def min_free_disk_bytes() -> int:
    return _env_int("TOEDGE_MIN_FREE_DISK_BYTES", DEFAULT_MIN_FREE_DISK_BYTES)


def get_upload_item_size(item: object) -> int | None:
    """Return the byte size of a NiceGUI upload file item if available without reading the full stream."""
    if hasattr(item, "size"):
        try:
            sz = item.size() if callable(item.size) else item.size
            if isinstance(sz, int) and sz >= 0:
                return sz
        except Exception:
            pass
    inner = getattr(item, "_data", None)
    if isinstance(inner, (bytes, bytearray)):
        return len(inner)
    return None


def ensure_free_disk_space(target_dir: Path, required_bytes: int = 0) -> None:
    """Verify `target_dir` (or its closest existing ancestor) has `required_bytes + min_free_disk_bytes()` free."""
    probe = Path(target_dir)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    needed = max(0, int(required_bytes)) + min_free_disk_bytes()
    if usage.free < needed:
        free_mb = usage.free / (1024 * 1024)
        needed_mb = needed / (1024 * 1024)
        raise ValueError(
            f"Insufficient free disk space ({free_mb:.1f} MiB available, at least {needed_mb:.1f} MiB required)."
        )


def validate_saved_file_size(path: Path, *, max_bytes: int, label: str = "Uploaded file") -> int:
    """Verify a staged file on disk exists, is non-empty, and does not exceed `max_bytes`."""
    if not path.is_file():
        raise ValueError(f"{label} was not saved properly.")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError(f"{label} is empty.")
    if size > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        size_mb = size / (1024 * 1024)
        raise ValueError(
            f"{label} ({size_mb:.1f} MiB) exceeds the maximum allowed size ({max_mb:.1f} MiB)."
        )
    return size


def validate_zip_or_wheel_archive(
    archive_path: Path,
    *,
    kind: str = "zip",
    max_bytes: int | None = None,
    max_entries: int = 200_000,
    max_uncompressed_bytes: int = 40 * 1024 * 1024 * 1024,
) -> None:
    """
    Validate a staged `.zip` or `.whl` SDK archive for size bounds, path traversal safety,
    uncompressed zip-bomb limits, and required wheel metadata (`WHEEL` / `METADATA`).
    """
    eff_max = max_bytes if max_bytes is not None else max_sdk_archive_bytes()
    validate_saved_file_size(archive_path, max_bytes=eff_max, label=f"Uploaded .{kind} archive")

    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            infos = zf.infolist()
            if not infos:
                raise ValueError(f"Uploaded .{kind} archive is empty.")
            if len(infos) > max_entries:
                raise ValueError(
                    f"Uploaded .{kind} archive contains too many entries ({len(infos)} > {max_entries})."
                )
            total_uncompressed = 0
            names: list[str] = []
            for info in infos:
                name = info.filename.replace("\\", "/")
                names.append(name)
                parts = [p for p in Path(name).parts if p not in ("", ".")]
                if name.startswith("/") or ".." in parts:
                    raise ValueError(
                        f"Uploaded .{kind} archive contains unsafe path entry: {info.filename!r}"
                    )
                total_uncompressed += max(0, int(info.file_size))
                if total_uncompressed > max_uncompressed_bytes:
                    raise ValueError(
                        f"Uploaded .{kind} archive uncompressed size exceeds safety limit."
                    )
            if kind.lower() in ("whl", "wheel"):
                has_wheel_meta = any(
                    n.endswith(".dist-info/WHEEL") or n.endswith(".dist-info/METADATA")
                    for n in names
                )
                if not has_wheel_meta:
                    raise ValueError(
                        "Uploaded .whl file is missing required Python wheel metadata (*.dist-info/WHEEL)."
                    )
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Uploaded .{kind} archive is corrupt or not a valid ZIP file.") from exc
