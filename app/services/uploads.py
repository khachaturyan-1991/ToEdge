"""
Validated uploads into a vendor workspace: ONNX models and calibration image folders.

Uploads are written to a staging location with size limits enforced *while streaming*, then
validated and published with a rename, so a failed upload never leaves a half-written model or
calibration set behind.
"""
from __future__ import annotations

from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from pathlib import Path
import shutil
from uuid import uuid4

from app.core.calibration_pipeline import ALLOWED_IMAGE_EXTS, deduplicate_image_filename
from app.core.config import get_nested, save_config, set_nested
from app.core.converter import get_export_lock
from app.core.model_inputs import inspect_inputs, local_model_path
from app.core.onnx_profiler import run_onnx_profiler
from app.core.upload_limits import (
    ensure_free_disk_space,
    max_calibration_file_count,
    max_calibration_image_bytes,
    max_calibration_total_bytes,
    max_onnx_upload_bytes,
)
from app.services.workspace import Workspace

CHUNK_BYTES = 1024 * 1024


class UploadTooLargeError(ValueError):
    """The upload exceeded its byte limit while streaming."""


def safe_filename(raw: str | None) -> str:
    """Strip any client-supplied directory parts from an uploaded filename."""
    name = Path(str(raw or "").replace("\\", "/")).name.strip()
    if not name or name in (".", ".."):
        raise ValueError("Uploaded file has no usable name.")
    return name


async def stream_to_file(chunks: AsyncIterator[bytes], dest: Path, *, max_bytes: int, label: str) -> int:
    """Write `chunks` to `dest`, aborting as soon as more than `max_bytes` arrive."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with dest.open("wb") as fh:
        async for chunk in chunks:
            total += len(chunk)
            if total > max_bytes:
                raise UploadTooLargeError(f"{label} exceeds the maximum allowed size ({max_bytes // (1024 * 1024)} MiB).")
            fh.write(chunk)
    if total == 0:
        raise ValueError(f"{label} is empty.")
    return total


@dataclass
class StagedModel:
    staging_dir: Path
    path: Path
    filename: str


def new_model_staging(ws: Workspace, filename: str) -> StagedModel:
    clean = safe_filename(filename)
    if Path(clean).suffix.lower() != ".onnx":
        raise ValueError("Please upload an .onnx model.")
    ensure_free_disk_space(ws.adapter.cmon_dir)
    staging_dir = ws.adapter.cmon_dir / "models" / f".staging_{uuid4().hex}"
    return StagedModel(staging_dir=staging_dir, path=staging_dir / clean, filename=clean)


def model_upload_limit() -> int:
    return max_onnx_upload_bytes()


def publish_model(ws: Workspace, staged: StagedModel, *, simplify: bool = False) -> dict:
    """
    Inspect a staged ONNX model, move it into `models/<uuid>/`, profile it and select it.

    Returns `{"model_path", "inputs", "model_error", "profile", "applied_defaults"}`.
    Runs blocking work (ONNX load, profiler container); call it from a worker thread.
    """
    adapter = ws.adapter
    destination: Path | None = None
    try:
        inputs = inspect_inputs(staged.path)
        model_uuid = staged.staging_dir.name.removeprefix(".staging_")
        relative = Path("models") / model_uuid / staged.filename
        destination = adapter.cmon_dir / relative
        staged.staging_dir.rename(destination.parent)
    except Exception:
        shutil.rmtree(staged.staging_dir, ignore_errors=True)
        raise

    try:
        profile = run_onnx_profiler(adapter.cmon_dir, relative.as_posix(), simplify)
    except Exception as exc:  # profiling is informative only
        profile = {"ok": False, "warning": f"Model profiling failed: {exc}"}
    model_profile = profile if isinstance(profile, dict) and profile.get("ok") else None

    active_path = relative.as_posix()
    simplify_warning: str | None = None
    if simplify:
        simplified_rel = str(profile.get("simplified_rel_path") or "").strip() if isinstance(profile, dict) else ""
        simplified_file = (adapter.cmon_dir / simplified_rel) if simplified_rel else None
        if simplified_file is not None and simplified_file.is_file() and simplified_file.stat().st_size > 0:
            active_path = simplified_rel
            inputs = inspect_inputs(simplified_file)
        else:
            simplify_warning = (
                str(profile.get("warning") or "").strip() if isinstance(profile, dict) else ""
            ) or "ONNX simplification was skipped."

    model_error = select_model(ws, active_path, inputs)
    applied: dict[str, object] = {}
    updates = adapter.on_model_uploaded(ws.config, model_profile) or {}
    if isinstance(updates, dict) and updates:
        for key, value in updates.items():
            set_nested(ws.config, key, value)
            applied[key] = value
        ws.config_mtime_ns = save_config(ws.config, ws.config_path)
    return {
        "model_path": active_path,
        "inputs": inputs,
        "model_error": model_error,
        "profile": profile if isinstance(profile, dict) else None,
        "applied_defaults": applied,
        "simplify_warning": simplify_warning,
    }


def select_model(ws: Workspace, model_path: str, inputs: list[dict]) -> str | None:
    """Point the workspace at `model_path` with its inspected `inputs`; prepare calibration if images exist."""
    adapter = ws.adapter
    updated = adapter.sync_config_with_inputs(ws.config, model_path, inputs)
    ws.config.clear()
    ws.config.update(updated)
    ws.config_mtime_ns = save_config(ws.config, ws.config_path)
    error = adapter.input_error(inputs)
    if error is None:
        _prepare_calibration_if_images(ws)
    return error


def clear_model(ws: Workspace) -> None:
    """Remove the selected ONNX model and reset model metadata while keeping calibration data intact."""
    adapter = ws.adapter
    lock = get_export_lock(adapter.slug)
    if not lock.acquire(blocking=False):
        raise RuntimeError(f"Cannot clear model while a {adapter.name} job is running.")
    try:
        raw_path = str(get_nested(ws.config, "model.path") or "").strip()
        if raw_path:
            try:
                model_file = local_model_path(adapter.cmon_dir, raw_path)
            except ValueError:
                model_file = None
            if model_file is not None and model_file.is_file():
                model_file.unlink(missing_ok=True)
        set_nested(ws.config, "model.path", "")
        set_nested(ws.config, "model.inputs", [])
        cal_cfg = ws.config.get("calibration")
        if isinstance(cal_cfg, dict):
            cal_cfg.pop("input_shape", None)
            cal_cfg.pop("dtype", None)
        ws.config_mtime_ns = save_config(ws.config, ws.config_path)
    finally:
        lock.release()


def _prepare_calibration_if_images(ws: Workspace) -> None:
    adapter = ws.adapter
    lock = get_export_lock(adapter.slug)
    if not lock.acquire(blocking=False):
        return
    try:
        cal_dir = adapter.cmon_dir / "calibration"
        images_dir = cal_dir / "images"
        if images_dir.is_dir() and any(
            p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS for p in images_dir.iterdir()
        ):
            try:
                adapter.prepare_calibration(ws.config, dest_dir=cal_dir)
            except Exception:
                pass  # calibration is regenerated at export time; a preview failure is not fatal here
    finally:
        lock.release()


@dataclass
class CalibrationLimits:
    max_files: int
    max_image_bytes: int
    max_total_bytes: int


def calibration_limits() -> CalibrationLimits:
    return CalibrationLimits(
        max_files=max_calibration_file_count(),
        max_image_bytes=max_calibration_image_bytes(),
        max_total_bytes=max_calibration_total_bytes(),
    )


def is_calibration_image(filename: str | None) -> bool:
    return Path(str(filename or "").replace("\\", "/")).suffix.lower() in ALLOWED_IMAGE_EXTS


def new_calibration_staging(ws: Workspace) -> Path:
    ensure_free_disk_space(ws.adapter.cmon_dir)
    staging = ws.adapter.cmon_dir / f".calibration_staging_{uuid4().hex}"
    (staging / "images").mkdir(parents=True, exist_ok=True)
    return staging


def unique_image_names(names: Iterable[str]) -> list[tuple[str, bool]]:
    seen: set[str] = set()
    return [deduplicate_image_filename(n, seen) for n in names]


def publish_calibration(ws: Workspace, staging_dir: Path) -> int:
    """
    Convert staged images to `.npy` and atomically replace `calibration/`.

    Holds the vendor export lock so an export never reads a half-replaced calibration set.
    Returns the number of processed images. Blocking; call from a worker thread.
    """
    adapter = ws.adapter
    dest_dir = adapter.cmon_dir / "calibration"
    lock = get_export_lock(adapter.slug)
    if not lock.acquire(blocking=False):
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise RuntimeError(f"Cannot modify calibration while a {adapter.name} job is running.")
    backup_dir = dest_dir.parent / f".calibration_backup_{uuid4().hex}"
    try:
        processed = adapter.prepare_calibration(ws.config, staging_dir)
        from app.core.calibration_pipeline import compute_and_save_calibration_stats

        compute_and_save_calibration_stats(staging_dir)
        if dest_dir.exists():
            dest_dir.rename(backup_dir)
        try:
            staging_dir.rename(dest_dir)
        except Exception:
            if backup_dir.exists() and not dest_dir.exists():
                backup_dir.rename(dest_dir)
            raise
    finally:
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        lock.release()
    set_nested(ws.config, "calibration.directory", "calibration/")
    ws.config_mtime_ns = save_config(ws.config, ws.config_path)
    return int(processed or 0)


def clear_calibration(ws: Workspace) -> None:
    """Remove uploaded calibration data so the workspace falls back to synthetic calibration."""
    adapter = ws.adapter
    lock = get_export_lock(adapter.slug)
    if not lock.acquire(blocking=False):
        raise RuntimeError(f"Cannot clear calibration while a {adapter.name} job is running.")
    try:
        cal_dir = adapter.cmon_dir / "calibration"
        if cal_dir.exists():
            shutil.rmtree(cal_dir)
        set_nested(ws.config, "calibration.directory", "")
        ws.config_mtime_ns = save_config(ws.config, ws.config_path)
    finally:
        lock.release()


def calibration_status(ws: Workspace) -> dict:
    """Describe the uploaded calibration set (or that synthetic data will be generated)."""
    from app.core.calibration_pipeline import detect_calibration_source, load_calibration_stats

    adapter = ws.adapter
    if not adapter.uses_local_calibration:
        return {
            "source": "not_required",
            "summary": "This vendor does not use local calibration data.",
            "image_count": 0,
            "stats": None,
        }
    cal_dir = adapter.cmon_dir / "calibration"
    source = detect_calibration_source(cal_dir)
    images = [p for p in (cal_dir / "images").glob("*") if p.suffix.lower() in ALLOWED_IMAGE_EXTS] if (cal_dir / "images").is_dir() else []
    if source == "uploaded":
        if (cal_dir / "data.npy").is_file():
            summary = "Calibration dataset ready (calibration/data.npy)."
        elif images:
            summary = f"{len(images)} calibration image(s) ready."
        else:
            summary = f"{len(list(cal_dir.glob('*.npy')))} .npy file(s) in calibration/."
    else:
        summary = "No calibration images uploaded. Synthetic calibration data will be generated, which is fine for smoke tests only."
    stats = load_calibration_stats(cal_dir) if source == "uploaded" and images else None
    return {"source": source or "none", "summary": summary, "image_count": len(images), "stats": stats}
