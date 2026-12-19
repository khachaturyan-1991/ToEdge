"""Start, observe and cancel vendor exports independently of any UI."""
from __future__ import annotations

from pathlib import PurePosixPath
from threading import Lock, Thread
import time

from app.core.analytics import is_vendor_analytics_running
from app.core.calibration_pipeline import SYNTHETIC_CALIBRATION_BADGE
from app.core.converter import (
    ConversionJob,
    cancel_active_workspace_run,
    is_vendor_export_running,
    read_active_run_state,
)
from app.core.history_db import format_metric_provenance_details
from app.services.workspace import Workspace, export_block_reason, model_error
from app.vendors.base import VendorAdapter

_GUARD = Lock()
_LATEST_JOBS: dict[str, ConversionJob] = {}
# Wall-clock start/finish (unix seconds) of the jobs in `_LATEST_JOBS`, for elapsed/duration display.
_JOB_TIMES: dict[str, tuple[float, float | None]] = {}


class ExportBusyError(RuntimeError):
    """Another export or analysis already uses this vendor workspace."""


class ExportNotReadyError(RuntimeError):
    """The workspace is missing something an export needs."""


def _job_is_live(job: ConversionJob | None) -> bool:
    return job is not None and job.status in ("pending", "running")


def is_workspace_busy(adapter: VendorAdapter) -> bool:
    """True while an export (from either UI, or orphaned by a restart) or an analysis runs."""
    slug = adapter.slug
    with _GUARD:
        live = _job_is_live(_LATEST_JOBS.get(slug))
    return (
        live
        or is_vendor_export_running(slug)
        or is_vendor_analytics_running(slug)
        or read_active_run_state(adapter.cmon_dir) is not None
    )


def start_export(ws: Workspace) -> ConversionJob:
    """Validate readiness and start a `ConversionJob` on a background thread."""
    adapter = ws.adapter
    with _GUARD:
        if _job_is_live(_LATEST_JOBS.get(adapter.slug)):
            raise ExportBusyError(f"Another {adapter.name} job is already running.")
        if (
            is_vendor_export_running(adapter.slug)
            or is_vendor_analytics_running(adapter.slug)
            or read_active_run_state(adapter.cmon_dir) is not None
        ):
            raise ExportBusyError(f"Another {adapter.name} job is already running.")
        reason = export_block_reason(adapter, ws.config, ws.docker_version, model_error(adapter, ws.config))
        if reason:
            raise ExportNotReadyError(reason)
        job = ConversionJob(adapter.slug, ws.config)
        _LATEST_JOBS[adapter.slug] = job
        _JOB_TIMES[adapter.slug] = (time.time(), None)
    Thread(target=_run_job, args=(job, adapter), name=f"export-{adapter.slug}", daemon=True).start()
    return job


def _run_job(job: ConversionJob, adapter: VendorAdapter) -> None:
    try:
        job.start(adapter)
    except Exception as exc:  # start() records its own failures; this guards unexpected crashes
        job.status = "failed"
        job.error = job.error or f"Export failed: {exc}"
    finally:
        with _GUARD:
            started, _ = _JOB_TIMES.get(adapter.slug, (time.time(), None))
            if _LATEST_JOBS.get(adapter.slug) is job:
                _JOB_TIMES[adapter.slug] = (started, time.time())


def cancel_export(adapter: VendorAdapter) -> str:
    """Cancel this vendor's export (in-process or orphaned). Returns a user-facing message."""
    with _GUARD:
        job = _LATEST_JOBS.get(adapter.slug)
    if job is not None and job.status in ("pending", "running", "unknown"):
        if job.cancel():
            return "Export cancelled."
        return job.error or "Cancellation failed; worker status is unknown."
    result = cancel_active_workspace_run(adapter.cmon_dir, vendor_slug=adapter.slug)
    if isinstance(result, dict) and result.get("status") not in (None, "cancelled"):
        return "The worker had already finished; its result was recorded in History."
    return "Export cancelled."


def _model_name(config: object) -> str | None:
    """File name of the configured model, for display ("yolov8n.onnx")."""
    model = config.get("model") if isinstance(config, dict) else None
    path = str((model or {}).get("path") or "").strip() if isinstance(model, dict) else ""
    return PurePosixPath(path).name or None


def export_snapshot(adapter: VendorAdapter) -> dict:
    """Current or most recent export of this vendor, shaped for the API."""
    with _GUARD:
        job = _LATEST_JOBS.get(adapter.slug)
        started_at, finished_at = _JOB_TIMES.get(adapter.slug, (None, None))
    if job is None:
        state = read_active_run_state(adapter.cmon_dir)
        orphaned = state is not None
        orphan_started = state.get("started_at") if orphaned else None
        orphan_cal = state.get("calibration_source") if isinstance(state, dict) else None
        return {
            "status": "running" if orphaned else "idle",
            "run_id": state.get("run_id") if orphaned else None,
            "logs": "",
            "error": None,
            "orphaned": orphaned,
            "calibration_source": orphan_cal,
            "is_synthetic": orphan_cal == "synthetic",
            "calibration_warning": SYNTHETIC_CALIBRATION_BADGE if orphan_cal == "synthetic" else None,
            "metrics": None,
            "started_at": orphan_started if isinstance(orphan_started, (int, float)) else None,
            "finished_at": None,
            "model_name": None,
        }
    provenance = format_metric_provenance_details(job.metric_source, job.metric_meta)
    has_metrics = job.fps is not None or job.latency_ms is not None or job.metric_source == "unavailable"
    cal_source = getattr(job, "calibration_source", None)
    return {
        "status": "running" if job.status == "pending" else job.status,
        "run_id": job.run_id,
        "logs": "".join(list(job.logs)),
        "error": job.error,
        "orphaned": False,
        "started_at": started_at,
        "finished_at": finished_at,
        "model_name": _model_name(getattr(job, "config", None)),
        "calibration_source": cal_source,
        "is_synthetic": cal_source == "synthetic",
        "calibration_warning": SYNTHETIC_CALIBRATION_BADGE if cal_source == "synthetic" else None,
        "metrics": (
            {
                "fps": job.fps,
                "latency_ms": job.latency_ms,
                "source": job.metric_source,
                "label": provenance["label"],
                "fallback_warning": provenance["fallback_warning"],
                "scope_note": provenance["scope_note"],
            }
            if has_metrics
            else None
        ),
    }
