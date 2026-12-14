"""Start, observe and cancel vendor exports independently of any UI."""
from __future__ import annotations

from threading import Lock, Thread

from app.core.analytics import is_vendor_analytics_running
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
    Thread(target=_run_job, args=(job, adapter), name=f"export-{adapter.slug}", daemon=True).start()
    return job


def _run_job(job: ConversionJob, adapter: VendorAdapter) -> None:
    try:
        job.start(adapter)
    except Exception as exc:  # start() records its own failures; this guards unexpected crashes
        job.status = "failed"
        job.error = job.error or f"Export failed: {exc}"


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


def export_snapshot(adapter: VendorAdapter) -> dict:
    """Current or most recent export of this vendor, shaped for the API."""
    with _GUARD:
        job = _LATEST_JOBS.get(adapter.slug)
    orphaned = job is None and read_active_run_state(adapter.cmon_dir) is not None
    if job is None:
        return {
            "status": "running" if orphaned else "idle",
            "run_id": None,
            "logs": "",
            "error": None,
            "orphaned": orphaned,
            "metrics": None,
        }
    provenance = format_metric_provenance_details(job.metric_source, job.metric_meta)
    has_metrics = job.fps is not None or job.latency_ms is not None or job.metric_source == "unavailable"
    return {
        "status": "running" if job.status == "pending" else job.status,
        "run_id": job.run_id,
        "logs": "".join(list(job.logs)),
        "error": job.error,
        "orphaned": False,
        "calibration_source": getattr(job, "calibration_source", None),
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
