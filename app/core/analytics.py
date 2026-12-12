"""Vendor-agnostic pre-compile layer noise & sensitivity analytics job runner."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import tempfile
from threading import Lock, Timer
import time
from typing import Callable
from uuid import uuid4

from app.core.calibration_pipeline import ALLOWED_IMAGE_EXTS, detect_calibration_source
from app.core.config import save_config
from app.core.converter import (
    DEFAULT_JOB_TIMEOUT_SECONDS,
    MAX_RETAINED_JOBS,
    _prune_old_subdirs,
    _terminate_worker_container,
    collect_protected_workspace_subdirs,
    get_export_lock,
    reconcile_workspace_active_run,
    snapshot_job_inputs,
)
from app.core.docker_runner import (
    DockerRunner,
    check_vendor_image,
    format_docker_error,
    normalize_workspace_ownership,
)
from app.core.model_inputs import config_with_inputs, inspect_inputs, local_model_path
from app.core.workspace_paths import is_approved_artifact_path, resolve_cmon_path
from app.vendors.base import VendorAdapter

_ANALYTICS_GUARD = Lock()
_ACTIVE_ANALYTICS_JOBS: dict[str, "AnalyticsJob"] = {}
_DEFAULT_CHECK_VENDOR_IMAGE = check_vendor_image


def is_vendor_analytics_running(vendor_slug: str) -> bool:
    """Return True if an active AnalyticsJob is currently running for `vendor_slug`."""
    with _ANALYTICS_GUARD:
        job = _ACTIVE_ANALYTICS_JOBS.get(vendor_slug)
        return job is not None and job.status == "running"


def get_active_analytics_job(vendor_slug: str) -> "AnalyticsJob | None":
    """Return the currently registered AnalyticsJob for `vendor_slug`, or None."""
    with _ANALYTICS_GUARD:
        return _ACTIVE_ANALYTICS_JOBS.get(vendor_slug)


def list_active_analytics_jobs() -> list["AnalyticsJob"]:
    """Return a snapshot list of all currently registered AnalyticsJob instances."""
    with _ANALYTICS_GUARD:
        return list(_ACTIVE_ANALYTICS_JOBS.values())


def cancel_active_analytics(vendor_slug: str, runner_factory=DockerRunner) -> bool:
    """Cancel any active AnalyticsJob for `vendor_slug`."""
    job = get_active_analytics_job(vendor_slug)
    if job is None:
        return False
    return job.cancel(runner_factory=runner_factory)


def load_analytics_summary(adapter, config: dict | None = None) -> dict | None:
    """
    Safely read `<output_dir>/analytics_summary.json` for `adapter` and `config`.
    Returns None if analytics is unsupported, the file is missing/outside workspace, or JSON is corrupt.
    """
    if adapter is None or not getattr(adapter, "supports_analytics", False):
        return None
    summary_fn = getattr(adapter, "analytics_summary_path", None)
    if not callable(summary_fn):
        return None
    try:
        summary_path = summary_fn(config or {})
    except Exception:
        return None
    if summary_path is None or not isinstance(summary_path, Path):
        return None
    cmon_dir = getattr(adapter, "cmon_dir", None)
    if not isinstance(cmon_dir, Path):
        active_cfg = getattr(adapter, "active_config_path", None)
        cmon_dir = active_cfg.parent if isinstance(active_cfg, Path) else None
    extra_roots = (cmon_dir,) if isinstance(cmon_dir, Path) else ()
    if not is_approved_artifact_path(summary_path, extra_roots=extra_roots):
        return None
    if not summary_path.is_file() or summary_path.is_symlink():
        return None
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _has_local_calibration_data(root: Path, config: dict) -> bool:
    """Return True if local calibration tensors/images (or random mode) exist for `config` under `root`."""
    inputs_cfg = config.get("inputs")
    if isinstance(inputs_cfg, dict) and isinstance(inputs_cfg.get("calibration"), dict):
        mode = str(inputs_cfg["calibration"].get("mode") or "").strip().lower()
        if mode == "random":
            return True
        raw_cal_path = str(inputs_cfg["calibration"].get("path") or "").strip()
        if raw_cal_path:
            try:
                cal_file = resolve_cmon_path(root, raw_cal_path)
                if cal_file.is_file() and cal_file.stat().st_size > 0:
                    return True
            except Exception:
                pass

    raw_cal_dir = (
        str((config.get("calibration") or {}).get("directory") or "calibration/").strip()
        or "calibration/"
    )
    try:
        cal_dir = resolve_cmon_path(root, raw_cal_dir)
    except Exception:
        return False

    if not cal_dir.is_dir():
        return False
    if any(p.is_file() and p.stat().st_size > 0 for p in cal_dir.glob("*.npy")):
        return True
    images_dir = cal_dir / "images"
    if images_dir.is_dir() and any(
        p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS and p.stat().st_size > 0
        for p in images_dir.iterdir()
    ):
        return True
    return False


def _atomic_copy_file(src: Path, dst: Path) -> None:
    """Atomically copy `src` to `dst` inside `dst.parent`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dst.parent),
        prefix=f".{dst.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class AnalyticsJob:
    """
    Execute a vendor's `--analyze-only` worker container on an isolated config snapshot.

    Shares `get_export_lock(slug)` with `ConversionJob` to prevent concurrent workspace access
    and intentionally never writes rows to `jobs/history.db`.
    """

    def __init__(
        self,
        vendor_slug: str,
        config: dict,
        *,
        on_log: Callable[[str], None] | None = None,
        timeout_seconds: float | None = None,
    ):
        self.vendor_slug = vendor_slug
        self.config = deepcopy(config)
        self._original_config = deepcopy(config)
        self.status = "pending"
        self.logs: deque[str] = deque(maxlen=1000)
        self.error: str | None = None
        self.container_id: str | None = None
        self.run_id: str | None = None
        self.report_path: Path | None = None
        self.summary_path: Path | None = None
        self.summary: dict | None = None
        self.calibration_source: str | None = None
        self.cancel_requested: bool = False
        self._on_log = on_log
        self._timed_out: bool = False
        self._active_runner = None
        self._workspace_root: Path | None = None
        self._job_dir: Path | None = None

        if timeout_seconds is not None:
            self.timeout_seconds = float(timeout_seconds)
        elif self.config.get("timeout_seconds") is not None:
            self.timeout_seconds = float(self.config["timeout_seconds"])
        elif (os.environ.get("TOEDGE_JOB_TIMEOUT_SECONDS") or "").strip():
            self.timeout_seconds = float(os.environ["TOEDGE_JOB_TIMEOUT_SECONDS"])
        else:
            self.timeout_seconds = DEFAULT_JOB_TIMEOUT_SECONDS

    def _append_log(self, text: str) -> None:
        self.logs.append(text)
        if callable(self._on_log):
            try:
                self._on_log(text)
            except Exception:
                pass

    def cancel(self, runner_factory=DockerRunner) -> bool:
        """Request cancellation of this analytics job and stop/remove its worker container if running."""
        self.cancel_requested = True
        cid = self.container_id
        runner = self._active_runner
        owns_runner = False
        terminated = True
        try:
            if cid:
                if runner is None:
                    try:
                        runner = runner_factory()
                        owns_runner = True
                    except Exception:
                        runner = None
                terminated = _terminate_worker_container(runner, cid)
            if not terminated:
                self.status = "unknown"
                self.error = f"Cancellation requested, but could not confirm worker '{cid}' stopped."
                return False
            if self.status in ("pending", "running", "unknown"):
                self.status = "cancelled"
                self.error = "Analysis cancelled by user."
            return True
        finally:
            if owns_runner and runner is not None:
                try:
                    runner.close()
                except Exception:
                    pass

    def _on_deadline_expired(self) -> None:
        self._timed_out = True
        if self.container_id and self._active_runner is not None:
            _terminate_worker_container(self._active_runner, self.container_id)

    def start(
        self,
        adapter,
        runner_factory=DockerRunner,
        image_checker: Callable[[str], str | None] | None = None,
    ) -> None:
        slug = str(getattr(adapter, "slug", None) or self.vendor_slug)
        self.vendor_slug = slug
        export_lock = get_export_lock(slug)
        if not export_lock.acquire(blocking=False):
            self.status = "failed"
            self.error = f"Another {slug} export or analysis is already running. Wait for it to finish."
            return

        runner = None
        finished = False
        cleaned_up_container = False
        root: Path | None = None
        final_report_path: Path | None = None
        final_summary_path: Path | None = None
        job_id = uuid4().hex
        self.run_id = job_id
        start_ns = time.time_ns()
        start_mono = time.monotonic()
        watchdog: Timer | None = None

        with _ANALYTICS_GUARD:
            _ACTIVE_ANALYTICS_JOBS[slug] = self

        try:
            self.status = "running"
            if not getattr(adapter, "supports_analytics", False):
                raise ValueError(f"Vendor '{slug}' does not support layer noise analytics.")

            raw_model_path = str((self.config.get("model") or {}).get("path") or "").strip()
            if not raw_model_path:
                raise ValueError("Select an ONNX model before running analysis.")

            root = adapter.active_config_path.parent
            self._workspace_root = root
            model_file = local_model_path(root, raw_model_path)
            inputs = inspect_inputs(model_file)
            inp_error = adapter.input_error(inputs)
            if inp_error:
                raise ValueError(inp_error)

            from app.vendors import get_vendor_adapter

            real_adapter = (
                adapter
                if isinstance(adapter, VendorAdapter)
                else get_vendor_adapter(slug)
            )
            if real_adapter is not None and hasattr(real_adapter, "apply_config_defaults"):
                real_adapter.apply_config_defaults(self.config, advanced_only=True)

            if hasattr(adapter, "config_error") and callable(adapter.config_error):
                cfg_error = adapter.config_error(self.config)
                if isinstance(cfg_error, str) and cfg_error.strip():
                    raise ValueError(cfg_error)

            # Resolve target analytics Docker image via adapter.analytics_docker_image() and verify availability
            if hasattr(adapter, "analytics_docker_image") and callable(adapter.analytics_docker_image):
                raw_analytics_img = adapter.analytics_docker_image()
                analytics_image = (
                    raw_analytics_img
                    if isinstance(raw_analytics_img, str) and raw_analytics_img.strip()
                    else adapter.docker_image()
                )
            else:
                analytics_image = adapter.docker_image()

            base_vendor_image = (
                adapter.docker_image()
                if hasattr(adapter, "docker_image") and callable(adapter.docker_image)
                else analytics_image
            )
            if (
                analytics_image == base_vendor_image
                and hasattr(adapter, "resolve_docker_image")
                and callable(adapter.resolve_docker_image)
            ):
                resolved_img = adapter.resolve_docker_image(self.config)
                target_image = resolved_img if isinstance(resolved_img, str) else analytics_image
            else:
                target_image = analytics_image

            effective_checker = image_checker
            if effective_checker is None and (
                runner_factory is DockerRunner
                or check_vendor_image is not _DEFAULT_CHECK_VENDOR_IMAGE
            ):
                effective_checker = check_vendor_image
            if callable(effective_checker):
                img_err = effective_checker(target_image)
                if isinstance(img_err, str) and img_err.strip():
                    req_lbl_fn = getattr(adapter, "analytics_image_requirement_label", None)
                    req_lbl = req_lbl_fn() if callable(req_lbl_fn) else None
                    if isinstance(req_lbl, str) and req_lbl.strip():
                        raise RuntimeError(
                            f"Analytics requires {req_lbl} — install it on /install first."
                        )
                    raise RuntimeError(img_err)

            uses_local_cal = (
                real_adapter.uses_local_calibration
                if real_adapter is not None
                else True
            )
            if uses_local_cal and not _has_local_calibration_data(root, self.config):
                raise ValueError(
                    "Calibration data not found. Upload calibration images before running layer noise analysis."
                )

            final_report_path = adapter.analytics_report_path(self.config)
            if final_report_path is None or not isinstance(final_report_path, Path):
                raise ValueError(f"Vendor '{slug}' did not provide a valid analytics_report_path.")
            if not is_approved_artifact_path(final_report_path, extra_roots=(root,)):
                raise ValueError("Analytics report path is outside the approved workspace directory.")

            final_summary_path = (
                adapter.analytics_summary_path(self.config)
                if hasattr(adapter, "analytics_summary_path") and callable(adapter.analytics_summary_path)
                else None
            )
            if final_summary_path is not None and not is_approved_artifact_path(
                final_summary_path, extra_roots=(root,)
            ):
                raise ValueError("Analytics summary path is outside the approved workspace directory.")

            self._original_config = deepcopy(self.config)

            runner = runner_factory()
            self._active_runner = runner

            # Ensure no leftover background export container is still running on this workspace
            reconcile_workspace_active_run(root, runner=runner)

            if self.cancel_requested:
                self.status = "cancelled"
                self.error = "Analysis cancelled by user."
                return

            if real_adapter is not None and hasattr(real_adapter, "sync_config_with_inputs"):
                self.config = real_adapter.sync_config_with_inputs(self.config, raw_model_path, inputs)
            else:
                self.config = config_with_inputs(self.config, raw_model_path, inputs)

            job_dir = root / "output" / ".jobs" / f"analytics_{job_id}"
            job_dir.mkdir(parents=True, exist_ok=True)
            self._job_dir = job_dir

            self.config = snapshot_job_inputs(self.config, root, job_dir)

            if uses_local_cal:
                dst_cal = job_dir / "calibration"
                self.calibration_source = detect_calibration_source(dst_cal) if dst_cal.is_dir() else "uploaded"
                if (
                    real_adapter is not None
                    and (dst_cal / "images").is_dir()
                    and any(
                        p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS
                        for p in (dst_cal / "images").rglob("*")
                    )
                ):
                    real_adapter.prepare_calibration(self.config, dest_dir=dst_cal)
                if dst_cal.is_dir():
                    rel_cal = dst_cal.relative_to(root).as_posix()
                    self.config.setdefault("calibration", {})["directory"] = rel_cal
                    if (
                        isinstance(self.config.get("inputs"), dict)
                        and isinstance(self.config["inputs"].get("calibration"), dict)
                        and (dst_cal / "data.npy").is_file()
                    ):
                        self.config["inputs"]["calibration"]["mode"] = "npy"
                        self.config["inputs"]["calibration"]["path"] = f"{rel_cal}/data.npy"

            snapshot = job_dir / "config.yaml"
            save_config(self.config, str(snapshot))

            protected_jobs, _, _ = collect_protected_workspace_subdirs(
                root,
                current_job_dir=job_dir,
                current_model_dir=model_file.parent,
            )
            for warn in _prune_old_subdirs(
                root / "output" / ".jobs",
                keep=MAX_RETAINED_JOBS,
                protected=protected_jobs,
            ):
                self._append_log(f"Warning: {warn}\n")

            container_snapshot_path = Path("/workspace/cmon") / snapshot.relative_to(root)
            command = adapter.analytics_docker_command(container_snapshot_path)
            if not command:
                raise ValueError(f"Vendor '{slug}' did not provide an analytics_docker_command.")

            container_name = f"toedge-analytics-{slug}-{job_id[:8]}"
            labels = {
                "toedge.managed": "true",
                "toedge.job_kind": "analytics",
                "toedge.run_id": job_id,
                "toedge.vendor_slug": slug,
                "toedge.workspace": str(root.resolve()),
            }
            raw_volumes = (
                adapter.docker_volumes(job_dir)
                if hasattr(adapter, "docker_volumes") and callable(adapter.docker_volumes)
                else None
            )
            volumes = (
                dict(raw_volumes)
                if isinstance(raw_volumes, dict) and raw_volumes
                else {str(root): {"bind": "/workspace/cmon", "mode": "rw"}}
            )
            run_kwargs: dict[str, object] = dict(
                command=command,
                volumes=volumes,
                environment={"PYTHONUNBUFFERED": "1", "CMON_ROOT": "/workspace/cmon"},
                working_dir="/workspace/cmon",
                name=container_name,
            )
            if isinstance(runner, DockerRunner) or (getattr(runner, "supports_labels", None) is True):
                run_kwargs["labels"] = labels

            self.container_id = runner.run_container(target_image, **run_kwargs)

            if self.timeout_seconds and self.timeout_seconds > 0:
                watchdog = Timer(self.timeout_seconds, self._on_deadline_expired)
                watchdog.daemon = True
                watchdog.start()

            for chunk in runner.stream_logs(self.container_id):
                decoded = (
                    chunk.decode("utf-8", errors="replace")
                    if isinstance(chunk, (bytes, bytearray))
                    else str(chunk)
                )
                self._append_log(decoded)
                if self.cancel_requested:
                    break
                if self.timeout_seconds and (time.monotonic() - start_mono) > self.timeout_seconds:
                    self._timed_out = True
                    break

            if self.cancel_requested:
                terminated = _terminate_worker_container(runner, self.container_id)
                cleaned_up_container = terminated
                if not terminated:
                    self.status = "unknown"
                    self.error = (
                        f"Cancellation requested, but could not confirm worker '{self.container_id}' stopped."
                    )
                    return
                self.status = "cancelled"
                self.error = "Analysis cancelled by user."
                return

            if self._timed_out or (self.timeout_seconds and (time.monotonic() - start_mono) > self.timeout_seconds):
                self._timed_out = True
                terminated = _terminate_worker_container(runner, self.container_id)
                cleaned_up_container = terminated
                raise TimeoutError(f"Analysis timed out after {self.timeout_seconds:.1f}s.")

            remaining_timeout = (
                max(0.1, self.timeout_seconds - (time.monotonic() - start_mono))
                if self.timeout_seconds
                else None
            )
            try:
                code = runner.wait(self.container_id, timeout=remaining_timeout)
            except TypeError:
                code = runner.wait(self.container_id)

            if self.cancel_requested:
                terminated = _terminate_worker_container(runner, self.container_id)
                cleaned_up_container = terminated
                if not terminated:
                    self.status = "unknown"
                    self.error = (
                        f"Cancellation requested, but could not confirm worker '{self.container_id}' stopped."
                    )
                    return
                self.status = "cancelled"
                self.error = "Analysis cancelled by user."
                return

            if self._timed_out:
                terminated = _terminate_worker_container(runner, self.container_id)
                cleaned_up_container = terminated
                raise TimeoutError(f"Analysis timed out after {self.timeout_seconds:.1f}s.")

            finished = True
            if code:
                raise RuntimeError(f"Analysis failed (exit code {code}). See the log for details.")

            # Promote staged report & summary from isolated per-run output dir into configured output dir
            staged_report = adapter.analytics_report_path(self.config)
            promoted_from_stage = False
            if (
                isinstance(staged_report, Path)
                and staged_report.is_file()
                and staged_report.stat().st_size > 0
            ):
                if staged_report.resolve() != final_report_path.resolve():
                    _atomic_copy_file(staged_report, final_report_path)
                    promoted_from_stage = True

            staged_summary = (
                adapter.analytics_summary_path(self.config)
                if hasattr(adapter, "analytics_summary_path") and callable(adapter.analytics_summary_path)
                else None
            )
            if (
                isinstance(staged_summary, Path)
                and isinstance(final_summary_path, Path)
                and staged_summary.is_file()
                and staged_summary.stat().st_size > 0
            ):
                if staged_summary.resolve() != final_summary_path.resolve():
                    _atomic_copy_file(staged_summary, final_summary_path)
            elif promoted_from_stage and isinstance(final_summary_path, Path) and final_summary_path.is_file():
                final_summary_path.unlink(missing_ok=True)

            if not final_report_path.is_file() or final_report_path.stat().st_size <= 0:
                raise RuntimeError(
                    "Analysis container exited 0 but did not produce analytics_report.html."
                )
            if isinstance(runner, DockerRunner) and final_report_path.stat().st_mtime_ns < start_ns:
                raise RuntimeError(
                    "Analysis container exited 0 without updating analytics_report.html."
                )

            self.report_path = final_report_path
            self.summary_path = (
                final_summary_path
                if isinstance(final_summary_path, Path) and final_summary_path.is_file()
                else None
            )
            self.summary = load_analytics_summary(adapter, self._original_config)
            self.status = "completed"
        except Exception as exc:
            if self.cancel_requested:
                terminated = True
                if self.container_id and not cleaned_up_container:
                    terminated = _terminate_worker_container(runner, self.container_id)
                    cleaned_up_container = terminated
                if terminated:
                    self.status = "cancelled"
                    self.error = "Analysis cancelled by user."
                else:
                    self.status = "unknown"
                    self.error = (
                        f"Cancellation requested, but could not confirm worker '{self.container_id}' stopped."
                    )
            elif self._timed_out or isinstance(exc, TimeoutError):
                terminated = True
                if self.container_id and not cleaned_up_container:
                    terminated = _terminate_worker_container(runner, self.container_id)
                    cleaned_up_container = terminated
                if terminated:
                    self.status = "failed"
                    self.error = f"Analysis timed out after {self.timeout_seconds:.1f}s."
                else:
                    self.status = "unknown"
                    self.error = (
                        f"Analysis timed out after {self.timeout_seconds:.1f}s, "
                        f"and worker '{self.container_id}' could not be stopped."
                    )
            else:
                if self.container_id and not finished and not cleaned_up_container:
                    _terminate_worker_container(runner, self.container_id)
                    cleaned_up_container = True
                self.status = "failed"
                self.error = format_docker_error(exc)
        finally:
            if watchdog is not None:
                watchdog.cancel()
            with _ANALYTICS_GUARD:
                if _ACTIVE_ANALYTICS_JOBS.get(slug) is self:
                    _ACTIVE_ANALYTICS_JOBS.pop(slug, None)
            self._active_runner = None
            if root is not None and isinstance(root, Path):
                scoped_paths: list[Path] = []
                if self._job_dir is not None and self._job_dir.exists():
                    scoped_paths.append(self._job_dir)
                run_out_raw = str((self.config.get("output") or {}).get("directory") or "").strip()
                if run_out_raw:
                    try:
                        scoped_paths.append(resolve_cmon_path(root, run_out_raw))
                    except Exception:
                        pass
                if final_report_path is not None and final_report_path.parent.exists():
                    scoped_paths.append(final_report_path.parent)
                for target_p in scoped_paths:
                    normalize_workspace_ownership(target_p, reference_path=root)
            if runner is not None:
                try:
                    if finished and not cleaned_up_container and self.container_id:
                        runner.remove(self.container_id)
                except Exception as exc:
                    self._append_log(f"Could not remove stopped worker: {exc}\n")
                finally:
                    try:
                        runner.close()
                    except Exception as exc:
                        self._append_log(f"Could not close Docker client: {exc}\n")
            export_lock.release()


def run_vendor_analytics(
    adapter,
    config: dict,
    *,
    on_log: Callable[[str], None] | None = None,
    runner_factory=DockerRunner,
    image_checker: Callable[[str], str | None] | None = None,
    timeout_seconds: float | None = None,
) -> AnalyticsJob:
    """Convenience helper to instantiate and execute an `AnalyticsJob` synchronously."""
    slug = str(getattr(adapter, "slug", None) or "vendor")
    job = AnalyticsJob(
        slug,
        config,
        on_log=on_log,
        timeout_seconds=timeout_seconds,
    )
    job.start(adapter, runner_factory=runner_factory, image_checker=image_checker)
    return job
