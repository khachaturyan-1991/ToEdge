"""Run a snapshot of the vendor configuration in a dedicated worker container."""
from collections import deque
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from threading import Lock, Timer
import time
from uuid import uuid4

from app.core.config import save_config
from app.core.docker_runner import (
    DockerRunner,
    format_docker_error,
    inspect_image_provenance,
    normalize_workspace_ownership,
)
from app.core.history_db import (
    PROJECT_ROOT,
    discover_artifacts,
    format_io_details,
    record_conversion,
    stage_run_artifacts,
    summarize_settings,
)
from app.core.model_inputs import inspect_inputs, config_with_inputs, local_model_path
from app.core.workspace_paths import resolve_cmon_path

_VENDOR_LOCKS_GUARD = Lock()
_VENDOR_LOCKS: dict[str, Lock] = {}
_ACTIVE_JOBS: dict[str, "ConversionJob"] = {}
MAX_RETAINED_JOBS = 10
MAX_RETAINED_MODELS = 5
DEFAULT_JOB_TIMEOUT_SECONDS = 3600.0
ACTIVE_RUN_FILENAME = ".active_run.json"


def get_export_lock(vendor_slug: str) -> Lock:
    """Return the per-vendor export lock so different vendors can export concurrently."""
    with _VENDOR_LOCKS_GUARD:
        lock = _VENDOR_LOCKS.get(vendor_slug)
        if lock is None:
            lock = Lock()
            _VENDOR_LOCKS[vendor_slug] = lock
        return lock


def _hardlink_or_copy(src: str | Path, dst: str | Path) -> None:
    """Create a hardlink from `src` to `dst` when on the same filesystem, falling back to `shutil.copy2`."""
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        dst_path.unlink()
    try:
        os.link(src_path, dst_path)
    except OSError:
        shutil.copy2(src_path, dst_path)


def snapshot_job_inputs(config: dict, root: Path, job_dir: Path) -> dict:
    """
    Create an immutable per-job snapshot of calibration tensors/images and model scripts inside `job_dir`
    and return an updated config dict pointing to the job-scoped paths.
    """
    updated = deepcopy(config)

    # 1. Snapshot calibration directory (if present on disk)
    cal_cfg = updated.get("calibration")
    if isinstance(cal_cfg, dict) and cal_cfg.get("directory"):
        src_cal = resolve_cmon_path(root, str(cal_cfg["directory"]))
        if src_cal.is_dir():
            dst_cal = job_dir / "calibration"
            shutil.copytree(src_cal, dst_cal, copy_function=_hardlink_or_copy, dirs_exist_ok=True)
            rel_cal = dst_cal.relative_to(root).as_posix()
            cal_cfg["directory"] = rel_cal
            inputs_cfg = updated.get("inputs")
            if isinstance(inputs_cfg, dict) and isinstance(inputs_cfg.get("calibration"), dict):
                if (dst_cal / "data.npy").is_file():
                    inputs_cfg["calibration"]["path"] = (dst_cal / "data.npy").relative_to(root).as_posix()
    elif isinstance(updated.get("inputs"), dict) and isinstance(updated["inputs"].get("calibration"), dict):
        raw_cal_path = str(updated["inputs"]["calibration"].get("path") or "").strip()
        if raw_cal_path:
            src_cal_file = resolve_cmon_path(root, raw_cal_path)
            if src_cal_file.is_file():
                dst_cal_file = job_dir / "calibration" / src_cal_file.name
                _hardlink_or_copy(src_cal_file, dst_cal_file)
                updated["inputs"]["calibration"]["path"] = dst_cal_file.relative_to(root).as_posix()

    # 2. Snapshot Hailo optimize.model_script and compile.model_script (if present on disk)
    for section_key in ("optimize", "compile"):
        sec = updated.get(section_key)
        if isinstance(sec, dict) and sec.get("model_script"):
            raw_script = str(sec["model_script"]).strip()
            if raw_script:
                src_script = resolve_cmon_path(root, raw_script)
                if src_script.is_file():
                    dst_script = job_dir / f"{section_key}_{src_script.name}"
                    _hardlink_or_copy(src_script, dst_script)
                    sec["model_script"] = dst_script.relative_to(root).as_posix()

    # 3. Isolate output directory per run under <base_output_dir>/runs/<job_id>
    out_cfg = updated.setdefault("output", {})
    if isinstance(out_cfg, dict):
        base_out_raw = str(out_cfg.get("directory") or "output").strip() or "output"
        out_name = str(out_cfg.get("name") or "model").strip() or "model"
        base_out_dir = resolve_cmon_path(root, base_out_raw)
        run_out_dir = base_out_dir / "runs" / job_dir.name
        run_out_dir.mkdir(parents=True, exist_ok=True)
        try:
            run_out_rel = run_out_dir.relative_to(root.resolve()).as_posix()
        except ValueError:
            try:
                run_out_rel = run_out_dir.relative_to(root).as_posix()
            except ValueError:
                run_out_rel = str(run_out_dir)
        out_cfg["_base_directory"] = base_out_raw
        out_cfg["directory"] = run_out_rel
        outputs_cfg = updated.get("outputs")
        if isinstance(outputs_cfg, dict):
            outputs_cfg["parsed_har"] = f"{run_out_rel}/{out_name}.parsed.har"
            outputs_cfg["optimized_har"] = f"{run_out_rel}/{out_name}.optimized.har"
            outputs_cfg["hef"] = f"{run_out_rel}/{out_name}.hef"

    return updated


def _prune_old_subdirs(parent: Path, keep: int, protected: set[Path] | None = None) -> None:
    """Keep the `keep` newest subdirectories (plus any protected paths) and remove older ones."""
    if not parent.is_dir():
        return
    protected_resolved = {p.resolve() for p in (protected or set())}
    subdirs = sorted(
        (d for d in parent.iterdir() if d.is_dir()),
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    retained = 0
    for d in subdirs:
        if d.resolve() in protected_resolved:
            continue
        retained += 1
        if retained > keep:
            shutil.rmtree(d, ignore_errors=True)


def _compute_file_sha256(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _compute_dir_sha256(directory: Path | None) -> str | None:
    if directory is None or not directory.is_dir():
        return None
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    if not files:
        return None
    digest = hashlib.sha256()
    for p in files:
        rel = p.relative_to(directory).as_posix().encode("utf-8")
        digest.update(rel + b"\0")
        with p.open("rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
    return digest.hexdigest()


def _get_git_revision(repo_root: Path = PROJECT_ROOT) -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=2,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return None


def build_run_manifest(
    *,
    run_id: str,
    vendor_slug: str,
    status: str,
    effective_config: dict,
    model_file: Path | None,
    root: Path | None,
    image_provenance: dict,
    artifact_name: str,
    artifact_paths: list[str],
    latency_ms: float | None,
    fps: float | None,
) -> dict:
    """Construct a per-run provenance manifest capturing toolchain, input hashes, and effective config."""
    cal_sha = None
    script_sha = None
    if root is not None:
        cal_raw = str((effective_config.get("calibration") or {}).get("directory") or "").strip()
        if cal_raw:
            try:
                cal_sha = _compute_dir_sha256(resolve_cmon_path(root, cal_raw))
            except Exception:
                pass
        opt_script = str((effective_config.get("optimize") or {}).get("model_script") or "").strip()
        if opt_script:
            try:
                script_sha = _compute_file_sha256(resolve_cmon_path(root, opt_script))
            except Exception:
                pass

    return {
        "run_id": run_id,
        "vendor_slug": vendor_slug,
        "status": status,
        "recorded_at_unix": time.time(),
        "git_revision": _get_git_revision(),
        "docker": image_provenance,
        "inputs": {
            "model_path": str((effective_config.get("model") or {}).get("path") or ""),
            "model_sha256": _compute_file_sha256(model_file),
            "calibration_sha256": cal_sha,
            "model_script_sha256": script_sha,
        },
        "effective_config": effective_config,
        "outputs": {
            "artifact_name": artifact_name,
            "artifact_paths": list(artifact_paths),
            "latency_ms": latency_ms,
            "fps": fps,
        },
    }


def extract_performance_metrics(logs) -> tuple[float | None, float | None]:
    """Parse `(latency_ms, fps)` from worker stdout logs (`QAIHUB_METRICS:`, `HAILO_METRICS:`, or `TOEDGE_METRICS:`)."""
    text = "".join(logs) if not isinstance(logs, str) else logs
    matches = list(
        re.finditer(
            r"(?:TOEDGE_METRICS|QAIHUB_METRICS|HAILO_METRICS):\s*latency_ms=([0-9]+(?:\.[0-9]+)?)\s+fps=([0-9]+(?:\.[0-9]+)?)",
            text,
        )
    )
    if not matches:
        return None, None
    last = matches[-1]
    return float(last.group(1)), float(last.group(2))


def active_run_file_path(root: Path) -> Path:
    """Return the path to the persisted active-run state file for a vendor workspace."""
    return Path(root) / "output" / ACTIVE_RUN_FILENAME


def write_active_run_state(root: Path, state: dict) -> Path:
    """Atomically persist active run metadata (`run_id`, `vendor_slug`, `container_id`, `status`, paths)."""
    target = active_run_file_path(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{ACTIVE_RUN_FILENAME}.{uuid4().hex}.tmp"
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(target)
    job_dir_str = state.get("job_dir")
    if job_dir_str:
        job_state_path = Path(job_dir_str) / "run_state.json"
        if job_state_path.parent.is_dir():
            job_state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return target


def read_active_run_state(root: Path) -> dict | None:
    """Read the persisted active-run state dict for `root`, or None if no active/unreconciled run exists."""
    target = active_run_file_path(root)
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def clear_active_run_state(root: Path | None, expected_run_id: str | None = None) -> None:
    """Remove `.active_run.json` from `root` (if it matches `expected_run_id` when specified)."""
    if root is None or not isinstance(root, Path):
        return
    target = active_run_file_path(root)
    if not target.is_file():
        return
    if expected_run_id is not None:
        current = read_active_run_state(root)
        if current and current.get("run_id") not in (None, expected_run_id):
            return
    try:
        target.unlink()
    except OSError:
        pass


def _terminate_worker_container(runner, container_id: str | None) -> bool:
    """Stop and remove `container_id` via `runner`, returning True if cleanup succeeded."""
    if not runner or not container_id:
        return False
    stopped = False
    if hasattr(runner, "stop") and callable(runner.stop):
        try:
            runner.stop(container_id)
            stopped = True
        except Exception:
            pass
    try:
        runner.remove(container_id)
        return True
    except Exception:
        return stopped


def reconcile_workspace_active_run(
    root: Path,
    runner=None,
    runner_factory=DockerRunner,
    *,
    force_cancel: bool = False,
) -> dict | None:
    """
    Reconcile any persisted `.active_run.json` in `root`.

    - If `force_cancel=True`, stops and removes the owned container and clears `.active_run.json`.
    - If the container has already exited (`exited`, `dead`, `not_found`), removes the container,
      updates history if needed, and clears `.active_run.json`.
    - If the container is still `running` (or its status cannot be verified because Docker is
      unreachable), raises `RuntimeError` to prevent an unsafe retry collision on the same workspace.
    """
    state = read_active_run_state(root)
    if not state:
        return None

    run_id = str(state.get("run_id") or "unknown")
    vendor_slug = str(state.get("vendor_slug") or "vendor")
    container_id = state.get("container_id")
    owns_runner = False
    active_runner = runner

    try:
        if active_runner is None:
            active_runner = runner_factory()
            owns_runner = True

        if force_cancel:
            _terminate_worker_container(active_runner, container_id)
            clear_active_run_state(root, expected_run_id=run_id)
            state["status"] = "cancelled"
            return state

        if not container_id:
            clear_active_run_state(root, expected_run_id=run_id)
            return state

        if hasattr(active_runner, "container_status") and callable(active_runner.container_status):
            c_status, exit_code = active_runner.container_status(container_id)
        else:
            c_status, exit_code = "not_found", 0

        if c_status in ("running", "restarting", "paused", "created"):
            raise RuntimeError(
                f"Previous {vendor_slug} worker container '{container_id}' (run {run_id[:8]}) is still running. "
                "Wait for it to finish or cancel it before starting a new export."
            )

        if c_status in ("exited", "dead"):
            try:
                active_runner.remove(container_id)
            except Exception:
                pass
            clear_active_run_state(root, expected_run_id=run_id)
            state["status"] = "completed" if exit_code == 0 else "failed"
            return state

        if c_status == "not_found":
            clear_active_run_state(root, expected_run_id=run_id)
            state["status"] = "reaped"
            return state

        raise RuntimeError(
            f"Cannot verify status of previous {vendor_slug} worker '{container_id}' (run {run_id[:8]}, status={c_status!r}). "
            "Reconcile or cancel the active job before retrying."
        )
    except RuntimeError:
        raise
    except Exception as exc:
        if force_cancel:
            clear_active_run_state(root, expected_run_id=run_id)
            state["status"] = "cancelled"
            return state
        state["status"] = "unknown"
        write_active_run_state(root, state)
        raise RuntimeError(
            f"Cannot verify status of previous {vendor_slug} worker '{container_id}' (run {run_id[:8]}): "
            f"{format_docker_error(exc)}. Reconcile or cancel the active job before retrying."
        ) from exc
    finally:
        if owns_runner and active_runner is not None:
            try:
                active_runner.close()
            except Exception:
                pass


def cancel_active_workspace_run(root: Path, runner_factory=DockerRunner) -> dict | None:
    """Force-cancel and clean up any active or unknown run persisted in `root`."""
    with _VENDOR_LOCKS_GUARD:
        for slug, job in list(_ACTIVE_JOBS.items()):
            job.cancel(runner_factory=runner_factory)
    return reconcile_workspace_active_run(root, runner_factory=runner_factory, force_cancel=True)


def reconcile_all_active_runs(runner_factory=DockerRunner) -> list[dict]:
    """Scan all vendor workspaces on startup and reconcile any leftover `.active_run.json` records."""
    reconciled: list[dict] = []
    vc_dir = PROJECT_ROOT / "vendor_containers"
    if not vc_dir.is_dir():
        return reconciled
    for cmon_dir in sorted(vc_dir.glob("*/cmon")):
        if not active_run_file_path(cmon_dir).is_file():
            continue
        try:
            res = reconcile_workspace_active_run(cmon_dir, runner_factory=runner_factory, force_cancel=False)
            if res:
                reconciled.append(res)
        except Exception:
            state = read_active_run_state(cmon_dir)
            if state:
                reconciled.append(state)
    return reconciled


def shutdown_active_jobs(runner_factory=DockerRunner) -> list[str]:
    """Stop and remove all currently running owned worker containers on application shutdown."""
    cancelled_ids: list[str] = []
    with _VENDOR_LOCKS_GUARD:
        jobs = list(_ACTIVE_JOBS.values())
    for job in jobs:
        if job.cancel(runner_factory=runner_factory) and job.run_id:
            cancelled_ids.append(job.run_id)

    vc_dir = PROJECT_ROOT / "vendor_containers"
    if vc_dir.is_dir():
        for cmon_dir in sorted(vc_dir.glob("*/cmon")):
            if active_run_file_path(cmon_dir).is_file():
                try:
                    res = reconcile_workspace_active_run(cmon_dir, runner_factory=runner_factory, force_cancel=True)
                    if res and res.get("run_id") and res["run_id"] not in cancelled_ids:
                        cancelled_ids.append(str(res["run_id"]))
                except Exception:
                    pass
    return cancelled_ids


class ConversionJob:
    def __init__(self, vendor_slug: str, config: dict, timeout_seconds: float | None = None):
        self.vendor_slug = vendor_slug
        self.config = deepcopy(config)
        self.status = 'pending'
        self.logs = deque(maxlen=1000)
        self.error = None
        self.container_id = None
        self.run_id: str | None = None
        self.latency_ms: float | None = None
        self.fps: float | None = None
        self.cancel_requested: bool = False
        self._timed_out: bool = False
        self._active_runner = None
        self._workspace_root: Path | None = None
        self._job_dir: Path | None = None
        self._image_provenance: dict = {}
        self._staged_artifact_name: str = '—'
        self._staged_artifact_paths: list[str] = []

        if timeout_seconds is not None:
            self.timeout_seconds = float(timeout_seconds)
        elif self.config.get('timeout_seconds') is not None:
            self.timeout_seconds = float(self.config['timeout_seconds'])
        elif (os.environ.get('TOEDGE_JOB_TIMEOUT_SECONDS') or '').strip():
            self.timeout_seconds = float(os.environ['TOEDGE_JOB_TIMEOUT_SECONDS'])
        else:
            self.timeout_seconds = DEFAULT_JOB_TIMEOUT_SECONDS

    def cancel(self, runner_factory=DockerRunner) -> bool:
        """Request cancellation of this job and stop/remove its worker container if running."""
        self.cancel_requested = True
        cid = self.container_id
        runner = self._active_runner
        owns_runner = False
        try:
            if cid:
                if runner is None:
                    try:
                        runner = runner_factory()
                        owns_runner = True
                    except Exception:
                        runner = None
                _terminate_worker_container(runner, cid)
            if self.status in ('pending', 'running', 'unknown'):
                self.status = 'cancelled'
                self.error = 'Export cancelled by user.'
            if self._workspace_root is not None:
                clear_active_run_state(self._workspace_root, expected_run_id=self.run_id)
            return True
        finally:
            if owns_runner and runner is not None:
                try:
                    runner.close()
                except Exception:
                    pass

    def _on_deadline_expired(self) -> None:
        """Watchdog callback invoked when the job exceeds `self.timeout_seconds`."""
        self._timed_out = True
        if self.container_id and self._active_runner is not None:
            _terminate_worker_container(self._active_runner, self.container_id)

    def start(self, adapter, runner_factory=DockerRunner):
        export_lock = get_export_lock(self.vendor_slug)
        if not export_lock.acquire(blocking=False):
            self.status = 'failed'
            self.error = f'Another {self.vendor_slug} export is running. Wait for it to finish.'
            return
        runner = None
        finished = False
        cleaned_up_container = False
        root = None
        model_file = None
        inputs = None
        job_id = uuid4().hex
        self.run_id = job_id
        start_ns = time.time_ns()
        start_mono = time.monotonic()
        watchdog: Timer | None = None
        with _VENDOR_LOCKS_GUARD:
            _ACTIVE_JOBS[self.vendor_slug] = self
        try:
            self.status = 'running'
            if not str(self.config.get('model', {}).get('path', '')).strip():
                raise ValueError('Enter a model path before exporting.')
            root = adapter.active_config_path.parent
            self._workspace_root = root
            model_file = local_model_path(root, self.config['model']['path'])
            inputs = inspect_inputs(model_file)
            error = adapter.input_error(inputs)
            if error:
                raise ValueError(error)
            if hasattr(adapter, 'config_error') and callable(adapter.config_error):
                cfg_error = adapter.config_error(self.config)
                if isinstance(cfg_error, str) and cfg_error.strip():
                    raise ValueError(cfg_error)
            runner = runner_factory()
            self._active_runner = runner

            # Reconcile any leftover active/unknown worker on this workspace before modifying job state
            reconcile_workspace_active_run(root, runner=runner)

            if self.cancel_requested:
                self.status = 'cancelled'
                self.error = 'Export cancelled by user.'
                return

            self.config = config_with_inputs(self.config, self.config['model']['path'], inputs)
            job_dir = root / 'output' / '.jobs' / job_id
            job_dir.mkdir(parents=True)
            self._job_dir = job_dir
            self.config = snapshot_job_inputs(self.config, root, job_dir)
            snapshot = job_dir / 'config.yaml'
            save_config(self.config, str(snapshot))
            _prune_old_subdirs(root / 'output' / '.jobs', keep=MAX_RETAINED_JOBS, protected={job_dir})
            _prune_old_subdirs(root / 'models', keep=MAX_RETAINED_MODELS, protected={model_file.parent})

            selected_ver = str(self.config.get('docker_version') or '').strip()
            if selected_ver and hasattr(adapter, 'image_for_version') and callable(adapter.image_for_version):
                resolved_img = adapter.image_for_version(selected_ver)
                target_image = resolved_img if isinstance(resolved_img, str) else adapter.docker_image()
            else:
                target_image = adapter.docker_image()

            if isinstance(runner, DockerRunner):
                self._image_provenance = inspect_image_provenance(target_image)
            else:
                self._image_provenance = {
                    'image': target_image,
                    'image_id': None,
                    'repo_digests': [],
                    'labels': {},
                    'sdk_version': selected_ver or None,
                }

            container_name = f'toedge-export-{self.vendor_slug}-{job_id[:8]}'
            labels = {
                'toedge.managed': 'true',
                'toedge.run_id': job_id,
                'toedge.vendor_slug': self.vendor_slug,
                'toedge.workspace': str(root.resolve()),
            }
            run_kwargs = dict(
                command=adapter.docker_command(Path('/workspace/cmon') / snapshot.relative_to(root)),
                volumes=adapter.docker_volumes(job_dir),
                environment={'PYTHONUNBUFFERED': '1'},
                working_dir='/workspace/cmon',
                name=container_name,
            )
            if isinstance(runner, DockerRunner) or getattr(runner, 'supports_labels', False):
                run_kwargs['labels'] = labels

            self.container_id = runner.run_container(target_image, **run_kwargs)

            # Persist active run state BEFORE monitoring starts so crashes/restarts can recover ownership
            active_state = {
                'run_id': job_id,
                'vendor_slug': self.vendor_slug,
                'container_id': self.container_id,
                'container_name': container_name,
                'workspace_root': str(root.resolve()),
                'job_dir': str(job_dir.resolve()),
                'output_dir': str((root / str(self.config.get('output', {}).get('directory') or 'output')).resolve()),
                'status': 'running',
                'started_at': time.time(),
                'timeout_seconds': self.timeout_seconds,
            }
            write_active_run_state(root, active_state)

            if self.timeout_seconds and self.timeout_seconds > 0:
                watchdog = Timer(self.timeout_seconds, self._on_deadline_expired)
                watchdog.daemon = True
                watchdog.start()

            for chunk in runner.stream_logs(self.container_id):
                self.logs.append(chunk.decode('utf-8', errors='replace'))
                if self.cancel_requested:
                    break
                if self.timeout_seconds and (time.monotonic() - start_mono) > self.timeout_seconds:
                    self._timed_out = True
                    break

            if self.cancel_requested:
                _terminate_worker_container(runner, self.container_id)
                cleaned_up_container = True
                clear_active_run_state(root, expected_run_id=job_id)
                self.status = 'cancelled'
                self.error = 'Export cancelled by user.'
                return

            if self._timed_out or (self.timeout_seconds and (time.monotonic() - start_mono) > self.timeout_seconds):
                self._timed_out = True
                _terminate_worker_container(runner, self.container_id)
                cleaned_up_container = True
                clear_active_run_state(root, expected_run_id=job_id)
                raise TimeoutError(f'Export timed out after {self.timeout_seconds:.1f}s.')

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
                _terminate_worker_container(runner, self.container_id)
                cleaned_up_container = True
                clear_active_run_state(root, expected_run_id=job_id)
                self.status = 'cancelled'
                self.error = 'Export cancelled by user.'
                return

            if self._timed_out:
                _terminate_worker_container(runner, self.container_id)
                cleaned_up_container = True
                clear_active_run_state(root, expected_run_id=job_id)
                raise TimeoutError(f'Export timed out after {self.timeout_seconds:.1f}s.')

            finished = True
            clear_active_run_state(root, expected_run_id=job_id)
            if code:
                raise RuntimeError(f'Export failed (exit code {code}). See the log below.')
            require_fresh = isinstance(runner, DockerRunner) or bool(getattr(runner, 'require_artifacts', False))
            base_out_raw = str((self.config.get('output') or {}).get('_base_directory') or 'output')
            self._staged_artifact_name, self._staged_artifact_paths = stage_run_artifacts(
                self.vendor_slug,
                root,
                self.config,
                job_id,
                base_out_dir_raw=base_out_raw,
                min_mtime_ns=start_ns,
                allow_preexisting_fallback=not require_fresh,
            )
            if require_fresh and not self._staged_artifact_paths:
                raise RuntimeError(
                    'Export container exited 0 but did not produce fresh non-empty output artifacts.'
                )
            self.status = 'completed'
        except Exception as exc:
            if self.cancel_requested:
                if self.container_id and not cleaned_up_container:
                    _terminate_worker_container(runner, self.container_id)
                    cleaned_up_container = True
                clear_active_run_state(root, expected_run_id=job_id)
                self.status = 'cancelled'
                self.error = 'Export cancelled by user.'
            elif self._timed_out or isinstance(exc, TimeoutError):
                if self.container_id and not cleaned_up_container:
                    _terminate_worker_container(runner, self.container_id)
                    cleaned_up_container = True
                clear_active_run_state(root, expected_run_id=job_id)
                self.status = 'failed'
                self.error = f'Export timed out after {self.timeout_seconds:.1f}s.'
            elif self.container_id is not None and not finished:
                # Monitoring failed after container launch without confirmed container exit
                if root is not None:
                    unknown_state = read_active_run_state(root) or {
                        'run_id': job_id,
                        'vendor_slug': self.vendor_slug,
                        'container_id': self.container_id,
                        'workspace_root': str(root.resolve()),
                    }
                    unknown_state['status'] = 'unknown'
                    unknown_state['error'] = format_docker_error(exc)
                    write_active_run_state(root, unknown_state)
                self.status = 'unknown'
                self.error = (
                    f"Lost connection while monitoring worker container '{self.container_id}': "
                    f"{format_docker_error(exc)}. Worker state is unknown; reconcile or cancel before retrying."
                )
            else:
                clear_active_run_state(root, expected_run_id=job_id)
                self.error = format_docker_error(exc)
                self.status = 'failed'
        finally:
            if watchdog is not None:
                watchdog.cancel()
            with _VENDOR_LOCKS_GUARD:
                if _ACTIVE_JOBS.get(self.vendor_slug) is self:
                    _ACTIVE_JOBS.pop(self.vendor_slug, None)
            self._active_runner = None
            if root is not None and isinstance(root, Path):
                for sub in ('output', 'models', 'calibration'):
                    normalize_workspace_ownership(root / sub, reference_path=root)
            self._record_history(adapter, root, model_file, inputs, job_id)
            if runner:
                try:
                    if finished and not cleaned_up_container:
                        runner.remove(self.container_id)
                except Exception as exc:
                    self.logs.append(f'Could not remove stopped worker: {exc}')
                finally:
                    try:
                        runner.close()
                    except Exception as exc:
                        self.logs.append(f'Could not close Docker client: {exc}')
            export_lock.release()

    def _record_history(self, adapter, root: Path | None, model_file: Path | None, inputs: list[dict] | None, job_id: str) -> None:
        if root is None or not isinstance(root, Path):
            return
        try:
            raw_title = getattr(adapter, 'card_title', None) or getattr(adapter, 'name', None)
            vendor_name = raw_title if isinstance(raw_title, str) and raw_title else self.vendor_slug.capitalize()
            raw_model_path = str(self.config.get('model', {}).get('path', '') or '').strip()
            original_model_name = Path(raw_model_path).name if raw_model_path else '—'
            io_details = format_io_details(model_file, inputs or self.config.get('model', {}).get('inputs'))
            settings_summary = summarize_settings(self.vendor_slug, self.config)
            artifact_name, artifact_paths = (
                (self._staged_artifact_name, self._staged_artifact_paths)
                if self.status == 'completed'
                else ('—', [])
            )
            try:
                root.resolve().relative_to(PROJECT_ROOT.resolve())
                db_path = None
            except ValueError:
                import os
                db_path = None if os.environ.get('TOEDGE_HISTORY_DB') else (root / 'history.db')
            latency_ms, fps = extract_performance_metrics(self.logs)
            self.latency_ms = latency_ms
            self.fps = fps
            if self._job_dir is not None and self._job_dir.is_dir():
                manifest = build_run_manifest(
                    run_id=job_id,
                    vendor_slug=self.vendor_slug,
                    status=self.status,
                    effective_config=self.config,
                    model_file=model_file,
                    root=root,
                    image_provenance=self._image_provenance,
                    artifact_name=artifact_name,
                    artifact_paths=artifact_paths,
                    latency_ms=latency_ms,
                    fps=fps,
                )
                (self._job_dir / 'run_manifest.json').write_text(
                    json.dumps(manifest, indent=2),
                    encoding='utf-8',
                )
            record_conversion(
                run_id=job_id,
                vendor_slug=self.vendor_slug,
                vendor_name=vendor_name,
                original_model_name=original_model_name,
                io_details=io_details,
                settings_summary=settings_summary,
                status=self.status,
                artifact_name=artifact_name,
                artifact_paths=artifact_paths,
                fps=fps,
                latency_ms=latency_ms,
                db_path=db_path,
            )
        except Exception:
            pass
