"""Run a snapshot of the vendor configuration in a dedicated worker container."""
from collections import deque
from copy import deepcopy
from pathlib import Path
import re
import shutil
from threading import Lock
from uuid import uuid4

from app.core.config import save_config
from app.core.docker_runner import DockerRunner, format_docker_error, normalize_workspace_ownership
from app.core.history_db import (
    PROJECT_ROOT,
    discover_artifacts,
    format_io_details,
    record_conversion,
    summarize_settings,
)
from app.core.model_inputs import inspect_inputs, config_with_inputs, local_model_path

_VENDOR_LOCKS_GUARD = Lock()
_VENDOR_LOCKS: dict[str, Lock] = {}
MAX_RETAINED_JOBS = 10
MAX_RETAINED_MODELS = 5


def get_export_lock(vendor_slug: str) -> Lock:
    """Return the per-vendor export lock so different vendors can export concurrently."""
    with _VENDOR_LOCKS_GUARD:
        lock = _VENDOR_LOCKS.get(vendor_slug)
        if lock is None:
            lock = Lock()
            _VENDOR_LOCKS[vendor_slug] = lock
        return lock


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


class ConversionJob:
    def __init__(self, vendor_slug: str, config: dict):
        self.vendor_slug = vendor_slug
        self.config = deepcopy(config)
        self.status = 'pending'
        self.logs = deque(maxlen=1000)
        self.error = None
        self.container_id = None
        self.latency_ms: float | None = None
        self.fps: float | None = None

    def start(self, adapter, runner_factory=DockerRunner):
        export_lock = get_export_lock(self.vendor_slug)
        if not export_lock.acquire(blocking=False):
            self.status = 'failed'
            self.error = f'Another {self.vendor_slug} export is running. Wait for it to finish.'
            return
        runner = None
        finished = False
        root = None
        model_file = None
        inputs = None
        job_id = uuid4().hex
        try:
            self.status = 'running'
            if not str(self.config.get('model', {}).get('path', '')).strip():
                raise ValueError('Enter a model path before exporting.')
            root = adapter.active_config_path.parent
            model_file = local_model_path(root, self.config['model']['path'])
            inputs = inspect_inputs(model_file)
            error = adapter.input_error(inputs)
            if error:
                raise ValueError(error)
            if hasattr(adapter, 'config_error') and callable(adapter.config_error):
                cfg_error = adapter.config_error(self.config)
                if isinstance(cfg_error, str) and cfg_error.strip():
                    raise ValueError(cfg_error)
            self.config = config_with_inputs(self.config, self.config['model']['path'], inputs)
            job_dir = root / 'output' / '.jobs' / job_id
            job_dir.mkdir(parents=True)
            snapshot = job_dir / 'config.yaml'
            save_config(self.config, str(snapshot))
            _prune_old_subdirs(root / 'output' / '.jobs', keep=MAX_RETAINED_JOBS, protected={job_dir})
            _prune_old_subdirs(root / 'models', keep=MAX_RETAINED_MODELS, protected={model_file.parent})
            runner = runner_factory()
            selected_ver = str(self.config.get('docker_version') or '').strip()
            if selected_ver and hasattr(adapter, 'image_for_version') and callable(adapter.image_for_version):
                resolved_img = adapter.image_for_version(selected_ver)
                target_image = resolved_img if isinstance(resolved_img, str) else adapter.docker_image()
            else:
                target_image = adapter.docker_image()
            self.container_id = runner.run_container(
                target_image,
                command=adapter.docker_command(Path('/workspace/cmon') / snapshot.relative_to(root)),
                volumes=adapter.docker_volumes(job_dir),
                environment={'PYTHONUNBUFFERED': '1'},
                working_dir='/workspace/cmon',
                name=f'toedge-export-{self.vendor_slug}-{job_id[:8]}',
            )
            for chunk in runner.stream_logs(self.container_id):
                self.logs.append(chunk.decode('utf-8', errors='replace'))
            code = runner.wait(self.container_id)
            finished = True
            if code:
                raise RuntimeError(f'Export failed (exit code {code}). See the log below.')
            self.status = 'completed'
        except Exception as exc:
            self.error = format_docker_error(exc)
            self.status = 'failed'
        finally:
            if root is not None and isinstance(root, Path):
                for sub in ('output', 'models', 'calibration'):
                    normalize_workspace_ownership(root / sub, reference_path=root)
            self._record_history(adapter, root, model_file, inputs, job_id)
            if runner:
                try:
                    if finished:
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
                discover_artifacts(self.vendor_slug, root, self.config)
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
