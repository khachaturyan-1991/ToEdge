"""Run a snapshot of the vendor configuration in a dedicated worker container."""
from collections import deque
from copy import deepcopy
from pathlib import Path
import shutil
from threading import Lock
from uuid import uuid4

from app.core.config import save_config
from app.core.docker_runner import DockerRunner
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


class ConversionJob:
    def __init__(self, vendor_slug: str, config: dict):
        self.vendor_slug = vendor_slug
        self.config = deepcopy(config)
        self.status = 'pending'
        self.logs = deque(maxlen=1000)
        self.error = None
        self.container_id = None

    def start(self, adapter, runner_factory=DockerRunner):
        export_lock = get_export_lock(self.vendor_slug)
        if not export_lock.acquire(blocking=False):
            self.status = 'failed'
            self.error = f'Another {self.vendor_slug} export is running. Wait for it to finish.'
            return
        runner = None
        finished = False
        root = None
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
            self.config = config_with_inputs(self.config, self.config['model']['path'], inputs)
            job_id = uuid4().hex
            job_dir = root / 'output' / '.jobs' / job_id
            job_dir.mkdir(parents=True)
            snapshot = job_dir / 'config.yaml'
            save_config(self.config, str(snapshot))
            _prune_old_subdirs(root / 'output' / '.jobs', keep=MAX_RETAINED_JOBS, protected={job_dir})
            _prune_old_subdirs(root / 'models', keep=MAX_RETAINED_MODELS, protected={model_file.parent})
            runner = runner_factory()
            self.container_id = runner.run_container(
                adapter.docker_image(),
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
            self.error = str(exc)
            self.status = 'failed'
        finally:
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
