"""Run a snapshot of the vendor configuration in a dedicated worker container."""
from collections import deque
from copy import deepcopy
from pathlib import Path
from threading import Lock
from uuid import uuid4

from app.core.config import save_config
from app.core.docker_runner import DockerRunner
from app.core.model_inputs import inspect_inputs, config_with_inputs, local_model_path

_EXPORT_LOCK = Lock()


class ConversionJob:
    def __init__(self, vendor_slug: str, config: dict):
        self.vendor_slug = vendor_slug
        self.config = deepcopy(config)
        self.status = 'pending'
        self.logs = deque(maxlen=1000)
        self.error = None
        self.container_id = None

    def start(self, adapter, runner_factory=DockerRunner):
        if not _EXPORT_LOCK.acquire(blocking=False):
            self.status = 'failed'
            self.error = 'Another export is running. Wait for it to finish.'
            return
        runner = None
        finished = False
        try:
            self.status = 'running'
            if not str(self.config.get('model', {}).get('path', '')).strip():
                raise ValueError('Enter a model path before exporting.')
            root = adapter.active_config_path.parent
            inputs = inspect_inputs(local_model_path(root, self.config['model']['path']))
            error = adapter.input_error(inputs)
            if error:
                raise ValueError(error)
            self.config = config_with_inputs(self.config, self.config['model']['path'], inputs)
            job_dir = root / 'output' / '.jobs' / uuid4().hex
            job_dir.mkdir(parents=True)
            snapshot = job_dir / 'config.yaml'
            save_config(self.config, str(snapshot))
            runner = runner_factory()
            self.container_id = runner.run_container(
                adapter.docker_image(),
                command=adapter.docker_command(Path('/workspace/cmon') / snapshot.relative_to(root)),
                volumes=adapter.docker_volumes(job_dir),
                environment={'PYTHONUNBUFFERED': '1'},
                working_dir='/workspace/cmon',
                name=f'toedge-export-{self.vendor_slug}',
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
            _EXPORT_LOCK.release()
