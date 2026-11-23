"""Docker execution and host bind-mount translation for conversion workers."""
from pathlib import Path
import os

import docker


class DockerRunner:
    def __init__(self):
        self.client = docker.from_env()

    def host_path(self, path: str) -> str:
        """Translate UI-container paths to paths understood by the host daemon."""
        if not Path('/.dockerenv').exists():
            return str(Path(path).resolve())
        mounts = self.client.containers.get(os.environ['HOSTNAME']).attrs['Mounts']
        for mount in sorted(mounts, key=lambda m: len(m['Destination']), reverse=True):
            try:
                suffix = Path(path).relative_to(mount['Destination'])
            except ValueError:
                continue
            if mount['Type'] == 'bind':
                return str(Path(mount['Source']) / suffix)
        raise ValueError(f'No host bind mount found for {path}')

    def run_container(self, image, command=None, volumes=None, environment=None,
                      working_dir=None, name=None, mem_limit=None) -> str:
        # Require an explicitly installed image; never download during an export.
        self.client.images.get(image)
        if name:
            try:
                existing = self.client.containers.get(name)
            except docker.errors.NotFound:
                existing = None
            if existing is not None:
                if existing.status == 'running':
                    raise RuntimeError(f"Export container '{name}' is already running.")
                existing.remove(force=True)
        effective_mem_limit = mem_limit or (os.environ.get('WORKER_MEM_LIMIT') or '').strip() or None
        translated = {self.host_path(path): spec for path, spec in (volumes or {}).items()}
        run_kwargs = dict(
            volumes=translated,
            environment=environment,
            working_dir=working_dir,
            name=name,
            detach=True,
            init=True,
            platform=os.environ.get('TARGET_PLATFORM') or 'linux/amd64',
        )
        if effective_mem_limit:
            run_kwargs['mem_limit'] = effective_mem_limit
        container = self.client.containers.run(image, command, **run_kwargs)
        return container.id

    def stream_logs(self, container_id):
        yield from self.client.containers.get(container_id).logs(stream=True, follow=True)

    def wait(self, container_id) -> int:
        return self.client.containers.get(container_id).wait()['StatusCode']

    def remove(self, container_id):
        self.client.containers.get(container_id).remove()

    def close(self):
        self.client.close()


def check_vendor_image(image: str) -> str | None:
    """Return None if Docker is reachable and image exists locally, else a warning string."""
    try:
        client = docker.from_env()
    except Exception as exc:
        return f"Docker daemon is not reachable: {exc}"
    try:
        client.images.get(image)
        return None
    except Exception:
        return f"Vendor Docker image '{image}' is not built yet. Build it before clicking Export."
    finally:
        try:
            client.close()
        except Exception:
            pass
