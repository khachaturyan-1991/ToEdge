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
                      working_dir=None, name=None) -> str:
        # Require an explicitly installed image; never download during an export.
        self.client.images.get(image)
        translated = {self.host_path(path): spec for path, spec in (volumes or {}).items()}
        container = self.client.containers.run(
            image, command, volumes=translated, environment=environment,
            working_dir=working_dir, name=name, detach=True, init=True,
            platform=os.environ.get('TARGET_PLATFORM') or 'linux/amd64',
        )
        return container.id

    def stream_logs(self, container_id):
        yield from self.client.containers.get(container_id).logs(stream=True, follow=True)

    def wait(self, container_id) -> int:
        return self.client.containers.get(container_id).wait()['StatusCode']

    def remove(self, container_id):
        self.client.containers.get(container_id).remove()

    def close(self):
        self.client.close()
