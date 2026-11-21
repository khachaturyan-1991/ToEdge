"""Install 2.45's declared dependencies on Noble; do not spoof the OS."""
import ast
from pathlib import Path
import subprocess
import sys

sdk = Path('/etc/qairt-sdk-root').read_text().strip()
tree = ast.parse(Path(sdk, 'bin/check-python-dependency').read_text())
tables = [node.value for node in ast.walk(tree)
          if isinstance(node, ast.Assign)
          and any(isinstance(t, ast.Name) and t.id == 'required_packages'
                  for t in node.targets)
          and isinstance(node.value, ast.Dict)]
assert len(tables) == 1, 'SDK dependency table changed; review installer'
packages = ast.literal_eval(tables[0])
# ONNX 1.19.1 requires protobuf >=4.25.1. PyYAML 5.3 predates Python 3.10
# wheels and fails with modern build tools. These are explicit deviations.
packages.update({'protobuf': '4.25.8', 'pyyaml': '6.0.2',
                 'onnx': '1.19.1', 'onnxruntime': '1.23.2', 'onnxsim': '0.4.36'})
print('Installing SDK table with explicit protobuf/PyYAML overrides', flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install',
                *[f'{name}=={version}' for name, version in packages.items()]], check=True)
