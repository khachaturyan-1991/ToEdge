import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import yaml

SCRIPT = Path(__file__).resolve().parents[1] / 'vendor_containers/qualcomm/cmon/app/2raw.py'


class CalibrationTests(unittest.TestCase):
    def test_configured_paths_shape_dtype_and_invalid_sample(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            samples = root / 'samples'
            samples.mkdir()
            tensor = np.arange(6, dtype=np.float16).reshape(1, 2, 3)
            np.save(samples / 'one.npy', tensor)
            config = root / 'custom.yaml'
            config.write_text(yaml.safe_dump({'calibration': {'directory': str(samples), 'input_shape': [1, 2, 3], 'dtype': 'float16'}, 'output': {'directory': str(root / 'artifacts')}}))
            result = subprocess.run([sys.executable, str(SCRIPT), '--config', str(config)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            raw = root / 'artifacts/calibration_raw/00000.raw'
            self.assertEqual(raw.read_bytes(), tensor.tobytes())
            self.assertEqual((root / 'artifacts/input_list.txt').read_text(), str(raw) + '\n')
            np.save(samples / 'one.npy', tensor.astype(np.float32))
            result = subprocess.run([sys.executable, str(SCRIPT), '--config', str(config)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('expected', result.stderr)


if __name__ == '__main__':
    unittest.main()
