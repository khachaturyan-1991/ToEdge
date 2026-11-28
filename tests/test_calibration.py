import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
import numpy as np
import yaml

from app.core.calibration_pipeline import (
    generate_calibration_dataset,
    resolve_target_hw_dtype_and_layout,
)
from app.core.model_inputs import extract_shape_hw_and_layout

SCRIPT = Path(__file__).resolve().parents[1] / 'vendor_containers/qualcomm/cmon/app/2raw.py'


def _make_png(width: int = 12, height: int = 6) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + (b"\x20\x40\x60" * width) for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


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
            self.assertEqual((root / 'artifacts/input_list.txt').read_text().strip(), str(raw.resolve()))
            np.save(samples / 'one.npy', tensor.astype(np.float32))
            result = subprocess.run([sys.executable, str(SCRIPT), '--config', str(config)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('expected', result.stderr)

    def test_f06_nchw_and_nhwc_layout_alignment_and_2raw_compatibility(self):
        # 1. Verify extract_shape_hw_and_layout for non-square NCHW and NHWC shapes
        self.assertEqual(extract_shape_hw_and_layout([1, 3, 8, 10]), (8, 10, "NCHW"))
        self.assertEqual(extract_shape_hw_and_layout([1, 8, 10, 3]), (8, 10, "NHWC"))

        # Reject invalid batch, channels, or rank
        for bad_shape in ([2, 3, 8, 10], [1, 1, 8, 10], [1, 4, 8, 10], [1, 3, 8]):
            with self.assertRaises(ValueError):
                extract_shape_hw_and_layout(bad_shape)

        # 2. Generate calibration tensors for both NCHW [1, 3, 8, 10] and NHWC [1, 8, 10, 3]
        # and verify Qualcomm 2raw.py accepts both without shape mismatch
        for input_shape, expected_layout in (([1, 3, 8, 10], "NCHW"), ([1, 8, 10, 3], "NHWC")):
            with self.subTest(layout=expected_layout), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                cal_dir = root / "calibration"
                images_dir = cal_dir / "images"
                images_dir.mkdir(parents=True)
                (images_dir / "sample.png").write_bytes(_make_png(16, 8))

                cfg = {
                    "calibration": {
                        "directory": str(cal_dir),
                        "input_shape": input_shape,
                        "dtype": "float32",
                    },
                    "output": {"directory": str(root / "output")},
                }
                h, w, dtype, layout = resolve_target_hw_dtype_and_layout(cfg, root)
                self.assertEqual((h, w, dtype, layout), (8, 10, "float32", expected_layout))

                count = generate_calibration_dataset(
                    images_dir=images_dir,
                    output_dir=cal_dir,
                    target_h=h,
                    target_w=w,
                    dtype=dtype,
                    layout=layout,
                )
                self.assertEqual(count, 1)
                arr = np.load(cal_dir / "00000.npy")
                self.assertEqual(arr.shape, tuple(input_shape))

                cfg_path = root / "config.yaml"
                cfg_path.write_text(yaml.safe_dump(cfg))
                res = subprocess.run([sys.executable, str(SCRIPT), "--config", str(cfg_path)], capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stderr)

        # 3. Verify NXP dataloader letterboxes raw images and consumes NCHW/NHWC .npy tensors
        from vendor_containers.nxp.cmon.app.dataloader import create_representative_dataset

        with tempfile.TemporaryDirectory() as nxp_tmp:
            nroot = Path(nxp_tmp)
            ncal = nroot / "calibration"
            nimgs = ncal / "images"
            nimgs.mkdir(parents=True)
            (nimgs / "img.png").write_bytes(_make_png(20, 10))
            ncfg = {"calibration": {"directory": str(ncal), "input_shape": [1, 3, 8, 10]}}
            gen = create_representative_dataset(ncfg)
            samples = list(gen())
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0][0].shape, (1, 8, 10, 3))
            # Top row is letterbox pad (114 / 255.0)
            self.assertAlmostEqual(float(samples[0][0][0, 0, 0, 0]), 114.0 / 255.0, places=4)


if __name__ == '__main__':
    unittest.main()
