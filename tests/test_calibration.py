import json
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
import numpy as np
from PIL import Image
import yaml

from app.core.calibration_pipeline import (
    CALIBRATION_SPEC_FILENAME,
    detect_calibration_source,
    generate_calibration_dataset,
    generate_synthetic_calibration_dataset,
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

    def test_dynamic_batch_calibration_resolution_and_generation(self):
        import onnx
        from onnx import TensorProto, helper

        for dyn_shape in ([None, 3, 10, 12], ["batch", 3, 10, 12]):
            with self.subTest(dyn_shape=dyn_shape), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                model_path = root / "models" / "dyn.onnx"
                model_path.parent.mkdir(parents=True)
                inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, dyn_shape)
                out = helper.make_tensor_value_info("out", TensorProto.FLOAT, dyn_shape)
                onnx.save(
                    helper.make_model(helper.make_graph([helper.make_node("Identity", ["images"], ["out"])], "dyn", [inp], [out])),
                    str(model_path),
                )

                h, w, dtype, layout = resolve_target_hw_dtype_and_layout(
                    {"model": {"path": "models/dyn.onnx"}},
                    root,
                )
                self.assertEqual((h, w, dtype, layout), (10, 12, "float32", "NCHW"))

                # Uploaded image pipeline generates [1, 3, 10, 12]
                cal_dir = root / "calibration"
                imgs_dir = cal_dir / "images"
                imgs_dir.mkdir(parents=True)
                (imgs_dir / "img.png").write_bytes(_make_png(12, 10))
                count = generate_calibration_dataset(
                    images_dir=imgs_dir,
                    output_dir=cal_dir,
                    target_h=h,
                    target_w=w,
                    dtype=dtype,
                    layout=layout,
                )
                self.assertEqual(count, 1)
                self.assertEqual(np.load(cal_dir / "00000.npy").shape, (1, 3, 10, 12))

                # Synthetic pipeline also generates batch-1 tensors from dynamic axis 0
                synth_dir = root / "synth_cal"
                scount = generate_synthetic_calibration_dataset(
                    output_dir=synth_dir,
                    shape=dyn_shape,
                    dtype="float32",
                    fmt="individual_nchw_float",
                    num_samples=4,
                    seed=42,
                    layout="NCHW",
                )
                self.assertEqual(scount, 4)
                self.assertEqual(np.load(synth_dir / "00000.npy").shape, (1, 3, 10, 12))

    def test_synthetic_calibration_dataset_all_vendors_nchw_nhwc_and_determinism(self):
        from vendor_containers.deepx.cmon.app.convert import _prepare_calibration_images
        from vendor_containers.nxp.cmon.app.dataloader import create_representative_dataset

        for input_shape, expected_layout in (([1, 3, 12, 16], "NCHW"), ([1, 12, 16, 3], "NHWC")):
            for dtype in ("float32", "float16"):
                # 1. Qualcomm & NXP: 00000.npy .. {N-1:05d}.npy in [0.0, 1.0) matching shape and dtype
                with self.subTest(vendor="qualcomm_nxp", layout=expected_layout, dtype=dtype), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    cal_dir = root / "calibration"
                    count = generate_synthetic_calibration_dataset(
                        output_dir=cal_dir,
                        shape=input_shape,
                        dtype=dtype,
                        fmt="individual_nchw_float",
                        num_samples=6,
                        seed=42,
                        layout=expected_layout,
                        write_pngs=False,
                    )
                    self.assertEqual(count, 6)
                    self.assertEqual(detect_calibration_source(cal_dir), "synthetic")
                    spec = json.loads((cal_dir / CALIBRATION_SPEC_FILENAME).read_text(encoding="utf-8"))
                    self.assertEqual(spec["source"], "synthetic")

                    npy_files = sorted(cal_dir.glob("*.npy"))
                    self.assertEqual([p.name for p in npy_files], [f"{i:05d}.npy" for i in range(6)])
                    arr0 = np.load(npy_files[0])
                    self.assertEqual(arr0.shape, tuple(input_shape))
                    self.assertEqual(arr0.dtype, np.dtype(dtype))
                    self.assertTrue(np.all((arr0 >= 0.0) & (arr0 < 1.0)))

                    # Determinism check with identical seed
                    cal_dir_2 = root / "calibration_repeat"
                    generate_synthetic_calibration_dataset(
                        output_dir=cal_dir_2,
                        shape=input_shape,
                        dtype=dtype,
                        fmt="individual_nchw_float",
                        num_samples=6,
                        seed=42,
                        layout=expected_layout,
                    )
                    self.assertTrue(np.array_equal(arr0, np.load(cal_dir_2 / "00000.npy")))

                    # Qualcomm 2raw.py compatibility
                    q_cfg = root / "q_config.yaml"
                    q_cfg.write_text(
                        yaml.safe_dump(
                            {
                                "calibration": {
                                    "directory": str(cal_dir),
                                    "input_shape": input_shape,
                                    "dtype": dtype,
                                },
                                "output": {"directory": str(root / "q_out")},
                            }
                        )
                    )
                    res = subprocess.run([sys.executable, str(SCRIPT), "--config", str(q_cfg)], capture_output=True, text=True)
                    self.assertEqual(res.returncode, 0, res.stderr)

                    # NXP representative dataset compatibility
                    nxp_gen = create_representative_dataset(
                        {"calibration": {"directory": str(cal_dir), "input_shape": input_shape}}
                    )
                    nxp_samples = list(nxp_gen())
                    self.assertEqual(len(nxp_samples), 6)
                    self.assertEqual(nxp_samples[0][0].shape, (1, 12, 16, 3))

                # 2. Hailo: stacked data.npy with shape [N, H, W, 3] and uint8 values in 0..255
                with self.subTest(vendor="hailo", layout=expected_layout, dtype=dtype), tempfile.TemporaryDirectory() as tmp:
                    cal_dir = Path(tmp) / "calibration"
                    count = generate_synthetic_calibration_dataset(
                        output_dir=cal_dir,
                        shape=input_shape,
                        dtype=dtype,
                        fmt="stacked_nhwc_uint8",
                        num_samples=8,
                        seed=42,
                        layout=expected_layout,
                    )
                    self.assertEqual(count, 8)
                    self.assertEqual(detect_calibration_source(cal_dir), "synthetic")
                    spec = json.loads((cal_dir / CALIBRATION_SPEC_FILENAME).read_text(encoding="utf-8"))
                    self.assertEqual(spec["source"], "synthetic")
                    stacked = np.load(cal_dir / "data.npy")
                    self.assertEqual(stacked.shape, (8, 12, 16, 3))
                    self.assertEqual(stacked.dtype, np.uint8)
                    self.assertTrue(np.all((stacked >= 0) & (stacked <= 255)))

                # 3. DEEPX: per-sample .npy tensors AND synthetic (W, H) .png images in calibration/
                with self.subTest(vendor="deepx", layout=expected_layout, dtype=dtype), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    cal_dir = root / "calibration"
                    count = generate_synthetic_calibration_dataset(
                        output_dir=cal_dir,
                        shape=input_shape,
                        dtype=dtype,
                        fmt="individual_nchw_float",
                        num_samples=5,
                        seed=42,
                        layout=expected_layout,
                        write_pngs=True,
                    )
                    self.assertEqual(count, 5)
                    self.assertEqual(detect_calibration_source(cal_dir), "synthetic")
                    spec = json.loads((cal_dir / CALIBRATION_SPEC_FILENAME).read_text(encoding="utf-8"))
                    self.assertEqual(spec["source"], "synthetic")

                    npy_files = sorted(cal_dir.glob("*.npy"))
                    png_files = sorted(cal_dir.glob("*.png"))
                    self.assertEqual(len(npy_files), 5)
                    self.assertEqual(len(png_files), 5)
                    self.assertEqual(np.load(npy_files[0]).shape, tuple(input_shape))
                    with Image.open(png_files[0]) as im:
                        self.assertEqual(im.size, (16, 12))  # (W, H)

                    dx_dir, dx_count = _prepare_calibration_images(cal_dir, root / "dx_out", height=12, width=16)
                    self.assertEqual(dx_count, 5)
                    self.assertTrue((dx_dir / "00000.png").is_file())


if __name__ == '__main__':
    unittest.main()
