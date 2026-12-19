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
    build_preprocessing_preview,
    compute_calibration_spec_hash,
    detect_calibration_source,
    generate_calibration_dataset,
    generate_synthetic_calibration_dataset,
    preprocess_image,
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

    def test_preprocess_image_strategies_and_cache_invalidation(self):
        # Create a 20x10 landscape image: left half red, right half blue
        raw = np.zeros((10, 20, 3), dtype=np.uint8)
        raw[:, :10] = [200, 10, 20]
        raw[:, 10:] = [30, 40, 220]
        img = Image.fromarray(raw, mode="RGB")

        # 1. letterbox (center vs top_left) with custom pad_value
        lb_center = preprocess_image(img, 20, 20, resize_strategy="letterbox", pad_value=50, pad_position="center")
        self.assertEqual(lb_center.shape, (20, 20, 3))
        self.assertEqual(lb_center.dtype, np.uint8)
        self.assertTrue(np.all(lb_center[0, 0] == 50))
        self.assertTrue(np.all(lb_center[-1, -1] == 50))
        self.assertEqual(tuple(lb_center[10, 2]), (200, 10, 20))

        lb_tl = preprocess_image(img, 20, 20, resize_strategy="letterbox", pad_value=77, pad_position="top_left")
        self.assertEqual(lb_tl.shape, (20, 20, 3))
        self.assertEqual(tuple(lb_tl[2, 2]), (200, 10, 20))
        self.assertTrue(np.all(lb_tl[-1, -1] == 77))

        # 2. center_crop preserves aspect and crops sides -> no padding pixels
        cc = preprocess_image(img, 10, 10, resize_strategy="center_crop", interpolation="nearest")
        self.assertEqual(cc.shape, (10, 10, 3))
        self.assertEqual(tuple(cc[5, 0]), (200, 10, 20))
        self.assertEqual(tuple(cc[5, -1]), (30, 40, 220))

        # 3. stretch fills target directly with no padding
        st = preprocess_image(img, 16, 8, resize_strategy="stretch", interpolation="bilinear")
        self.assertEqual(st.shape, (16, 8, 3))
        self.assertEqual(tuple(st[8, 0]), (200, 10, 20))
        self.assertEqual(tuple(st[8, -1]), (30, 40, 220))

        # 4. interpolation modes all succeed with expected output shape
        for interp in ("nearest", "bilinear", "bicubic"):
            out = preprocess_image(img, 12, 12, resize_strategy="stretch", interpolation=interp)
            self.assertEqual(out.shape, (12, 12, 3))
            self.assertEqual(out.dtype, np.uint8)

        # 5. color_format: rgb vs bgr reverses channels
        rgb_out = preprocess_image(img, 10, 10, resize_strategy="center_crop", interpolation="nearest", color_format="rgb")
        bgr_out = preprocess_image(img, 10, 10, resize_strategy="center_crop", interpolation="nearest", color_format="bgr")
        self.assertTrue(np.array_equal(rgb_out[..., ::-1], bgr_out))

        # 6. invalid arguments raise ValueError
        for bad_kwargs in (
            {"resize_strategy": "warp"},
            {"interpolation": "lanczos"},
            {"pad_value": -1},
            {"pad_value": 256},
            {"pad_value": True},
            {"pad_position": "bottom_right"},
            {"color_format": "hsv"},
        ):
            with self.subTest(bad_kwargs=bad_kwargs), self.assertRaises(ValueError):
                preprocess_image(img, 10, 10, **bad_kwargs)

        # 7. cache-hash invalidation across every preprocessing parameter
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs_dir = root / "calibration" / "images"
            imgs_dir.mkdir(parents=True)
            img_path = imgs_dir / "sample.png"
            img.save(img_path)

            base_hash = compute_calibration_spec_hash([img_path], 12, 12, "float32", "individual_nchw_float", 10, 42, "NCHW")
            for mod_kwargs in (
                {"resize_strategy": "center_crop"},
                {"interpolation": "bicubic"},
                {"pad_value": 0},
                {"pad_position": "top_left"},
                {"color_format": "bgr"},
            ):
                with self.subTest(mod_kwargs=mod_kwargs):
                    mod_hash = compute_calibration_spec_hash(
                        [img_path], 12, 12, "float32", "individual_nchw_float", 10, 42, "NCHW", **mod_kwargs
                    )
                    self.assertNotEqual(base_hash, mod_hash)

            # Changing preprocessing setting in generate_calibration_dataset invalidates cache & rebuilds .npy
            out_dir = root / "calibration"
            generate_calibration_dataset(
                imgs_dir, out_dir, 12, 12, resize_strategy="letterbox", pad_value=114, use_cache=True
            )
            arr_lb = np.load(out_dir / "00000.npy")
            generate_calibration_dataset(
                imgs_dir, out_dir, 12, 12, resize_strategy="center_crop", color_format="bgr", use_cache=True
            )
            arr_cc_bgr = np.load(out_dir / "00000.npy")
            self.assertFalse(np.array_equal(arr_lb, arr_cc_bgr))

    def test_preprocessing_config_templates_validation_and_manifest(self):
        from app.core.converter import build_run_manifest
        from app.vendors.deepx import DeepxAdapter
        from app.vendors.hailo import HailoAdapter
        from app.vendors.nxp import NxpAdapter
        from app.vendors.qaihub import QaiHubAdapter
        from app.vendors.qualcomm import QualcommAdapter

        expected_defaults = {
            "resize_strategy": "letterbox",
            "interpolation": "bilinear",
            "pad_value": 114,
            "pad_position": "center",
            "color_format": "rgb",
        }
        qaihub = QaiHubAdapter()
        self.assertFalse(
            any(f["key"].startswith("calibration.preprocessing.") for f in qaihub.config_fields)
        )

        for adapter_cls, base_cfg in (
            (HailoAdapter, {"hardware": {"hw_arch": "hailo10h"}}),
            (QualcommAdapter, {}),
            (NxpAdapter, {"target": {"soc": "imx95"}}),
            (DeepxAdapter, {"target": {"npu": "DX-M1"}}),
        ):
            adapter = adapter_cls()
            with self.subTest(vendor=adapter.slug):
                tpl = yaml.safe_load(adapter.config_template_path.read_text(encoding="utf-8"))
                self.assertEqual(tpl["calibration"]["preprocessing"], expected_defaults)

                fields_by_key = {f["key"]: f for f in adapter.config_fields}
                for suffix in expected_defaults:
                    self.assertIn(f"calibration.preprocessing.{suffix}", fields_by_key)
                self.assertEqual(
                    fields_by_key["calibration.preprocessing.pad_value"]["visible_when"],
                    ("calibration.preprocessing.resize_strategy", "letterbox"),
                )
                self.assertEqual(
                    fields_by_key["calibration.preprocessing.pad_position"]["visible_when"],
                    ("calibration.preprocessing.resize_strategy", "letterbox"),
                )

                self.assertIsNone(
                    adapter.config_error({**base_cfg, "calibration": {"preprocessing": expected_defaults}})
                )
                for bad_prep in (
                    "not_a_dict",
                    {"resize_strategy": "invalid"},
                    {"interpolation": "invalid"},
                    {"pad_value": -1},
                    {"pad_value": 256},
                    {"pad_value": True},
                    {"pad_position": "bottom_right"},
                    {"color_format": "rgba"},
                ):
                    err = adapter.config_error({**base_cfg, "calibration": {"preprocessing": bad_prep}})
                    self.assertIsNotNone(err, f"Expected validation error for {adapter.slug}: {bad_prep}")

        manifest = build_run_manifest(
            run_id="prep_run_1",
            vendor_slug="hailo",
            status="completed",
            effective_config={
                "model": {"path": "models/m.onnx"},
                "calibration": {
                    "directory": "calibration/",
                    "preprocessing": {
                        "resize_strategy": "center_crop",
                        "interpolation": "bicubic",
                        "pad_value": 0,
                        "pad_position": "top_left",
                        "color_format": "bgr",
                    },
                },
            },
            model_file=None,
            root=None,
            image_provenance={"image": "hailo-local:5.3", "image_id": None, "repo_digests": [], "labels": {}, "sdk_version": "5.3"},
            artifact_name="model.hef",
            artifact_paths=[],
            latency_ms=None,
            fps=None,
        )
        self.assertEqual(
            manifest["effective_config"]["calibration"]["preprocessing"]["resize_strategy"],
            "center_crop",
        )
        self.assertEqual(
            manifest["effective_config"]["calibration"]["preprocessing"]["color_format"],
            "bgr",
        )

    def test_build_preprocessing_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_dir = root / "does_not_exist"
            self.assertIsNone(build_preprocessing_preview(missing_dir, 16, 16))

            empty_dir = root / "empty"
            empty_dir.mkdir()
            self.assertIsNone(build_preprocessing_preview(empty_dir, 16, 16))

            imgs_dir = root / "images"
            imgs_dir.mkdir()
            # Image 0: red/blue 20x10 landscape
            raw0 = np.zeros((10, 20, 3), dtype=np.uint8)
            raw0[:, :10] = [200, 10, 20]
            raw0[:, 10:] = [30, 40, 220]
            Image.fromarray(raw0, mode="RGB").save(imgs_dir / "a_first.png")

            # Image 1: solid green 8x8 square
            raw1 = np.full((8, 8, 3), [10, 180, 20], dtype=np.uint8)
            Image.fromarray(raw1, mode="RGB").save(imgs_dir / "b_second.png")

            preview = build_preprocessing_preview(
                imgs_dir,
                target_h=16,
                target_w=16,
                preprocessing_cfg={
                    "resize_strategy": "letterbox",
                    "interpolation": "nearest",
                    "pad_value": 114,
                    "pad_position": "center",
                    "color_format": "bgr",
                },
                dtype="float32",
                sample_index=0,
            )
            self.assertIsNotNone(preview)
            assert preview is not None
            self.assertTrue(preview["original_data_uri"].startswith("data:image/png;base64,"))
            self.assertTrue(preview["preprocessed_data_uri"].startswith("data:image/png;base64,"))
            self.assertEqual(preview["total_images"], 2)
            self.assertEqual(preview["sample_index"], 0)
            self.assertEqual(preview["original_meta"]["filename"], "a_first.png")
            self.assertEqual(preview["original_meta"]["shape"], "10 x 20 x 3")
            self.assertEqual(preview["original_meta"]["dtype"], "uint8")
            self.assertEqual(preview["original_meta"]["value_range"], "10–220")
            self.assertEqual(preview["preprocessed_meta"]["shape"], "16 x 16 x 3")
            self.assertEqual(preview["preprocessed_meta"]["dtype"], "float32")
            self.assertEqual(preview["preprocessed_meta"]["color_format"], "bgr")
            self.assertEqual(preview["preprocessed_meta"]["value_range"], "10–220")
            self.assertEqual(preview["preprocessed_meta"]["tensor_dtype"], "float32")
            self.assertGreaterEqual(preview["preprocessed_meta"]["tensor_min"], 0.0)
            self.assertLessEqual(preview["preprocessed_meta"]["tensor_max"], 1.0)
            self.assertAlmostEqual(preview["preprocessed_meta"]["tensor_max"], 220.0 / 255.0, places=4)

            # Sample index wraps across multiple images
            wrapped = build_preprocessing_preview(
                imgs_dir,
                target_h=12,
                target_w=12,
                preprocessing_cfg={"resize_strategy": "stretch", "color_format": "rgb"},
                dtype="uint8",
                sample_index=3,
            )
            self.assertIsNotNone(wrapped)
            assert wrapped is not None
            self.assertEqual(wrapped["sample_index"], 1)
            self.assertEqual(wrapped["original_meta"]["filename"], "b_second.png")
            self.assertEqual(wrapped["preprocessed_meta"]["shape"], "12 x 12 x 3")
            self.assertEqual(wrapped["preprocessed_meta"]["dtype"], "uint8")
            self.assertEqual(wrapped["preprocessed_meta"]["tensor_dtype"], "uint8")
            self.assertEqual(wrapped["preprocessed_meta"]["tensor_min"], 10.0)
            self.assertEqual(wrapped["preprocessed_meta"]["tensor_max"], 180.0)

    def test_normalization_parity_across_host_preview_nxp_qualcomm_and_onnx(self):
        from app.vendors.nxp import NxpAdapter
        from vendor_containers.nxp.cmon.app.dataloader import create_representative_dataset
        from vendor_containers.onnx.cmon.app.sensitivity import load_calibration_samples

        # Verify NxpAdapter exposes and validates calibration.normalization
        nxp_adapter = NxpAdapter()
        nxp_keys = {f["key"] for f in nxp_adapter.config_fields}
        self.assertIn("calibration.normalization.preset", nxp_keys)
        self.assertIn("calibration.normalization.mean", nxp_keys)
        self.assertIn("calibration.normalization.std", nxp_keys)
        self.assertIsNotNone(
            nxp_adapter.config_error({"calibration": {"normalization": {"preset": "bad_preset"}}})
        )
        self.assertIsNone(
            nxp_adapter.config_error(
                {
                    "calibration": {
                        "normalization": {"preset": "custom", "mean": "10, 20, 30", "std": "2, 4, 5"}
                    }
                }
            )
        )

        # Asymmetric RGB image so channel order (rgb vs bgr) and asymmetric mean/std are strongly tested
        rgb_pixel = np.array([200, 100, 20], dtype=np.uint8)
        cases = [
            ("zero_one", {"preset": "zero_one"}, "rgb"),
            ("imagenet", {"preset": "imagenet"}, "rgb"),
            ("neg_one_one", {"preset": "neg_one_one"}, "rgb"),
            ("none", {"preset": "none"}, "rgb"),
            ("custom_comma_bgr", {"preset": "custom", "mean": "10, 20, 30", "std": "2, 4, 5"}, "bgr"),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs_dir = root / "images"
            imgs_dir.mkdir()
            img_path = imgs_dir / "sample.png"
            Image.fromarray(np.broadcast_to(rgb_pixel, (8, 8, 3)).copy(), mode="RGB").save(img_path)

            # Verify spec hash changes when normalization changes
            hashes = {
                name: compute_calibration_spec_hash(
                    [img_path],
                    target_h=8,
                    target_w=8,
                    dtype="float32",
                    fmt="individual_nchw_float",
                    max_samples=10,
                    seed=42,
                    layout="NCHW",
                    color_format=cfmt,
                    normalization=norm_cfg,
                )
                for name, norm_cfg, cfmt in cases
            }
            self.assertEqual(len(set(hashes.values())), len(cases))

            for name, norm_cfg, cfmt in cases:
                with self.subTest(case=name):
                    prep_cfg = {
                        "resize_strategy": "stretch",
                        "interpolation": "nearest",
                        "pad_value": 114,
                        "pad_position": "center",
                        "color_format": cfmt,
                    }

                    # Expected (H, W, 3) float32 values
                    raw_arr = np.broadcast_to(
                        rgb_pixel[::-1] if cfmt == "bgr" else rgb_pixel,
                        (8, 8, 3),
                    ).astype(np.float32)
                    if norm_cfg["preset"] == "zero_one":
                        expected_hwc = raw_arr / 255.0
                    elif norm_cfg["preset"] == "imagenet":
                        mean = [123.675, 116.28, 103.53]
                        std = [58.395, 57.12, 57.375]
                        expected_hwc = (raw_arr - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
                    elif norm_cfg["preset"] == "neg_one_one":
                        expected_hwc = (raw_arr - 127.5) / 127.5
                    elif norm_cfg["preset"] == "none":
                        expected_hwc = raw_arr
                    else:  # custom_comma_bgr: mean=[10,20,30], std=[2,4,5] in RGB -> [30,20,10], [5,4,2] in BGR
                        expected_hwc = (raw_arr - np.array([30.0, 20.0, 10.0], dtype=np.float32)) / np.array(
                            [5.0, 4.0, 2.0], dtype=np.float32
                        )
                    expected_nchw = np.transpose(expected_hwc, (2, 0, 1))[None].astype(np.float32)
                    expected_nhwc = expected_hwc[None].astype(np.float32)

                    # 1. Host .npy generation
                    host_cal = root / f"host_{name}"
                    generate_calibration_dataset(
                        images_dir=imgs_dir,
                        output_dir=host_cal,
                        target_h=8,
                        target_w=8,
                        dtype="float32",
                        fmt="individual_nchw_float",
                        layout="NCHW",
                        resize_strategy="stretch",
                        interpolation="nearest",
                        color_format=cfmt,
                        normalization=norm_cfg,
                    )
                    host_npy = np.load(host_cal / "00000.npy")
                    np.testing.assert_allclose(host_npy, expected_nchw, rtol=1e-5, atol=1e-5)

                    # 2. Preview metadata reports normalized tensor min/max separately from uint8 display
                    preview = build_preprocessing_preview(
                        imgs_dir,
                        target_h=8,
                        target_w=8,
                        preprocessing_cfg=prep_cfg,
                        dtype="float32",
                        normalization_cfg=norm_cfg,
                    )
                    self.assertIsNotNone(preview)
                    assert preview is not None
                    pmeta = preview["preprocessed_meta"]
                    self.assertEqual(pmeta["value_range"], "20–200")
                    self.assertEqual(pmeta["tensor_dtype"], "float32")
                    self.assertEqual(pmeta["normalization_preset"], norm_cfg["preset"])
                    self.assertAlmostEqual(pmeta["tensor_min"], float(expected_hwc.min()), places=4)
                    self.assertAlmostEqual(pmeta["tensor_max"], float(expected_hwc.max()), places=4)

                    # 3. NXP dataloader raw-image fallback
                    nxp_cal = root / f"nxp_{name}"
                    nxp_imgs = nxp_cal / "images"
                    nxp_imgs.mkdir(parents=True)
                    Image.fromarray(np.broadcast_to(rgb_pixel, (8, 8, 3)).copy(), mode="RGB").save(
                        nxp_imgs / "sample.png"
                    )
                    nxp_samples = list(
                        create_representative_dataset(
                            {
                                "calibration": {
                                    "directory": str(nxp_cal),
                                    "input_shape": [1, 8, 8, 3],
                                    "preprocessing": prep_cfg,
                                    "normalization": norm_cfg,
                                }
                            }
                        )()
                    )
                    self.assertEqual(len(nxp_samples), 1)
                    np.testing.assert_allclose(nxp_samples[0][0], expected_nhwc, rtol=1e-5, atol=1e-5)

                    # 4a. Qualcomm 2raw.py consuming host-normalized .npy
                    qcom_out_npy = root / f"qcom_npy_{name}"
                    qcom_cfg_npy = root / f"qcom_npy_{name}.yaml"
                    qcom_cfg_npy.write_text(
                        yaml.safe_dump(
                            {
                                "calibration": {
                                    "directory": str(host_cal),
                                    "input_shape": [1, 3, 8, 8],
                                    "dtype": "float32",
                                    "preprocessing": prep_cfg,
                                    "normalization": norm_cfg,
                                },
                                "output": {"directory": str(qcom_out_npy)},
                            }
                        )
                    )
                    res_npy = subprocess.run(
                        [sys.executable, str(SCRIPT), "--config", str(qcom_cfg_npy)],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(res_npy.returncode, 0, res_npy.stderr)
                    raw_arr_npy = np.fromfile(
                        qcom_out_npy / "calibration_raw" / "00000.raw", dtype=np.float32
                    ).reshape(1, 3, 8, 8)
                    np.testing.assert_allclose(raw_arr_npy, expected_nchw, rtol=1e-5, atol=1e-5)

                    # 4b. Qualcomm 2raw.py standalone from raw images without .npy
                    qcom_out_raw = root / f"qcom_raw_{name}"
                    qcom_cfg_raw = root / f"qcom_raw_{name}.yaml"
                    qcom_cfg_raw.write_text(
                        yaml.safe_dump(
                            {
                                "calibration": {
                                    "directory": str(nxp_cal),
                                    "input_shape": [1, 3, 8, 8],
                                    "dtype": "float32",
                                    "preprocessing": prep_cfg,
                                    "normalization": norm_cfg,
                                },
                                "output": {"directory": str(qcom_out_raw)},
                            }
                        )
                    )
                    res_raw = subprocess.run(
                        [sys.executable, str(SCRIPT), "--config", str(qcom_cfg_raw)],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(res_raw.returncode, 0, res_raw.stderr)
                    raw_arr_standalone = np.fromfile(
                        qcom_out_raw / "calibration_raw" / "00000.raw", dtype=np.float32
                    ).reshape(1, 3, 8, 8)
                    np.testing.assert_allclose(raw_arr_standalone, expected_nchw, rtol=1e-5, atol=1e-5)

                    # 5a. ONNX sensitivity.py consuming host-normalized .npy (no double normalization)
                    onnx_samples = load_calibration_samples(
                        host_cal,
                        target_shape=(1, 3, 8, 8),
                        target_dtype=np.float32,
                        data_count=1,
                        norm_cfg=norm_cfg,
                        color_format=cfmt,
                    )
                    np.testing.assert_allclose(onnx_samples[0], expected_nchw, rtol=1e-5, atol=1e-5)

                    # 5b. ONNX sensitivity.py consuming uint8 stacked data.npy (e.g. Hailo)
                    uint8_cal = root / f"uint8_{name}"
                    generate_calibration_dataset(
                        images_dir=imgs_dir,
                        output_dir=uint8_cal,
                        target_h=8,
                        target_w=8,
                        dtype="uint8",
                        fmt="stacked_nhwc_uint8",
                        layout="NHWC",
                        resize_strategy="stretch",
                        interpolation="nearest",
                        color_format=cfmt,
                        normalization=norm_cfg,
                    )
                    onnx_u8_samples = load_calibration_samples(
                        uint8_cal,
                        target_shape=(1, 3, 8, 8),
                        target_dtype=np.float32,
                        data_count=1,
                        norm_cfg=norm_cfg,
                        color_format=cfmt,
                    )
                    np.testing.assert_allclose(onnx_u8_samples[0], expected_nchw, rtol=1e-5, atol=1e-5)

    def test_nxp_calibration_num_samples_validation_and_real_vs_synthetic(self):
        from app.core.calibration_pipeline import DEFAULT_SYNTHETIC_SAMPLES
        from app.vendors.nxp import NxpAdapter
        from vendor_containers.nxp.cmon.app.dataloader import create_representative_dataset

        adapter = NxpAdapter()
        fields_by_key = {f["key"]: f for f in adapter.config_fields}
        self.assertIn("calibration.num_samples", fields_by_key)
        self.assertEqual(fields_by_key["calibration.num_samples"]["default"], 100)
        self.assertTrue(fields_by_key["calibration.num_samples"]["advanced"])

        # Validation: reject 0, -1, 3.7, True, > 1024; accept 256
        for bad in (0, -1, 3.7, True, 1025, "3.7"):
            with self.subTest(bad=bad):
                self.assertIsNotNone(adapter.config_error({"calibration": {"num_samples": bad}}))
        self.assertIsNone(adapter.config_error({"calibration": {"num_samples": 256}}))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            class LocalNxp(NxpAdapter):
                @property
                def cmon_dir(self):
                    return root

            local_nxp = LocalNxp()
            cal_dir = root / "calibration"
            imgs_dir = cal_dir / "images"
            imgs_dir.mkdir(parents=True)
            img = Image.new("RGB", (8, 8), (120, 120, 120))
            for idx in range(120):
                img.save(imgs_dir / f"im_{idx:03d}.png")

            cfg = {
                "calibration": {
                    "directory": "calibration/",
                    "input_shape": [1, 3, 8, 8],
                    "dtype": "float32",
                    "num_samples": 120,
                }
            }
            # Host prepare_calibration honors num_samples > 100
            prepared_count = local_nxp.prepare_calibration(cfg, dest_dir=cal_dir)
            self.assertEqual(prepared_count, 120)
            self.assertEqual(len(list(cal_dir.glob("*.npy"))), 120)

            # Worker dataloader honors num_samples > 100 for .npy and raw images
            dl_samples = list(create_representative_dataset({**cfg, "calibration": {**cfg["calibration"], "directory": str(cal_dir)}})())
            self.assertEqual(len(dl_samples), 120)

            # Raw image fallback in dataloader also honors num_samples > 100
            raw_only_cal = root / "raw_only_cal"
            raw_only_imgs = raw_only_cal / "images"
            raw_only_imgs.mkdir(parents=True)
            for idx in range(110):
                img.save(raw_only_imgs / f"r_{idx:03d}.png")
            dl_raw_samples = list(
                create_representative_dataset(
                    {
                        "calibration": {
                            "directory": str(raw_only_cal),
                            "input_shape": [1, 3, 8, 8],
                            "num_samples": 110,
                        }
                    }
                )()
            )
            self.assertEqual(len(dl_raw_samples), 110)

            # Synthetic fallback remains at DEFAULT_SYNTHETIC_SAMPLES regardless of num_samples
            synth_cal = root / "synth_cal"
            synth_count = local_nxp.prepare_synthetic_calibration(
                cfg,
                dest_dir=synth_cal,
                inputs=[{"name": "images", "shape": [1, 3, 8, 8], "dtype": "float32"}],
            )
            self.assertEqual(synth_count, DEFAULT_SYNTHETIC_SAMPLES)
            self.assertEqual(len(list(synth_cal.glob("*.npy"))), DEFAULT_SYNTHETIC_SAMPLES)

    def test_nxp_dataloader_narrow_and_ambiguous_nchw_layouts(self):
        from app.vendors.nxp import NxpAdapter
        from vendor_containers.nxp.cmon.app.dataloader import create_representative_dataset

        adapter = NxpAdapter()
        synced = adapter.sync_config_with_inputs(
            {"calibration": {}},
            "models/narrow.onnx",
            [{"name": "images", "shape": [1, 3, 8, 3], "dtype": "float32"}],
        )
        self.assertEqual(synced["calibration"]["layout"], "NCHW")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. [1, 3, 8, 3] NCHW .npy -> yields (1, 8, 3, 3) NHWC with exact element parity
            cal_narrow = root / "cal_narrow"
            cal_narrow.mkdir()
            nchw_narrow = np.arange(1 * 3 * 8 * 3, dtype=np.float32).reshape(1, 3, 8, 3)
            np.save(cal_narrow / "00000.npy", nchw_narrow)
            (cal_narrow / CALIBRATION_SPEC_FILENAME).write_text(
                json.dumps({"source": "uploaded", "layout": "NCHW"}), encoding="utf-8"
            )
            samples_narrow = list(
                create_representative_dataset(
                    {"calibration": {"directory": str(cal_narrow), "input_shape": [1, 3, 8, 3]}}
                )()
            )
            self.assertEqual(len(samples_narrow), 1)
            self.assertEqual(samples_narrow[0][0].shape, (1, 8, 3, 3))
            np.testing.assert_allclose(samples_narrow[0][0], np.transpose(nchw_narrow, (0, 2, 3, 1)))

            # 2. [1, 3, 3, 3] NCHW .npy with distinct per-channel values (1.0, 2.0, 3.0)
            cal_ambig = root / "cal_ambig"
            cal_ambig.mkdir()
            nchw_ambig = np.zeros((1, 3, 3, 3), dtype=np.float32)
            nchw_ambig[:, 0, :, :] = 1.0
            nchw_ambig[:, 1, :, :] = 2.0
            nchw_ambig[:, 2, :, :] = 3.0
            np.save(cal_ambig / "00000.npy", nchw_ambig)
            (cal_ambig / CALIBRATION_SPEC_FILENAME).write_text(
                json.dumps({"source": "uploaded", "layout": "NCHW"}), encoding="utf-8"
            )
            samples_ambig = list(
                create_representative_dataset(
                    {"calibration": {"directory": str(cal_ambig), "input_shape": [1, 3, 3, 3]}}
                )()
            )
            self.assertEqual(samples_ambig[0][0].shape, (1, 3, 3, 3))
            np.testing.assert_allclose(samples_ambig[0][0][..., 0], 1.0)
            np.testing.assert_allclose(samples_ambig[0][0][..., 1], 2.0)
            np.testing.assert_allclose(samples_ambig[0][0][..., 2], 3.0)

            # 3. [1, 8, 3, 3] NHWC .npy -> yields (1, 8, 3, 3) unchanged
            cal_nhwc = root / "cal_nhwc"
            cal_nhwc.mkdir()
            nhwc_narrow = np.arange(1 * 8 * 3 * 3, dtype=np.float32).reshape(1, 8, 3, 3)
            np.save(cal_nhwc / "00000.npy", nhwc_narrow)
            (cal_nhwc / CALIBRATION_SPEC_FILENAME).write_text(
                json.dumps({"source": "uploaded", "layout": "NHWC"}), encoding="utf-8"
            )
            samples_nhwc = list(
                create_representative_dataset(
                    {"calibration": {"directory": str(cal_nhwc), "input_shape": [1, 8, 3, 3]}}
                )()
            )
            self.assertEqual(samples_nhwc[0][0].shape, (1, 8, 3, 3))
            np.testing.assert_allclose(samples_nhwc[0][0], nhwc_narrow)

    def test_nxp_raw_image_fallback_matches_host_preprocessing_exactly(self):
        from vendor_containers.nxp.cmon.app.dataloader import create_representative_dataset

        # Asymmetric non-square RGB image (24x12) with distinct quadrants
        asym = np.zeros((12, 24, 3), dtype=np.uint8)
        asym[:6, :12] = [210, 40, 15]
        asym[:6, 12:] = [20, 190, 50]
        asym[6:, :12] = [30, 60, 220]
        asym[6:, 12:] = [180, 170, 30]

        cases = [
            {"resize_strategy": "stretch", "color_format": "bgr", "interpolation": "bilinear", "pad_value": 114, "pad_position": "center"},
            {"resize_strategy": "center_crop", "color_format": "rgb", "interpolation": "bilinear", "pad_value": 114, "pad_position": "center"},
            {"resize_strategy": "letterbox", "color_format": "rgb", "interpolation": "bilinear", "pad_value": 0, "pad_position": "top_left"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs_dir = root / "imgs"
            imgs_dir.mkdir()
            Image.fromarray(asym, mode="RGB").save(imgs_dir / "asym.png")

            for idx, prep in enumerate(cases):
                with self.subTest(case=prep):
                    host_cal = root / f"host_{idx}"
                    generate_calibration_dataset(
                        images_dir=imgs_dir,
                        output_dir=host_cal,
                        target_h=10,
                        target_w=16,
                        dtype="float32",
                        fmt="individual_nhwc_float",
                        layout="NHWC",
                        **prep,
                    )
                    host_tensor = np.load(host_cal / "00000.npy")

                    dl_cal = root / f"dl_{idx}"
                    dl_imgs = dl_cal / "images"
                    dl_imgs.mkdir(parents=True)
                    Image.fromarray(asym, mode="RGB").save(dl_imgs / "asym.png")
                    dl_samples = list(
                        create_representative_dataset(
                            {
                                "calibration": {
                                    "directory": str(dl_cal),
                                    "input_shape": [1, 10, 16, 3],
                                    "preprocessing": prep,
                                }
                            }
                        )()
                    )
                    self.assertEqual(len(dl_samples), 1)
                    np.testing.assert_allclose(dl_samples[0][0], host_tensor, rtol=1e-6, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
