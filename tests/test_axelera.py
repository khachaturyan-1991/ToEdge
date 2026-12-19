"""Unit tests for Axelera Metis (Voyager SDK) adapter and conversion worker (no SDK or hardware required)."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import onnx
from onnx import TensorProto, helper
from PIL import Image

from app.core.image_builder import is_supported_sdk_version
from app.services import sdks
from app.services.workspace import Workspace, apply_field_change
from app.vendors import AxeleraAdapter, get_vendor_adapter, get_vendor_adapters
from vendor_containers.axelera.cmon.app import convert as axelera_convert


def _write_onnx(path: Path, shape: list[int | str] = [1, 3, 16, 16], input_name: str = "images") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    inp = helper.make_tensor_value_info(input_name, TensorProto.FLOAT, list(shape))
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, list(shape))
    node = helper.make_node("Identity", [input_name], ["output"])
    graph = helper.make_graph([node], "axelera_test_graph", [inp], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.save(model, str(path))


class AxeleraAdapterTests(unittest.TestCase):
    def test_registration_sdk_wiring_and_adapter_contract(self):
        adapter = get_vendor_adapter("axelera")
        self.assertIsInstance(adapter, AxeleraAdapter)
        self.assertIn("axelera", get_vendor_adapters())
        assert adapter is not None
        self.assertEqual(adapter.slug, "axelera")
        self.assertEqual(adapter.card_title, "Axelera")
        self.assertEqual(adapter.name, "Axelera Metis (Voyager SDK)")
        self.assertTrue(adapter.config_template_path.is_file())
        self.assertTrue(is_supported_sdk_version("axelera", "1.9.0"))

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AXELERA_IMAGE", None)
            self.assertEqual(adapter.docker_image(), "axelera-local:1.9.0")
        with patch.dict(os.environ, {"AXELERA_IMAGE": "axelera-custom:2.0"}):
            self.assertEqual(adapter.docker_image(), "axelera-custom:2.0")

        self.assertEqual(
            adapter.docker_command(Path("/workspace/cmon/output/.jobs/run1/config.yaml")),
            ["python3", "/workspace/cmon/app/convert.py", "--config", "/workspace/cmon/output/.jobs/run1/config.yaml"],
        )

        primary, companion = adapter.artifact_candidates(Path("/tmp/out"), "yolov8n", {})
        self.assertEqual(primary, [Path("/tmp/out/yolov8n.axm")])
        self.assertEqual(companion, [Path("/tmp/out/compiler_config_final.toml")])
        self.assertEqual(adapter.format_artifact_name("yolov8n", []), "yolov8n.axm")

        targets = sdks.sdk_targets()
        self.assertIn("axelera", targets)
        tag, build_args = sdks.build_target_tag(targets["axelera"])
        self.assertEqual(tag, adapter.docker_image())
        self.assertEqual(build_args, {"AXELERA_SDK_VERSION": "1.9.0"})

    def test_target_fields_advanced_and_cores_on_change_updates(self):
        adapter = AxeleraAdapter()
        fields_by_key = {f["key"]: f for f in adapter.config_fields}

        cores_field = fields_by_key["target.aipu_cores_used"]
        res_field = fields_by_key["target.resources_used"]

        self.assertEqual(cores_field["section"], "Target")
        self.assertFalse(cores_field["advanced"])
        self.assertTrue(callable(cores_field.get("on_change_updates")))

        self.assertEqual(res_field["section"], "Target")
        self.assertTrue(res_field["advanced"])
        self.assertIn("total Metis device memory/resources", res_field["help"])
        self.assertNotIn("per-core", res_field["help"])

        expected_map = {1: 0.25, 2: 0.5, 3: 0.75, 4: 1.0}
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.yaml"
            ws = Workspace(
                adapter=adapter,
                config={"target": {"aipu_cores_used": 1, "resources_used": 0.25}},
                config_path=str(cfg_path),
                docker_version="1.9.0",
                version_options=["1.9.0"],
                installed_versions=["1.9.0"],
            )
            for cores, expected_res in expected_map.items():
                changes = apply_field_change(ws, "target.aipu_cores_used", cores)
                self.assertEqual(changes["target.aipu_cores_used"], cores)
                self.assertEqual(changes["target.resources_used"], expected_res)
                self.assertEqual(ws.config["target"]["aipu_cores_used"], cores)
                self.assertEqual(ws.config["target"]["resources_used"], expected_res)

    def test_validate_config_and_summarize_settings(self):
        adapter = AxeleraAdapter()
        valid_cfg = {
            "model": {
                "path": "models/u/net.onnx",
                "inputs": [{"name": "images", "shape": [1, 3, 64, 64], "dtype": "float32"}],
            },
            "target": {"aipu_cores_used": 2, "resources_used": 0.5},
            "calibration": {
                "directory": "calibration/",
                "num_samples": 16,
                "normalization": {"preset": "imagenet"},
            },
            "output": {"directory": "output/", "name": "net"},
        }
        self.assertIsNone(adapter.validate_config(valid_cfg))
        self.assertEqual(adapter.summarize_settings(valid_cfg), "Metis (2 cores, 0.5 res) · INT8")
        self.assertEqual(adapter.summarize_settings({}), "Metis (1 core, 0.25 res) · INT8")

        # Invalid cores / resources / normalization / input shapes
        self.assertIsNotNone(adapter.validate_config({**valid_cfg, "target": {"aipu_cores_used": 8, "resources_used": 0.25}}))
        self.assertIsNotNone(adapter.validate_config({**valid_cfg, "target": {"aipu_cores_used": 1, "resources_used": 0.0}}))
        self.assertIsNotNone(adapter.validate_config({**valid_cfg, "target": {"aipu_cores_used": 1, "resources_used": 1.5}}))
        self.assertIsNotNone(adapter.validate_config({**valid_cfg, "target": {"aipu_cores_used": 1, "resources_used": 0.30}}))
        for valid_res in (0.25, 0.5, 0.75, 1.0):
            self.assertIsNone(adapter.config_error({**valid_cfg, "target": {"aipu_cores_used": 1, "resources_used": valid_res}}))
        for bad_num in (3.7, "3.7", True, 0, -2):
            self.assertIsNotNone(adapter.config_error({**valid_cfg, "calibration": {"num_samples": bad_num}}))
        self.assertIsNone(adapter.config_error({**valid_cfg, "calibration": {"num_samples": 64}}))
        self.assertIsNotNone(
            adapter.validate_config(
                {**valid_cfg, "calibration": {"normalization": {"preset": "custom", "mean": [0, 0, 0], "std": [0, 1, 1]}}}
            )
        )
        self.assertIsNotNone(
            adapter.validate_config(
                {
                    **valid_cfg,
                    "model": {
                        "path": "models/u/net.onnx",
                        "inputs": [{"name": "x", "shape": [1, 128], "dtype": "float32"}],
                    },
                }
            )
        )


class AxeleraWorkerConvertTests(unittest.TestCase):
    def test_path_resolution_and_calibration_loading_with_synthetic_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)
            with patch.object(axelera_convert, "CMON_ROOT", cmon):
                self.assertEqual(axelera_convert.resolve_path("/workspace/cmon/models/m.onnx"), cmon / "models" / "m.onnx")
                self.assertEqual(axelera_convert.resolve_path("/cmon/output/runs/1"), cmon / "output" / "runs" / "1")
                self.assertEqual(axelera_convert.resolve_path("calibration/"), cmon / "calibration")

                # 1. Fallback to synthetic batches when calibration dir is empty
                batches_synth, src_synth = axelera_convert.load_calibration_batches(
                    cmon / "calibration",
                    height=16,
                    width=16,
                    layout="NCHW",
                    num_samples=4,
                    prep_cfg=None,
                    norm_cfg={"preset": "zero_one"},
                )
                self.assertEqual(src_synth, "synthetic")
                self.assertEqual(len(batches_synth), 4)
                self.assertEqual(batches_synth[0].shape, (1, 3, 16, 16))
                self.assertEqual(batches_synth[0].dtype, np.float32)
                self.assertGreaterEqual(float(batches_synth[0].min()), 0.0)
                self.assertLessEqual(float(batches_synth[0].max()), 1.0)

                # 2. Load from raw images with ImageNet normalization
                img_dir = cmon / "calibration" / "images"
                img_dir.mkdir(parents=True)
                for idx in range(3):
                    Image.new("RGB", (24, 12), (255, 128, 0)).save(img_dir / f"im_{idx}.png")
                batches_img, src_img = axelera_convert.load_calibration_batches(
                    cmon / "calibration",
                    height=16,
                    width=16,
                    layout="NCHW",
                    num_samples=2,
                    prep_cfg={"resize_strategy": "letterbox", "pad_value": 114},
                    norm_cfg={"preset": "imagenet"},
                )
                self.assertEqual(src_img, "images")
                self.assertEqual(len(batches_img), 2)
                self.assertEqual(batches_img[0].shape, (1, 3, 16, 16))
                self.assertEqual(batches_img[0].dtype, np.float32)

    def test_compile_flow_relative_output_dir_and_axm_staging(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)
            model_file = cmon / "models" / "u1" / "detector.onnx"
            _write_onnx(model_file, ["batch", 3, 16, 16])
            orig_bytes = model_file.read_bytes()

            with patch.object(axelera_convert, "CMON_ROOT", cmon):
                # Case A: compiler writes <out_name>.axm in parent of relative output_dir (`.`)
                # and compiler_config_final.toml inside relative output_dir.
                observed_calls: list[dict] = []
                fake_compiler_a = MagicMock()
                fake_compiler_a.CompilerConfig.side_effect = lambda **kw: kw
                fake_compiler_a.quantize.return_value = "quantized_obj"

                def _compile_parent(*, model, config, output_dir):
                    out_arg = str(output_dir)
                    self.assertFalse(Path(out_arg).is_absolute(), f"output_dir must be relative, got {out_arg}")
                    self.assertTrue(out_arg.startswith("axelera_compile_"))
                    observed_calls.append({"model": model, "config": config, "output_dir": out_arg})
                    # Write .axm in parent of output_dir (current working directory `.`)
                    (Path(".") / f"{config['model_name']}.axm").write_bytes(b"AXM-PARENT-BINARY")
                    (Path(out_arg) / "compiler_config_final.toml").write_text("cores = 2\n", encoding="utf-8")

                fake_compiler_a.compile.side_effect = _compile_parent

                cfg_a = {
                    "model": {"path": "models/u1/detector.onnx"},
                    "target": {"aipu_cores_used": 2, "resources_used": 0.5},
                    "calibration": {"directory": "calibration/", "num_samples": 3},
                    "output": {"directory": "output/run_a", "name": "metis_det"},
                }
                axm_a = axelera_convert.run_axelera_compile(cfg_a, compiler_mod=fake_compiler_a)
                self.assertEqual(axm_a, cmon / "output" / "run_a" / "metis_det.axm")
                self.assertEqual(axm_a.read_bytes(), b"AXM-PARENT-BINARY")
                self.assertTrue((cmon / "output" / "run_a" / "compiler_config_final.toml").is_file())
                self.assertEqual(len(observed_calls), 1)
                self.assertTrue(observed_calls[0]["config"]["output_axm_format"])
                self.assertEqual(observed_calls[0]["config"]["aipu_cores_used"], 2)
                self.assertEqual(observed_calls[0]["config"]["resources_used"], 0.5)
                # Original uploaded ONNX was not overwritten when pinning dynamic batch
                self.assertEqual(model_file.read_bytes(), orig_bytes)

                # Case B: compiler writes <stem>.axm INSIDE relative output_dir
                fake_compiler_b = MagicMock()
                fake_compiler_b.CompilerConfig.side_effect = lambda **kw: kw
                fake_compiler_b.quantize.return_value = "quantized_obj_b"

                def _compile_inside(*, model, config, output_dir):
                    out_p = Path(output_dir)
                    self.assertFalse(out_p.is_absolute())
                    nested = out_p / "artifacts"
                    nested.mkdir(parents=True, exist_ok=True)
                    (nested / "detector.axm").write_bytes(b"AXM-INSIDE-BINARY")

                fake_compiler_b.compile.side_effect = _compile_inside

                cfg_b = {
                    "model": {"path": "models/u1/detector.onnx"},
                    "target": {"aipu_cores_used": 1, "resources_used": 0.25},
                    "calibration": {"directory": "calibration/", "num_samples": 2},
                    "output": {"directory": "output/run_b", "name": "custom_axm"},
                }
                axm_b = axelera_convert.run_axelera_compile(cfg_b, compiler_mod=fake_compiler_b)
                self.assertEqual(axm_b, cmon / "output" / "run_b" / "custom_axm.axm")
                self.assertEqual(axm_b.read_bytes(), b"AXM-INSIDE-BINARY")

    def test_pin_dynamic_batch_preserves_non_batch_output_symbols(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir()

            def _make_model(path: Path, in_shape: list, out_shape: list) -> None:
                inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, in_shape)
                out = helper.make_tensor_value_info("detections", TensorProto.FLOAT, out_shape)
                node = helper.make_node("Identity", ["images"], ["detections"])
                onnx.save(helper.make_model(helper.make_graph([node], "g", [inp], [out])), str(path))

            # 1. Static input [1, 3, 224, 224] with dynamic output [num_detections, 6] -> unchanged
            m1 = root / "static_in.onnx"
            _make_model(m1, [1, 3, 224, 224], ["num_detections", 6])
            pinned1 = axelera_convert._pin_dynamic_batch_if_needed(m1, out_dir, "images", [1, 3, 224, 224])
            self.assertEqual(pinned1, m1)
            loaded1 = onnx.load(str(pinned1), load_external_data=False)
            self.assertEqual(loaded1.graph.output[0].type.tensor_type.shape.dim[0].dim_param, "num_detections")

            # 2. Dynamic batch input [batch, 3, 224, 224] with output [batch, 1000] -> both pinned to 1
            m2 = root / "dyn_batch.onnx"
            _make_model(m2, ["batch", 3, 224, 224], ["batch", 1000])
            pinned2 = axelera_convert._pin_dynamic_batch_if_needed(m2, out_dir, "images", [1, 3, 224, 224])
            self.assertNotEqual(pinned2, m2)
            loaded2 = onnx.load(str(pinned2), load_external_data=False)
            self.assertEqual(loaded2.graph.input[0].type.tensor_type.shape.dim[0].dim_value, 1)
            self.assertEqual(loaded2.graph.output[0].type.tensor_type.shape.dim[0].dim_value, 1)

            # 3. Dynamic batch input [batch, 3, 224, 224] with [num_detections, 6] -> input pinned, num_detections preserved
            m3 = root / "dyn_in_det_out.onnx"
            _make_model(m3, ["batch", 3, 224, 224], ["num_detections", 6])
            pinned3 = axelera_convert._pin_dynamic_batch_if_needed(m3, out_dir, "images", [1, 3, 224, 224])
            self.assertNotEqual(pinned3, m3)
            loaded3 = onnx.load(str(pinned3), load_external_data=False)
            self.assertEqual(loaded3.graph.input[0].type.tensor_type.shape.dim[0].dim_value, 1)
            self.assertEqual(loaded3.graph.output[0].type.tensor_type.shape.dim[0].dim_param, "num_detections")

    def test_bgr_mean_std_reordering_and_none_normalization_parity_with_onnx(self):
        from app.core.calibration_pipeline import generate_calibration_dataset
        from app.core.normalization import apply_normalization
        from vendor_containers.onnx.cmon.app.sensitivity import load_calibration_samples

        # 1. Asymmetric mean=[10, 20, 30], std=[1, 2, 3] with color_format="bgr"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cal_dir = root / "cal"
            imgs_dir = cal_dir / "images"
            imgs_dir.mkdir(parents=True)
            # Pixel RGB=(100, 120, 150) -> BGR=(150, 120, 100)
            rgb = np.full((8, 8, 3), [100, 120, 150], dtype=np.uint8)
            Image.fromarray(rgb, mode="RGB").save(imgs_dir / "p.png")

            norm_cfg = {"preset": "custom", "mean": "10, 20, 30", "std": "1, 2, 3"}
            prep_cfg = {"resize_strategy": "stretch", "interpolation": "nearest", "color_format": "bgr"}
            batches, src = axelera_convert.load_calibration_batches(
                cal_dir,
                height=8,
                width=8,
                layout="NCHW",
                num_samples=1,
                prep_cfg=prep_cfg,
                norm_cfg=norm_cfg,
            )
            self.assertEqual(src, "images")
            # BGR channels: B=(150-30)/3=40, G=(120-20)/2=50, R=(100-10)/1=90
            np.testing.assert_allclose(batches[0][0, 0], 40.0)
            np.testing.assert_allclose(batches[0][0, 1], 50.0)
            np.testing.assert_allclose(batches[0][0, 2], 90.0)

            host_norm = apply_normalization(rgb[..., ::-1], norm_cfg, color_format="bgr")
            np.testing.assert_allclose(np.transpose(batches[0][0], (1, 2, 0)), host_norm)

            # 2. ONNX sensitivity analytics with preset="none" receives [0, 255] matching Axelera
            host_none_dir = root / "host_none"
            generate_calibration_dataset(
                images_dir=imgs_dir,
                output_dir=host_none_dir,
                target_h=8,
                target_w=8,
                dtype="float32",
                fmt="individual_nchw_float",
                layout="NCHW",
                resize_strategy="stretch",
                interpolation="nearest",
                color_format="rgb",
                normalization={"preset": "none"},
            )
            ax_none, _ = axelera_convert.load_calibration_batches(
                cal_dir,
                height=8,
                width=8,
                layout="NCHW",
                num_samples=1,
                prep_cfg={"resize_strategy": "stretch", "interpolation": "nearest", "color_format": "rgb"},
                norm_cfg={"preset": "none"},
            )
            onnx_none = load_calibration_samples(
                host_none_dir,
                target_shape=(1, 3, 8, 8),
                target_dtype=np.float32,
                data_count=1,
                norm_cfg={"preset": "none"},
            )
            np.testing.assert_allclose(onnx_none[0], ax_none[0])
            self.assertAlmostEqual(float(onnx_none[0].max()), 150.0)

    def test_npy_fallback_uses_calibration_spec_layout_and_avoids_double_scaling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. [1, 3, 8, 3] NCHW .npy with pre-scaled [0, 1] values -> not double-divided by 255.0
            cal_narrow = root / "cal_narrow"
            cal_narrow.mkdir()
            t_narrow = np.full((1, 3, 8, 3), 0.5, dtype=np.float32)
            t_narrow[:, 1, :, :] = 0.25
            t_narrow[:, 2, :, :] = 0.75
            np.save(cal_narrow / "00000.npy", t_narrow)
            (cal_narrow / ".calibration_spec.json").write_text(
                '{"source": "uploaded", "layout": "NCHW", "normalization": {"preset": "zero_one"}}',
                encoding="utf-8",
            )
            batches_n, src_n = axelera_convert.load_calibration_batches(
                cal_narrow,
                height=8,
                width=3,
                layout="NCHW",
                num_samples=1,
                prep_cfg=None,
                norm_cfg={"preset": "zero_one"},
            )
            self.assertEqual(src_n, "npy")
            self.assertEqual(batches_n[0].shape, (1, 3, 8, 3))
            np.testing.assert_allclose(batches_n[0], t_narrow)

            # 2. [1, 3, 3, 3] NCHW .npy transposed accurately to NHWC when target layout is NHWC
            cal_ambig = root / "cal_ambig"
            cal_ambig.mkdir()
            t_ambig = np.zeros((1, 3, 3, 3), dtype=np.float32)
            t_ambig[:, 0, :, :] = 0.1
            t_ambig[:, 1, :, :] = 0.2
            t_ambig[:, 2, :, :] = 0.3
            np.save(cal_ambig / "00000.npy", t_ambig)
            (cal_ambig / ".calibration_spec.json").write_text(
                '{"source": "uploaded", "layout": "NCHW", "normalization": {"preset": "zero_one"}}',
                encoding="utf-8",
            )
            batches_a, _ = axelera_convert.load_calibration_batches(
                cal_ambig,
                height=3,
                width=3,
                layout="NHWC",
                num_samples=1,
                prep_cfg=None,
                norm_cfg={"preset": "zero_one"},
            )
            self.assertEqual(batches_a[0].shape, (1, 3, 3, 3))
            np.testing.assert_allclose(batches_a[0][..., 0], 0.1)
            np.testing.assert_allclose(batches_a[0][..., 1], 0.2)
            np.testing.assert_allclose(batches_a[0][..., 2], 0.3)

    def test_stale_axm_not_returned_and_unsupported_compiler_config_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)
            model_file = cmon / "models" / "m.onnx"
            _write_onnx(model_file, [1, 3, 16, 16])

            # 1. CompilerConfig missing aipu_cores_used / resources_used fails loudly
            class BadCompilerConfig:
                def __init__(self, model_name: str, output_axm_format: bool = True):
                    self.model_name = model_name
                    self.output_axm_format = output_axm_format

            with self.assertRaises(ValueError) as ctx:
                axelera_convert._build_compiler_config(
                    BadCompilerConfig,
                    out_name="net",
                    target_cfg={"aipu_cores_used": 2, "resources_used": 0.5},
                )
            self.assertIn("aipu_cores_used", str(ctx.exception))

            # 2. Preexisting stale .axm is removed and compile() writing nothing raises RuntimeError
            out_dir = cmon / "output" / "run_stale"
            out_dir.mkdir(parents=True)
            stale_axm = out_dir / "metis_det.axm"
            stale_axm.write_bytes(b"STALE_AXM")

            fake_compiler = MagicMock()
            fake_compiler.CompilerConfig.side_effect = lambda **kw: kw
            fake_compiler.quantize.return_value = "qmodel"
            fake_compiler.compile.return_value = None  # writes nothing

            with patch.object(axelera_convert, "CMON_ROOT", cmon):
                with self.assertRaises((RuntimeError, FileNotFoundError)):
                    axelera_convert.run_axelera_compile(
                        {
                            "model": {"path": "models/m.onnx"},
                            "target": {"aipu_cores_used": 1, "resources_used": 0.25},
                            "output": {"directory": "output/run_stale", "name": "metis_det"},
                        },
                        compiler_mod=fake_compiler,
                    )
                self.assertFalse(stale_axm.exists())

    def test_preview_normalization_parity_imagenet_neg_one_one_and_none(self):
        from app.core.calibration_pipeline import build_preprocessing_preview

        with tempfile.TemporaryDirectory() as tmp:
            imgs_dir = Path(tmp) / "images"
            imgs_dir.mkdir()
            # Pixel [0, 255, 127]
            arr = np.zeros((8, 8, 3), dtype=np.uint8)
            arr[:, :, 0] = 0
            arr[:, :, 1] = 255
            arr[:, :, 2] = 127
            Image.fromarray(arr, mode="RGB").save(imgs_dir / "sample.png")

            prep = {"resize_strategy": "stretch", "interpolation": "nearest", "color_format": "rgb"}

            p_imgnet = build_preprocessing_preview(
                imgs_dir, 8, 8, preprocessing_cfg=prep, dtype="float32", normalization_cfg={"preset": "imagenet"}
            )
            assert p_imgnet is not None
            self.assertAlmostEqual(p_imgnet["preprocessed_meta"]["tensor_min"], -123.675 / 58.395, places=3)
            self.assertAlmostEqual(p_imgnet["preprocessed_meta"]["tensor_max"], (255.0 - 116.28) / 57.12, places=3)

            p_neg = build_preprocessing_preview(
                imgs_dir, 8, 8, preprocessing_cfg=prep, dtype="float32", normalization_cfg={"preset": "neg_one_one"}
            )
            assert p_neg is not None
            self.assertAlmostEqual(p_neg["preprocessed_meta"]["tensor_min"], -1.0, places=4)
            self.assertAlmostEqual(p_neg["preprocessed_meta"]["tensor_max"], 1.0, places=4)

            p_none = build_preprocessing_preview(
                imgs_dir, 8, 8, preprocessing_cfg=prep, dtype="float32", normalization_cfg={"preset": "none"}
            )
            assert p_none is not None
            self.assertAlmostEqual(p_none["preprocessed_meta"]["tensor_min"], 0.0, places=4)
            self.assertAlmostEqual(p_none["preprocessed_meta"]["tensor_max"], 255.0, places=4)


if __name__ == "__main__":
    unittest.main()
