import unittest

from app.vendors.qualcomm import QualcommAdapter


class ControlTests(unittest.TestCase):
    def test_qairt_none_warning_matches_unscaled_image_values(self):
        field = next(f for f in QualcommAdapter().config_fields if f["key"] == "calibration.normalization.preset")
        self.assertIn("[0, 255]", field["warning_when"][2])

    def test_deepx_sample_count(self):
        from app.vendors.deepx import DeepxAdapter
        from vendor_containers.deepx.cmon.app.convert import _sample_count

        for value in (0, -1, 2.5, True, "bad"):
            cfg = {"target": {"npu": "DX-M1"}, "calibration": {"num_samples": value}}
            self.assertIn("num_samples", DeepxAdapter().config_error(cfg))
            with self.assertRaises(ValueError):
                _sample_count(value)
        self.assertEqual(_sample_count(None), 32)
        self.assertEqual(_sample_count(7), 7)

    def test_deepx_png_matches_preview_and_bgr_statistics(self):
        import itertools
        import tempfile
        from pathlib import Path

        import numpy as np
        from PIL import Image
        from app.core.calibration_pipeline import preprocess_image
        from vendor_containers.deepx.cmon.app.convert import _prepare_calibration_images, build_dxcom_config

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            image = Image.fromarray(np.arange(45, dtype=np.uint8).reshape(3, 5, 3))
            image.save(root / "images" / "test.png")
            for strategy, method, position, color in itertools.product(
                ("letterbox", "center_crop", "stretch"), ("nearest", "bilinear", "bicubic"),
                ("center", "top_left"), ("rgb", "bgr")
            ):
                prep = dict(resize_strategy=strategy, interpolation=method, pad_position=position,
                            pad_value=17, color_format=color)
                folder, count = _prepare_calibration_images(root, root, 9, 8, prep)
                self.assertEqual(count, 1)
                with Image.open(folder / "00000.png") as png:
                    np.testing.assert_array_equal(np.asarray(png), preprocess_image(image, 9, 8, **prep))
            cfg = build_dxcom_config(input_name="x", input_shape=[1, 3, 9, 8], height=9, width=8,
                                     dataset_dir=root, calibration_method="ema", calibration_num=1,
                                     color_format="bgr", normalization=dict(preset="custom", mean=[1, 2, 3], std=[4, 5, 6]))
            self.assertEqual(cfg["default_loader"]["preprocessings"][2]["normalize"],
                             {"mean": [3, 2, 1], "std": [6, 5, 4]})

    def test_hailo_preserves_other_arguments(self):
        from app.vendors import hailo
        from vendor_containers.hailo.cmon.app import converter
        for module in (hailo, converter):
            original = "model_optimization_config(calibration, calibset_size=128, # retained\n batch_size=4, extra=[1, 2])"
            self.assertEqual(module.patch_alls_calibration_params(original, {"batch_size": 8}),
                             original.replace("batch_size=4", "batch_size=8"))
            flavor = "model_optimization_flavor(optimization_level=1, custom=f(1, 2))"
            out = module.patch_alls_flavor(flavor, {"optimization_level": 3, "compression_level": 0})
            self.assertEqual(out, "model_optimization_flavor(optimization_level=3, custom=f(1, 2), compression_level=0)")

    def test_hailo_inherits_or_explicitly_clears_compression(self):
        from app.vendors import hailo
        from vendor_containers.hailo.cmon.app import converter
        script = "model_optimization_config(compression_params, auto_4bit_weights_ratio=0.25, extra=7)"
        defaults = dict(auto_4bit_weights_ratio=0.0, auto_16bit_weights_ratio=0.0)
        for module in (hailo, converter):
            patch = module.patch_alls_compression_params
            self.assertEqual(patch(script, defaults), script)
            self.assertIn("auto_4bit_weights_ratio=0, extra=7", patch(script, dict(defaults, clear_uploaded_ratios=True)))
            self.assertIn("auto_4bit_weights_ratio=0.5, extra=7", patch(script, dict(defaults, auto_4bit_weights_ratio=0.5)))

    def test_hailo_script_level_controls_resource_policy(self):
        from app.vendors import hailo
        from vendor_containers.hailo.cmon.app import converter
        for module in (hailo, converter):
            for uploaded, ui, keep in (("1", "max", True), ("max", "1", False)):
                script = (f"performance_param(compiler_optimization_level={uploaded})\n"
                          "resources_param(max_utilization=0.7, other=42)")
                cfg = {"compiler_optimization_level": ui, "resources": {"max_utilization": 0.8}}
                result = module.reconcile_hailo_compile_script(script, cfg)
                self.assertEqual(result["effective_compiler_optimization_level"], uploaded)
                self.assertEqual("resources_param" in result["compile_script"], keep)
                if keep:
                    self.assertIn("max_utilization=0.8, other=42", result["compile_script"])

    def test_failed_hailo_import_restores_previous_script(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from app.api import v1
        from app.vendors.hailo import HailoAdapter

        app = FastAPI()
        app.include_router(v1.router)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "model_script.alls"
            script.write_text("original")
            with (patch.object(HailoAdapter, "cmon_dir", root),
                  patch.object(HailoAdapter, "active_config_path", root / "config.yaml"),
                  patch.object(v1.ws_service, "list_installed_vendor_versions", return_value=[]),
                  patch.object(HailoAdapter, "apply_alls_flavor", return_value={"unknown": 2})):
                response = TestClient(app).put("/api/v1/vendors/hailo/script?filename=x.alls",
                                               content=b"replacement", headers={"X-ToEdge-Client": "web"})
                self.assertEqual(response.status_code, 400, response.text)
                self.assertIn("unknown", response.text)
                self.assertEqual(script.read_text(), "original")

    def test_ai_hub_chipset_replaces_only_device_name(self):
        from app.services.workspace import is_field_visible
        from app.vendors.qaihub import QaiHubAdapter
        from vendor_containers.qaihub.cmon.app.convert import _device_filters

        adapter = QaiHubAdapter()
        config = {"target": {"device": "phone", "chipset": "soc", "os": "14"}}
        self.assertFalse(is_field_visible(config, adapter.config_fields[0]))
        self.assertEqual(adapter.summarize_settings(config), "chipset:soc · OS 14")
        self.assertEqual(_device_filters("phone", "soc", "14"), {"attributes": ["chipset:soc"], "os": "14"})
        self.assertEqual(_device_filters("phone", "", "14"), {"name": "phone", "os": "14"})

    def test_hailo_upload_and_resource_recovery_via_api(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from app.api import v1
        from app.vendors.hailo import HailoAdapter

        app = FastAPI()
        app.include_router(v1.router)
        url = "/api/v1/vendors/hailo"
        client = TestClient(app, headers={"X-ToEdge-Client": "web"})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (patch.object(HailoAdapter, "cmon_dir", root),
                  patch.object(HailoAdapter, "active_config_path", root / "config.yaml"),
                  patch.object(v1.ws_service, "list_installed_vendor_versions", return_value=[]),
                  patch.object(v1.ws_service, "check_vendor_image", return_value=None)):
                script = ("model_optimization_flavor(optimization_level=1, compression_level=3)\n"
                          "model_optimization_config(compression_params, auto_4bit_weights_ratio=0.25)\n"
                          "performance_param(compiler_optimization_level=1)\n"
                          "resources_param(max_utilization=0.7)")
                response = client.put(url + "/script?filename=test.alls", content=script)
                self.assertEqual(response.status_code, 200, response.text)
                preview = response.json()["script"]
                self.assertIn("auto_4bit_weights_ratio=0.25", preview["effective_text"])
                self.assertIn("max_utilization=0.7", preview["compile_script"])
                fields = {f["key"]: f for f in response.json()["workspace"]["fields"]}
                self.assertEqual(fields["optimize.flavor.compression_level"]["value"], 3)
                self.assertTrue(fields["compile.compiler_optimization_level"]["disabled"])
                key = "compile.resources.max_utilization"
                self.assertTrue(fields[key]["visible"])
                self.assertEqual(client.patch(url + "/config", json={"key": key, "value": 0.6}).status_code, 200)
                response = client.put(url + "/script?filename=test.alls", content=script.replace("compiler_optimization_level=1", "compiler_optimization_level=max"))
                fields = {f["key"]: f for f in response.json()["workspace"]["fields"]}
                self.assertTrue(fields[key]["visible"])
                response = client.patch(url + "/config", json={"key": key, "value": None})
                fields = {f["key"]: f for f in response.json()["fields"]}
                self.assertFalse(fields[key]["visible"])

    def test_deepx_method_from_api_to_dxcom_argument(self):
        import json
        import subprocess
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from PIL import Image
        from onnx import TensorProto, helper, save
        from app.api import v1
        from app.vendors.deepx import DeepxAdapter
        from vendor_containers.deepx.cmon.app import convert

        app = FastAPI()
        app.include_router(v1.router)
        client = TestClient(app, headers={"X-ToEdge-Client": "web"})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "calibration" / "images"
            images.mkdir(parents=True)
            Image.new("RGB", (4, 8), "red").save(images / "image.png")
            x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])
            y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 8, 8])
            graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "sample", [x], [y])
            save(helper.make_model(graph), root / "sample.onnx")

            def fake_dxcom(cmd, **kwargs):
                consumed = json.loads(Path(cmd[cmd.index("-c") + 1]).read_text())
                self.assertEqual(consumed["calibration_method"], method)
                self.assertEqual(consumed["calibration_num"], 1)
                (Path(cmd[cmd.index("-o") + 1]) / "sample.dxnn").write_bytes(b"test")
                return subprocess.CompletedProcess(cmd, 0)

            with (patch.object(DeepxAdapter, "cmon_dir", root),
                  patch.object(DeepxAdapter, "active_config_path", root / "config.yaml"),
                  patch.object(v1.ws_service, "list_installed_vendor_versions", return_value=[]),
                  patch.object(v1.ws_service, "check_vendor_image", return_value=None),
                  patch.object(convert, "CMON_ROOT", root)):
                for method in ("minmax", "ema"):
                    response = client.patch("/api/v1/vendors/deepx/config",
                                            json={"key": "calibration.method", "value": method})
                    self.assertEqual(response.status_code, 200, response.text)
                    config = convert.load_yaml("config.yaml")
                    config["model"]["path"] = "sample.onnx"
                    with patch.object(convert.subprocess, "run", side_effect=fake_dxcom) as run:
                        convert.run_deepx_compile(config)
                        run.assert_called_once()
