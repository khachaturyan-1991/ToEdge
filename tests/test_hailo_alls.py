import tempfile
import unittest
from pathlib import Path
import yaml

from app.vendors.hailo import (
    HailoAdapter,
    find_alls_normalization_statements as ui_find_norm,
    parse_alls_normalization,
    patch_alls_layer_overrides as ui_patch_overrides,
    patch_alls_normalization as ui_patch_norm,
)
from vendor_containers.hailo.cmon.app.converter import (
    find_alls_normalization_statements as worker_find_norm,
    patch_alls_layer_overrides as worker_patch_overrides,
    patch_alls_normalization as worker_patch_norm,
)


class HailoAllsNormalizationTests(unittest.TestCase):
    def test_template_has_ui_normalization_mode_default(self):
        adapter = HailoAdapter()
        tpl = yaml.safe_load(adapter.config_template_path.read_text(encoding="utf-8"))
        self.assertEqual(tpl["optimize"]["normalization"]["mode"], "ui")

    def test_extra_arg_and_lhs_preserved_in_ui_mode(self):
        script = (
            "resize1 = resize(input_size=[640, 640])\n"
            "norm_rgb = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0], input_layer1) # keep me\n"
            "model_optimization_flavor(optimization_level=2, compression_level=1)\n"
        )
        cfg = {"mode": "ui", "preset": "imagenet"}
        ui_out = ui_patch_norm(script, cfg)
        wk_out = worker_patch_norm(script, cfg)
        self.assertEqual(ui_out, wk_out)
        self.assertIn(
            "norm_rgb = normalization([123.675, 116.28, 103.53], [58.395, 57.12, 57.375], input_layer1) # keep me",
            ui_out,
        )
        # Position preserved after resize1
        self.assertLess(ui_out.index("resize1"), ui_out.index("norm_rgb"))

    def test_multiline_normalization_replace_and_remove(self):
        script = (
            "# header comment\n"
            "n1, n2 = normalization(\n"
            "    [0.0, 0.0, 0.0],  # mean\n"
            "    [255.0, 255.0, 255.0],\n"
            "    layer_name='conv1',\n"
            ")\n"
            "performance_param(compiler_optimization_level=max)\n"
        )
        # Replace in place preserves LHS, multiline structure, and extra keyword arg
        replace_cfg = {"mode": "ui", "preset": "neg_one_one"}
        ui_rep = ui_patch_norm(script, replace_cfg)
        wk_rep = worker_patch_norm(script, replace_cfg)
        self.assertEqual(ui_rep, wk_rep)
        self.assertIn("n1, n2 = normalization(", ui_rep)
        self.assertIn("[127.5, 127.5, 127.5]", ui_rep)
        self.assertIn("layer_name='conv1'", ui_rep)
        self.assertIn("performance_param(compiler_optimization_level=max)", ui_rep)

        # Remove cleanly when preset == 'none'
        remove_cfg = {"mode": "ui", "preset": "none"}
        ui_rm = ui_patch_norm(script, remove_cfg)
        wk_rm = worker_patch_norm(script, remove_cfg)
        self.assertEqual(ui_rm, wk_rm)
        self.assertNotIn("normalization(", ui_rm)
        self.assertNotIn("layer_name='conv1'", ui_rm)
        self.assertIn("# header comment", ui_rm)
        self.assertIn("performance_param(compiler_optimization_level=max)", ui_rm)

    def test_multiple_normalization_statements_conflict_in_ui_and_preserved_in_script(self):
        script = (
            "norm1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0], input_layer1)\n"
            "norm2 = normalization([127.5, 127.5, 127.5], [127.5, 127.5, 127.5], input_layer2)\n"
        )
        with self.assertRaisesRegex(ValueError, "2 active normalization"):
            ui_patch_norm(script, {"mode": "ui", "preset": "imagenet"})
        with self.assertRaisesRegex(ValueError, "2 active normalization"):
            worker_patch_norm(script, {"mode": "ui", "preset": "imagenet"})

        # In script mode, passed through completely untouched
        self.assertEqual(ui_patch_norm(script, {"mode": "script", "preset": "none"}), script)
        self.assertEqual(worker_patch_norm(script, {"mode": "script", "preset": "none"}), script)

    def test_commented_normalization_ignored_and_prepend_when_absent(self):
        script = (
            "# norm_old = normalization([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])\n"
            "performance_param(compiler_optimization_level=max)\n"
        )
        self.assertEqual(ui_find_norm(script), [])
        self.assertEqual(worker_find_norm(script), [])

        out_ui = ui_patch_norm(script, {"mode": "ui", "preset": "zero_one"})
        out_wk = worker_patch_norm(script, {"mode": "ui", "preset": "zero_one"})
        self.assertEqual(out_ui, out_wk)
        self.assertTrue(out_ui.startswith("normalization1 = normalization([0.0, 0.0, 0.0], [255, 255, 255])"))
        self.assertIn("# norm_old = normalization", out_ui)

    def test_upload_auto_switches_to_script_mode_for_complex_or_multi_calls(self):
        adapter = HailoAdapter()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            multi = root / "multi.alls"
            multi.write_text(
                "norm1 = normalization([0, 0, 0], [255, 255, 255], input_layer1)\n"
                "norm2 = normalization([0, 0, 0], [255, 255, 255], input_layer2)\n",
                encoding="utf-8",
            )
            self.assertEqual(adapter.apply_alls_flavor(multi)["optimize.normalization.mode"], "script")
            self.assertIsNone(parse_alls_normalization(multi))

            extra_arg = root / "extra.alls"
            extra_arg.write_text(
                "norm1 = normalization([0, 0, 0], [255, 255, 255], input_layer1)\n",
                encoding="utf-8",
            )
            self.assertEqual(adapter.apply_alls_flavor(extra_arg)["optimize.normalization.mode"], "script")

            custom_vals = root / "custom.alls"
            custom_vals.write_text(
                "norm1 = normalization([10.0, 20.0, 30.0], [40.0, 50.0, 60.0])\n",
                encoding="utf-8",
            )
            self.assertEqual(adapter.apply_alls_flavor(custom_vals)["optimize.normalization.mode"], "script")
            self.assertEqual(parse_alls_normalization(custom_vals), ([10.0, 20.0, 30.0], [40.0, 50.0, 60.0]))

            simple_preset = root / "imagenet.alls"
            simple_preset.write_text(
                "norm1 = normalization([123.675, 116.28, 103.53], [58.395, 57.12, 57.375])\n"
                "model_optimization_flavor(optimization_level=3, compression_level=0)\n",
                encoding="utf-8",
            )
            upd = adapter.apply_alls_flavor(simple_preset)
            self.assertEqual(upd["optimize.normalization.mode"], "ui")
            self.assertEqual(upd["optimize.normalization.preset"], "imagenet")
            self.assertEqual(upd["optimize.flavor.optimization_level"], 3)
            self.assertEqual(upd["optimize.flavor.compression_level"], 0)

    def test_layer_overrides_parity(self):
        script = "normalization1 = normalization([0.0, 0.0, 0.0], [255, 255, 255])"
        ovs = ["quantization_param(conv1, precision_mode=a16_w16)", "quantization_param(conv1, precision_mode=a16_w16)"]
        self.assertEqual(ui_patch_overrides(script, ovs), worker_patch_overrides(script, ovs))

    def test_build_effective_script_and_http_route(self):
        from fastapi import HTTPException
        from unittest.mock import patch
        from app.api import v1 as api_v1

        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)
            alls = cmon / "model_script.alls"
            uploaded = (
                "norm_rgb = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0], input_layer1)\n"
                "performance_param(compiler_optimization_level=max)\n"
            )
            alls.write_text(uploaded, encoding="utf-8")

            class TestHailoAdapter(HailoAdapter):
                @property
                def active_config_path(self) -> Path:
                    return cmon / "config.yaml"

            adapter = TestHailoAdapter()
            cfg = {
                "optimize": {
                    "model_script": "model_script.alls",
                    "normalization": {"mode": "ui", "preset": "imagenet"},
                    "flavor": {"optimization_level": 3, "compression_level": 0},
                    "layer_overrides": ["quantization_param(conv1, precision_mode=a16_w16)"],
                }
            }
            payload = adapter.build_effective_script(cfg)
            self.assertIsNotNone(payload)
            assert payload is not None
            self.assertTrue(payload["changed"])
            self.assertEqual(payload["filename"], "effective_model_script.alls")
            self.assertEqual(payload["uploaded_text"], uploaded)
            eff = payload["effective_text"]
            self.assertIn(
                "norm_rgb = normalization([123.675, 116.28, 103.53], [58.395, 57.12, 57.375], input_layer1)",
                eff,
            )
            self.assertIn("quantization_param(conv1, precision_mode=a16_w16)", eff)
            self.assertIn("model_optimization_flavor(optimization_level=3, compression_level=0)", eff)
            # Uploaded file on disk was never mutated
            self.assertEqual(alls.read_text(encoding="utf-8"), uploaded)

            # Script mode preserves uploaded normalization untouched
            cfg_script = {
                "optimize": {
                    "model_script": "model_script.alls",
                    "normalization": {"mode": "script", "preset": "none"},
                }
            }
            payload_script = adapter.build_effective_script(cfg_script)
            assert payload_script is not None
            self.assertIn(
                "norm_rgb = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0], input_layer1)",
                payload_script["effective_text"],
            )

            # FastAPI route returns attachment PlainTextResponse for Hailo and 404 for unsupported vendor
            (cmon / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
            real_get = api_v1.get_vendor_adapter
            with patch.object(
                api_v1,
                "get_vendor_adapter",
                side_effect=lambda s: adapter if s == "hailo" else real_get(s),
            ):
                resp = api_v1.download_effective_script("hailo")
                self.assertEqual(resp.status_code, 200)
                self.assertIn('attachment; filename="effective_model_script.alls"', resp.headers["content-disposition"])
                self.assertIn(
                    "norm_rgb = normalization([123.675, 116.28, 103.53], [58.395, 57.12, 57.375], input_layer1)",
                    resp.body.decode("utf-8"),
                )

                with self.assertRaises(HTTPException) as ctx:
                    api_v1.download_effective_script("qualcomm")
                self.assertEqual(ctx.exception.status_code, 404)

    def test_hailo_normalization_checkbox_and_advanced_visibility(self):
        from app.services import workspace as ws_service

        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)

            class TestHailoAdapter(HailoAdapter):
                @property
                def active_config_path(self) -> Path:
                    return cmon / "config.yaml"

            adapter = TestHailoAdapter()
            ws = ws_service.open_workspace(adapter, persist=False)
            fields = {f["key"]: f for f in ws_service.serialize_fields(ws)}

            mode = fields["optimize.normalization.mode"]
            self.assertEqual(mode["type"], "checkbox")
            self.assertEqual(mode["label"], "Insert normalization from UI")
            self.assertEqual(mode["checked_value"], "ui")
            self.assertEqual(mode["unchecked_value"], "script")
            self.assertTrue(mode["advanced"])
            self.assertEqual(mode["section"], "Optimization")

            for key in ("optimize.normalization.preset", "optimize.normalization.mean", "optimize.normalization.std"):
                self.assertTrue(fields[key]["advanced"])
                self.assertEqual(fields[key]["section"], "Optimization")

            # When mode == "script" and preset == "custom", preset/mean/std are all hidden
            ws.config["optimize"] = {"normalization": {"mode": "script", "preset": "custom"}}
            fields_script = {f["key"]: f for f in ws_service.serialize_fields(ws)}
            self.assertFalse(fields_script["optimize.normalization.preset"]["visible"])
            self.assertFalse(fields_script["optimize.normalization.mean"]["visible"])
            self.assertFalse(fields_script["optimize.normalization.std"]["visible"])


if __name__ == "__main__":
    unittest.main()
