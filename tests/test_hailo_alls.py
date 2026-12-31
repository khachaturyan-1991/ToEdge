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

    def test_compile_stage_directives_preserved_and_reconciled(self):
        from unittest.mock import MagicMock, patch
        from app.vendors.hailo import HailoAdapter, reconcile_hailo_compile_script
        from vendor_containers.hailo.cmon.app import converter as hailo_conv_mod

        script_with_alloc = (
            "# comment allocator_param(ignored=1)\n"
            "normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])\n"
            "allocator_param(width_splitter_defuse=disabled)\n"
            "platform_param(context_switch_buffer_size=4096)\n"
        )
        # 1. Host vs worker parity when UI supplies compiler_optimization_level
        host_rec = reconcile_hailo_compile_script(script_with_alloc, {"compiler_optimization_level": "max"})
        worker_rec = hailo_conv_mod.reconcile_hailo_compile_script(script_with_alloc, {"compiler_optimization_level": "max"})
        self.assertEqual(host_rec, worker_rec)
        self.assertEqual(host_rec["performance_source"], "ui_config")
        self.assertIn("allocator_param(width_splitter_defuse=disabled)", host_rec["compile_script"])
        self.assertIn("platform_param(context_switch_buffer_size=4096)", host_rec["compile_script"])
        self.assertIn("performance_param(compiler_optimization_level=max)", host_rec["compile_script"])
        self.assertNotIn("ignored=1", host_rec["compile_script"])

        # 2. Explicit uploaded performance_param wins over UI default
        script_with_perf = script_with_alloc + "performance_param(compiler_optimization_level=0)\n"
        host_perf = reconcile_hailo_compile_script(script_with_perf, {"compiler_optimization_level": "max"})
        self.assertEqual(host_perf["performance_source"], "uploaded_script")
        self.assertIn("performance_param(compiler_optimization_level=0)", host_perf["compile_script"])
        self.assertNotIn("compiler_optimization_level=max", host_perf["compile_script"])

        # 3. HailoAdapter.build_effective_script surfaces compile_script, directives, and precedence
        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)
            alls_path = cmon / "model_script.alls"
            alls_path.write_text(script_with_alloc, encoding="utf-8")

            class LocalHailo(HailoAdapter):
                @property
                def active_config_path(self) -> Path:
                    return cmon / "config.yaml"

            adapter = LocalHailo()
            eff = adapter.build_effective_script(
                {
                    "optimize": {"model_script": "model_script.alls"},
                    "compile": {"compiler_optimization_level": "max"},
                }
            )
            assert eff is not None
            self.assertEqual(eff["compile_performance_source"], "ui_config")
            self.assertEqual(
                eff["compile_directives"],
                [
                    "allocator_param(width_splitter_defuse=disabled)",
                    "platform_param(context_switch_buffer_size=4096)",
                ],
            )
            self.assertIn("allocator_param(width_splitter_defuse=disabled)", eff["compile_script"])
            self.assertIn("performance_param(compiler_optimization_level=max)", eff["compile_script"])

            # 4. Worker compile_har() preserves directives, writes effective_compile_script.alls, and never uses append=True
            opt_har = cmon / "output" / "model.optimized.har"
            opt_har.parent.mkdir(parents=True, exist_ok=True)
            opt_har.write_bytes(b"HAR")
            hef_out = cmon / "output" / "model.hef"

            fake_runner = MagicMock()
            fake_runner.compile.return_value = b"HEF_BYTES"
            cfg_path = cmon / "config.yaml"
            cfg_path.write_text("{}", encoding="utf-8")

            with patch.object(hailo_conv_mod, "ClientRunner", return_value=fake_runner):
                conv = hailo_conv_mod.Converter(cfg_path)
                conv.cfg = {
                    "hardware": {"hw_arch": "hailo10h"},
                    "optimize": {"model_script": str(alls_path)},
                    "compile": {"compiler_optimization_level": "max"},
                    "output": {"directory": str(cmon / "output"), "name": "model"},
                }
                with patch.object(conv, "profile_har", return_value=(None, None)):
                    conv.compile_har(input_har_path=opt_har, output_hef_path=hef_out)

            fake_runner.load_model_script.assert_called_once()
            call_args, call_kwargs = fake_runner.load_model_script.call_args
            self.assertNotIn("append", call_kwargs)
            loaded_compile = call_args[0]
            self.assertIn("allocator_param(width_splitter_defuse=disabled)", loaded_compile)
            self.assertIn("platform_param(context_switch_buffer_size=4096)", loaded_compile)
            self.assertIn("performance_param(compiler_optimization_level=max)", loaded_compile)
            self.assertEqual((cmon / "output" / "effective_compile_script.alls").read_text(encoding="utf-8"), loaded_compile)

    def test_hailo_distinct_stage_hars_and_compiled_har(self):
        from unittest.mock import MagicMock, patch
        from vendor_containers.hailo.cmon.app import converter as hailo_conv_mod

        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)
            out_dir = cmon / "output"
            import numpy as np
            import onnx
            from onnx import TensorProto, helper

            onnx_file = cmon / "model.onnx"
            graph = helper.make_graph(
                [helper.make_node("Identity", ["x"], ["y"])],
                "tiny",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 8, 8])],
            )
            onnx.save(helper.make_model(graph), str(onnx_file))
            calib_npy = cmon / "calib.npy"
            np.save(str(calib_npy), np.zeros((4, 8, 8, 3), dtype=np.uint8))
            cfg_path = cmon / "config.yaml"
            cfg_path.write_text("{}", encoding="utf-8")

            def _make_runner(*args, **kwargs):
                r = MagicMock()
                if kwargs.get("har"):
                    har_src = Path(kwargs["har"]).read_bytes()
                    stage_tag = b"COMPILED" if b"OPTIMIZED" in har_src else b"OPTIMIZED"
                else:
                    stage_tag = b"PARSED"

                def _save_har(path):
                    Path(path).write_bytes(stage_tag)

                r.save_har.side_effect = _save_har
                r.compile.return_value = b"HEF_BYTES"
                return r

            with (
                patch.object(hailo_conv_mod, "ClientRunner", side_effect=_make_runner),
                patch.object(hailo_conv_mod.Converter, "profile_har", return_value=(None, None)),
            ):
                conv = hailo_conv_mod.Converter(cfg_path)
                conv.cfg = {
                    "hardware": {"hw_arch": "hailo8"},
                    "inputs": {
                        "onnx": str(onnx_file),
                        "calibration": {"mode": "npy", "path": str(calib_npy)},
                    },
                    "optimize": {"flavor": {"optimization_level": 0}},
                    "compile": {"compiler_optimization_level": "max"},
                    "output": {"directory": str(out_dir), "name": "demo"},
                }
                hef_path = conv.run_pipeline()

            self.assertEqual(hef_path.read_bytes(), b"HEF_BYTES")
            self.assertEqual((out_dir / "demo.parsed.har").read_bytes(), b"PARSED")
            self.assertEqual((out_dir / "demo.optimized.har").read_bytes(), b"OPTIMIZED")
            self.assertEqual((out_dir / "demo.compiled.har").read_bytes(), b"COMPILED")

    def test_hailo_artifact_candidates_includes_hars_alls_and_config(self):
        from app.vendors.hailo import HailoAdapter

        out_dir = Path("/tmp/fake_out")
        primary, companion = HailoAdapter().artifact_candidates(out_dir, "demo", {})
        self.assertEqual(primary, [out_dir / "demo.hef"])
        for expected in (
            out_dir / "demo.compiled.har",
            out_dir / "demo.optimized.har",
            out_dir / "demo.parsed.har",
            out_dir / "effective_compile_script.alls",
            out_dir / "effective_model_script.alls",
            out_dir / "config.yaml",
        ):
            self.assertIn(expected, companion)

    def test_hailo_history_download_returns_zip_bundle(self):
        import io
        import zipfile
        from app.api.downloads import build_history_download_response
        from app.core.history_db import init_db, record_conversion

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "history.db"
            init_db(db_path=db_path)

            run_dir = root / "run_1"
            run_dir.mkdir(parents=True, exist_ok=True)
            hef = run_dir / "demo.hef"
            parsed = run_dir / "demo.parsed.har"
            optimized = run_dir / "demo.optimized.har"
            alls = run_dir / "effective_compile_script.alls"
            cfg_file = run_dir / "config.yaml"
            hef.write_bytes(b"HEF")
            parsed.write_bytes(b"PARSED")
            optimized.write_bytes(b"OPT")
            alls.write_text("performance_param(compiler_optimization_level=max)\n", encoding="utf-8")
            cfg_file.write_text("hardware:\n  hw_arch: hailo8\n", encoding="utf-8")

            # Intentionally omit demo.compiled.har to verify missing optional companions are skipped
            missing_compiled = run_dir / "demo.compiled.har"

            rec = record_conversion(
                vendor_slug="hailo",
                vendor_name="Hailo",
                original_model_name="demo.onnx",
                artifact_name="demo.hef",
                artifact_paths=[
                    str(hef),
                    str(missing_compiled),
                    str(optimized),
                    str(parsed),
                    str(alls),
                    str(cfg_file),
                ],
                settings_summary="hailo8",
                io_details="{}",
                status="completed",
                recipe_json='{"recipe_version": 1, "vendor": "hailo", "settings": {}}',
                db_path=db_path,
            )

            async def _read_stream(stream_resp) -> bytes:
                chunks: list[bytes] = []
                async for chunk in stream_resp.body_iterator:
                    chunks.append(chunk if isinstance(chunk, bytes) else chunk.encode("utf-8"))
                return b"".join(chunks)

            import asyncio
            resp = build_history_download_response(rec["id"], db_path=db_path)
            self.assertEqual(resp.media_type, "application/zip")
            zip_bytes = asyncio.run(_read_stream(resp))
            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                names = set(zf.namelist())
            self.assertEqual(
                names,
                {
                    "demo.hef",
                    "demo.optimized.har",
                    "demo.parsed.har",
                    "effective_compile_script.alls",
                    "config.yaml",
                },
            )

            resp_with_recipe = build_history_download_response(
                rec["id"], include_recipe=True, db_path=db_path
            )
            self.assertEqual(resp_with_recipe.media_type, "application/zip")
            zip_recipe_bytes = asyncio.run(_read_stream(resp_with_recipe))
            with zipfile.ZipFile(io.BytesIO(zip_recipe_bytes), "r") as zf:
                names_with_recipe = set(zf.namelist())
            self.assertIn("recipe.yaml", names_with_recipe)
            self.assertIn("demo.hef", names_with_recipe)

    def test_onnx2har_net_input_format_for_nhwc_and_nchw(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import onnx
        from onnx import TensorProto, helper
        from vendor_containers.hailo.cmon.app import converter as hailo_conv_mod

        fake_dims = SimpleNamespace(
            BATCH="BATCH",
            HEIGHT="HEIGHT",
            WIDTH="WIDTH",
            CHANNELS="CHANNELS",
        )

        def _make_onnx(path: Path, shape: list[int]) -> None:
            graph = helper.make_graph(
                [helper.make_node("Identity", ["x"], ["y"])],
                "tiny",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
            )
            onnx.save(helper.make_model(graph), str(path))

        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)
            cfg_path = cmon / "config.yaml"
            cfg_path.write_text("{}", encoding="utf-8")
            nhwc_onnx = cmon / "nhwc.onnx"
            nchw_onnx = cmon / "nchw.onnx"
            _make_onnx(nhwc_onnx, [1, 224, 224, 3])
            _make_onnx(nchw_onnx, [1, 3, 224, 224])

            # 1. NHWC with supported net_input_format
            calls_1: list[dict] = []

            class RunnerWithFormat:
                def __init__(self, **kwargs):
                    pass

                def translate_onnx_model(
                    self,
                    model=None,
                    net_name="model",
                    start_node_names=None,
                    end_node_names=None,
                    net_input_shapes=None,
                    net_input_format=None,
                    disable_onnx_simplifier=False,
                ):
                    calls_1.append(
                        {
                            "net_input_shapes": net_input_shapes,
                            "net_input_format": net_input_format,
                            "disable_onnx_simplifier": disable_onnx_simplifier,
                        }
                    )

                def save_har(self, path):
                    Path(path).write_bytes(b"HAR")

            with (
                patch.object(hailo_conv_mod, "Dims", fake_dims),
                patch.object(hailo_conv_mod, "ClientRunner", RunnerWithFormat),
            ):
                conv = hailo_conv_mod.Converter(cfg_path)
                conv.cfg = {
                    "hardware": {"hw_arch": "hailo8"},
                    "model": {"inputs": [{"name": "x", "shape": [1, 224, 224, 3]}]},
                    "output": {"directory": str(cmon / "out1"), "name": "nhwc_model"},
                }
                conv.onnx2har(onnx_path=nhwc_onnx, output_har_path=cmon / "out1" / "nhwc.parsed.har")

            self.assertEqual(len(calls_1), 1)
            self.assertEqual(
                calls_1[0]["net_input_format"],
                {"x": ["BATCH", "HEIGHT", "WIDTH", "CHANNELS"]},
            )

            # 2. NCHW omits net_input_format (uses rank-4 NCHW default)
            calls_2: list[dict] = []

            class RunnerNchw(RunnerWithFormat):
                def translate_onnx_model(
                    self,
                    model=None,
                    net_name="model",
                    start_node_names=None,
                    end_node_names=None,
                    net_input_shapes=None,
                    net_input_format=None,
                    disable_onnx_simplifier=False,
                ):
                    calls_2.append({"net_input_format": net_input_format})

            with (
                patch.object(hailo_conv_mod, "Dims", fake_dims),
                patch.object(hailo_conv_mod, "ClientRunner", RunnerNchw),
            ):
                conv = hailo_conv_mod.Converter(cfg_path)
                conv.cfg = {
                    "hardware": {"hw_arch": "hailo8"},
                    "model": {"inputs": [{"name": "x", "shape": [1, 3, 224, 224]}]},
                    "output": {"directory": str(cmon / "out2"), "name": "nchw_model"},
                }
                conv.onnx2har(onnx_path=nchw_onnx, output_har_path=cmon / "out2" / "nchw.parsed.har")

            self.assertEqual(len(calls_2), 1)
            self.assertIsNone(calls_2[0]["net_input_format"])

            # 3. NHWC when signature lacks net_input_format -> omitted cleanly
            calls_3: list[dict] = []

            class RunnerWithoutFormat:
                def __init__(self, **kwargs):
                    pass

                def translate_onnx_model(
                    self,
                    model=None,
                    net_name="model",
                    start_node_names=None,
                    end_node_names=None,
                    net_input_shapes=None,
                    disable_onnx_simplifier=False,
                ):
                    calls_3.append({"net_input_shapes": net_input_shapes})

                def save_har(self, path):
                    Path(path).write_bytes(b"HAR")

            with (
                patch.object(hailo_conv_mod, "Dims", fake_dims),
                patch.object(hailo_conv_mod, "ClientRunner", RunnerWithoutFormat),
            ):
                conv = hailo_conv_mod.Converter(cfg_path)
                conv.cfg = {
                    "hardware": {"hw_arch": "hailo8"},
                    "model": {"inputs": [{"name": "x", "shape": [1, 224, 224, 3]}]},
                    "output": {"directory": str(cmon / "out3"), "name": "nhwc_model"},
                }
                conv.onnx2har(onnx_path=nhwc_onnx, output_har_path=cmon / "out3" / "nhwc.parsed.har")

            self.assertEqual(len(calls_3), 1)

            # 4. NHWC when **kwargs raises TypeError on net_input_format -> graceful fallback
            calls_4: list[dict] = []

            class RunnerTypeErrorFallback:
                def __init__(self, **kwargs):
                    pass

                def translate_onnx_model(self, model=None, net_name="model", **kwargs):
                    calls_4.append(dict(kwargs))
                    if "net_input_format" in kwargs:
                        raise TypeError("unexpected keyword argument 'net_input_format'")

                def save_har(self, path):
                    Path(path).write_bytes(b"HAR")

            with (
                patch.object(hailo_conv_mod, "Dims", fake_dims),
                patch.object(hailo_conv_mod, "ClientRunner", RunnerTypeErrorFallback),
            ):
                conv = hailo_conv_mod.Converter(cfg_path)
                conv.cfg = {
                    "hardware": {"hw_arch": "hailo8"},
                    "model": {"inputs": [{"name": "x", "shape": [1, 224, 224, 3]}]},
                    "output": {"directory": str(cmon / "out4"), "name": "nhwc_model"},
                }
                conv.onnx2har(onnx_path=nhwc_onnx, output_har_path=cmon / "out4" / "nhwc.parsed.har")

            self.assertEqual(len(calls_4), 2)
            self.assertIn("net_input_format", calls_4[0])
            self.assertNotIn("net_input_format", calls_4[1])

    def test_hailo_preserves_explicit_start_node_names_in_adapter_and_worker(self):
        from unittest.mock import MagicMock, patch
        import onnx
        from onnx import TensorProto, helper
        from app.vendors.hailo import HailoAdapter
        from vendor_containers.hailo.cmon.app import converter as hailo_conv_mod

        adapter = HailoAdapter()
        # 1. Explicit parser.start_node_names is preserved on single-input sync
        synced_explicit = adapter.sync_config_with_inputs(
            {"parser": {"start_node_names": ["custom_node"]}},
            "models/demo.onnx",
            [{"name": "images", "shape": [1, 3, 224, 224], "dtype": "float32"}],
        )
        self.assertEqual(synced_explicit["parser"]["start_node_names"], ["custom_node"])
        self.assertEqual(
            synced_explicit["parser"]["net_input_shapes"],
            {"images": [1, 3, 224, 224]},
        )

        # Unset parser.start_node_names still defaults on single-input sync
        synced_default = adapter.sync_config_with_inputs(
            {"parser": {}},
            "models/demo.onnx",
            [{"name": "images", "shape": [1, 3, 224, 224], "dtype": "float32"}],
        )
        self.assertEqual(synced_default["parser"]["start_node_names"], ["images"])

        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)
            cfg_path = cmon / "config.yaml"
            cfg_path.write_text("{}", encoding="utf-8")
            dyn_onnx = cmon / "dyn_batch.onnx"
            graph = helper.make_graph(
                [helper.make_node("Identity", ["images"], ["out"])],
                "dyn",
                [helper.make_tensor_value_info("images", TensorProto.FLOAT, [None, 3, 64, 64])],
                [helper.make_tensor_value_info("out", TensorProto.FLOAT, [None, 3, 64, 64])],
            )
            onnx.save(helper.make_model(graph), str(dyn_onnx))

            # 2. onnx2har with model.inputs preserves explicit start_node_names
            fake_runner = MagicMock()
            with patch.object(hailo_conv_mod, "ClientRunner", return_value=fake_runner):
                conv = hailo_conv_mod.Converter(cfg_path)
                conv.cfg = {
                    "hardware": {"hw_arch": "hailo10h"},
                    "model": {"inputs": [{"name": "images", "shape": [1, 3, 64, 64]}]},
                    "parser": {"start_node_names": ["explicit_start"]},
                    "output": {"directory": str(cmon / "out1"), "name": "m1"},
                }
                conv.onnx2har(onnx_path=dyn_onnx, output_har_path=cmon / "out1" / "m1.parsed.har")
            self.assertEqual(
                fake_runner.translate_onnx_model.call_args.kwargs["start_node_names"],
                ["explicit_start"],
            )

            # 3. onnx2har dynamic-batch fallback without model.inputs preserves explicit start_node_names
            fake_runner_2 = MagicMock()
            with patch.object(hailo_conv_mod, "ClientRunner", return_value=fake_runner_2):
                conv = hailo_conv_mod.Converter(cfg_path)
                conv.cfg = {
                    "hardware": {"hw_arch": "hailo10h"},
                    "parser": {"start_node_names": ["explicit_dyn_start"]},
                    "output": {"directory": str(cmon / "out2"), "name": "m2"},
                }
                conv.onnx2har(onnx_path=dyn_onnx, output_har_path=cmon / "out2" / "m2.parsed.har")
            self.assertEqual(
                fake_runner_2.translate_onnx_model.call_args.kwargs["start_node_names"],
                ["explicit_dyn_start"],
            )
            self.assertEqual(
                fake_runner_2.translate_onnx_model.call_args.kwargs["net_input_shapes"],
                {"images": [1, 3, 64, 64]},
            )

    def test_onnx2har_static_nhwc_dynamic_hw_and_multi_input_dynamic_batch(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import onnx
        from onnx import TensorProto, helper
        from vendor_containers.hailo.cmon.app import converter as hailo_conv_mod

        fake_dims = SimpleNamespace(
            BATCH="BATCH",
            HEIGHT="HEIGHT",
            WIDTH="WIDTH",
            CHANNELS="CHANNELS",
        )

        class RecordingRunner:
            def __init__(self, calls: list[dict]):
                self._calls = calls

            def translate_onnx_model(
                self,
                model=None,
                net_name="model",
                start_node_names=None,
                end_node_names=None,
                net_input_shapes=None,
                net_input_format=None,
                disable_onnx_simplifier=False,
            ):
                self._calls.append(
                    {
                        "start_node_names": start_node_names,
                        "net_input_shapes": net_input_shapes,
                        "net_input_format": net_input_format,
                    }
                )

            def save_har(self, path):
                Path(path).write_bytes(b"HAR")

        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)
            cfg_path = cmon / "config.yaml"
            cfg_path.write_text("{}", encoding="utf-8")

            # 1. Static-batch NHWC ONNX without model.inputs or parser.net_input_shapes
            static_nhwc = cmon / "static_nhwc.onnx"
            g1 = helper.make_graph(
                [helper.make_node("Identity", ["x"], ["y"])],
                "static_nhwc",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 224, 224, 3])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 224, 224, 3])],
            )
            onnx.save(helper.make_model(g1), str(static_nhwc))

            calls_1: list[dict] = []
            with (
                patch.object(hailo_conv_mod, "Dims", fake_dims),
                patch.object(hailo_conv_mod, "ClientRunner", return_value=RecordingRunner(calls_1)),
            ):
                conv = hailo_conv_mod.Converter(cfg_path)
                conv.cfg = {
                    "hardware": {"hw_arch": "hailo10h"},
                    "output": {"directory": str(cmon / "out1"), "name": "s_nhwc"},
                }
                conv.onnx2har(onnx_path=static_nhwc, output_har_path=cmon / "out1" / "s_nhwc.parsed.har")

            self.assertEqual(len(calls_1), 1)
            self.assertIsNone(calls_1[0]["net_input_shapes"])
            self.assertEqual(
                calls_1[0]["net_input_format"],
                {"x": ["BATCH", "HEIGHT", "WIDTH", "CHANNELS"]},
            )

            # 2. Dynamic batch + dynamic H/W dims should not crash in int(d)
            dyn_hw = cmon / "dyn_hw.onnx"
            g2 = helper.make_graph(
                [helper.make_node("Identity", ["x"], ["y"])],
                "dyn_hw",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", "H", "W", 3])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", "H", "W", 3])],
            )
            onnx.save(helper.make_model(g2), str(dyn_hw))

            calls_2: list[dict] = []
            with (
                patch.object(hailo_conv_mod, "Dims", fake_dims),
                patch.object(hailo_conv_mod, "ClientRunner", return_value=RecordingRunner(calls_2)),
            ):
                conv = hailo_conv_mod.Converter(cfg_path)
                conv.cfg = {
                    "hardware": {"hw_arch": "hailo10h"},
                    "output": {"directory": str(cmon / "out2"), "name": "d_hw"},
                }
                conv.onnx2har(onnx_path=dyn_hw, output_har_path=cmon / "out2" / "d_hw.parsed.har")

            self.assertEqual(len(calls_2), 1)
            self.assertIsNone(calls_2[0]["net_input_shapes"])
            self.assertEqual(
                calls_2[0]["net_input_format"],
                {"x": ["BATCH", "HEIGHT", "WIDTH", "CHANNELS"]},
            )

            # 3. Multi-input dynamic-batch ONNX resolves all input shapes and NHWC format
            multi_dyn = cmon / "multi_dyn.onnx"
            g3 = helper.make_graph(
                [helper.make_node("Identity", ["a"], ["ya"]), helper.make_node("Identity", ["b"], ["yb"])],
                "multi_dyn",
                [
                    helper.make_tensor_value_info("a", TensorProto.FLOAT, [None, 3, 32, 32]),
                    helper.make_tensor_value_info("b", TensorProto.FLOAT, ["N", 32, 32, 3]),
                ],
                [
                    helper.make_tensor_value_info("ya", TensorProto.FLOAT, [None, 3, 32, 32]),
                    helper.make_tensor_value_info("yb", TensorProto.FLOAT, ["N", 32, 32, 3]),
                ],
            )
            onnx.save(helper.make_model(g3), str(multi_dyn))

            calls_3: list[dict] = []
            with (
                patch.object(hailo_conv_mod, "Dims", fake_dims),
                patch.object(hailo_conv_mod, "ClientRunner", return_value=RecordingRunner(calls_3)),
            ):
                conv = hailo_conv_mod.Converter(cfg_path)
                conv.cfg = {
                    "hardware": {"hw_arch": "hailo10h"},
                    "output": {"directory": str(cmon / "out3"), "name": "m_dyn"},
                }
                conv.onnx2har(onnx_path=multi_dyn, output_har_path=cmon / "out3" / "m_dyn.parsed.har")

            self.assertEqual(len(calls_3), 1)
            self.assertIsNone(calls_3[0]["start_node_names"])
            self.assertEqual(
                calls_3[0]["net_input_shapes"],
                {"a": [1, 3, 32, 32], "b": [1, 32, 32, 3]},
            )
            self.assertEqual(
                calls_3[0]["net_input_format"],
                {"b": ["BATCH", "HEIGHT", "WIDTH", "CHANNELS"]},
            )

    def test_hailo_layout_metadata_drop_warnings_and_dynamic_hw_error_context(self):
        import contextlib
        import io
        from types import SimpleNamespace
        from unittest.mock import patch
        import onnx
        from onnx import TensorProto, helper
        from app.vendors.hailo import HailoAdapter
        from vendor_containers.hailo.cmon.app import converter as hailo_conv_mod

        fake_dims = SimpleNamespace(
            BATCH="BATCH",
            HEIGHT="HEIGHT",
            WIDTH="WIDTH",
            CHANNELS="CHANNELS",
        )

        # 1. Explicit layout metadata handles non-3-channel NHWC, square 3x3x3 NHWC, and non-4D guard
        with patch.object(hailo_conv_mod, "Dims", fake_dims):
            fmt_gray = hailo_conv_mod.Converter._resolve_nhwc_net_input_format(
                net_input_shapes={"gray": [1, 224, 224, 1]},
                model_inputs=[{"name": "gray", "shape": [1, 224, 224, 1], "layout": "NHWC"}],
            )
            self.assertEqual(fmt_gray, {"gray": ["BATCH", "HEIGHT", "WIDTH", "CHANNELS"]})

            fmt_sq = hailo_conv_mod.Converter._resolve_nhwc_net_input_format(
                net_input_shapes={"sq": [1, 3, 3, 3]},
                model_inputs=None,
                parser_cfg={"net_input_layout": {"sq": "NHWC"}},
            )
            self.assertEqual(fmt_sq, {"sq": ["BATCH", "HEIGHT", "WIDTH", "CHANNELS"]})

            fmt_cal = hailo_conv_mod.Converter._resolve_nhwc_net_input_format(
                net_input_shapes={"rgba": [1, 64, 64, 4]},
                model_inputs=None,
                calibration_cfg={"layout": "NHWC"},
            )
            self.assertEqual(fmt_cal, {"rgba": ["BATCH", "HEIGHT", "WIDTH", "CHANNELS"]})

            fmt_nchw_override = hailo_conv_mod.Converter._resolve_nhwc_net_input_format(
                net_input_shapes={"x": [1, 3, 8, 3]},
                model_inputs=[{"name": "x", "shape": [1, 3, 8, 3], "layout": "NCHW"}],
            )
            self.assertIsNone(fmt_nchw_override)

            buf_non4d = io.StringIO()
            with contextlib.redirect_stdout(buf_non4d):
                fmt_3d = hailo_conv_mod.Converter._resolve_nhwc_net_input_format(
                    net_input_shapes={"x": [1, 3, 224]},
                    model_inputs=[{"name": "x", "shape": [1, 3, 224], "layout": "NHWC"}],
                )
            self.assertIsNone(fmt_3d)
            self.assertIn("not rank-4", buf_non4d.getvalue())

        # 2. Dims is None emits warning for NHWC inputs (no silent drop)
        buf_no_dims = io.StringIO()
        with (
            patch.object(hailo_conv_mod, "Dims", None),
            contextlib.redirect_stdout(buf_no_dims),
        ):
            fmt_none = hailo_conv_mod.Converter._resolve_nhwc_net_input_format(
                net_input_shapes={"x": [1, 224, 224, 3]},
                model_inputs=None,
            )
        self.assertIsNone(fmt_none)
        self.assertIn("Dims is unavailable", buf_no_dims.getvalue())

        # 3. Signature skip & TypeError fallback log warnings for NHWC net_input_format
        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)
            cfg_path = cmon / "config.yaml"
            cfg_path.write_text("{}", encoding="utf-8")
            nhwc_onnx = cmon / "nhwc.onnx"
            g = helper.make_graph(
                [helper.make_node("Identity", ["x"], ["y"])],
                "nhwc",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 224, 224, 3])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 224, 224, 3])],
            )
            onnx.save(helper.make_model(g), str(nhwc_onnx))

            class RunnerNoFormatSig:
                def translate_onnx_model(
                    self,
                    model=None,
                    net_name="model",
                    start_node_names=None,
                    end_node_names=None,
                    net_input_shapes=None,
                ):
                    return None

                def save_har(self, path):
                    Path(path).write_bytes(b"HAR")

            buf_sig = io.StringIO()
            with (
                patch.object(hailo_conv_mod, "Dims", fake_dims),
                patch.object(hailo_conv_mod, "ClientRunner", return_value=RunnerNoFormatSig()),
                contextlib.redirect_stdout(buf_sig),
            ):
                conv = hailo_conv_mod.Converter(cfg_path)
                conv.cfg = {
                    "hardware": {"hw_arch": "hailo10h"},
                    "output": {"directory": str(cmon / "out_sig"), "name": "sig"},
                }
                conv.onnx2har(onnx_path=nhwc_onnx, output_har_path=cmon / "out_sig" / "sig.parsed.har")
            self.assertIn("does not support net_input_format", buf_sig.getvalue())

            class RunnerRejectsFormatKw:
                def translate_onnx_model(self, model=None, net_name="model", **kwargs):
                    if "net_input_format" in kwargs:
                        raise TypeError("unexpected keyword argument 'net_input_format'")

                def save_har(self, path):
                    Path(path).write_bytes(b"HAR")

            buf_rej = io.StringIO()
            with (
                patch.object(hailo_conv_mod, "Dims", fake_dims),
                patch.object(hailo_conv_mod, "ClientRunner", return_value=RunnerRejectsFormatKw()),
                contextlib.redirect_stdout(buf_rej),
            ):
                conv = hailo_conv_mod.Converter(cfg_path)
                conv.cfg = {
                    "hardware": {"hw_arch": "hailo10h"},
                    "output": {"directory": str(cmon / "out_rej"), "name": "rej"},
                }
                conv.onnx2har(onnx_path=nhwc_onnx, output_har_path=cmon / "out_rej" / "rej.parsed.har")
            self.assertIn("rejected net_input_format", buf_rej.getvalue())

            # 4. Unresolved dynamic H/W enriches translate_onnx_model failure with remediation context
            dyn_hw_onnx = cmon / "dyn_hw.onnx"
            g_dyn = helper.make_graph(
                [helper.make_node("Identity", ["x"], ["y"])],
                "dyn_hw",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 3, "H", "W"])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 3, "H", "W"])],
            )
            onnx.save(helper.make_model(g_dyn), str(dyn_hw_onnx))

            class RunnerFailsDyn:
                def translate_onnx_model(self, *args, **kwargs):
                    raise RuntimeError("dynamic spatial dim H unsupported")

            buf_dyn = io.StringIO()
            with (
                patch.object(hailo_conv_mod, "ClientRunner", return_value=RunnerFailsDyn()),
                contextlib.redirect_stdout(buf_dyn),
                self.assertRaises(ValueError) as ctx,
            ):
                conv = hailo_conv_mod.Converter(cfg_path)
                conv.cfg = {
                    "hardware": {"hw_arch": "hailo10h"},
                    "output": {"directory": str(cmon / "out_dyn"), "name": "dyn"},
                }
                conv.onnx2har(onnx_path=dyn_hw_onnx, output_har_path=cmon / "out_dyn" / "dyn.parsed.har")
            self.assertIn("unresolved dynamic non-batch dimensions", buf_dyn.getvalue())
            self.assertIn("parser.net_input_shapes", str(ctx.exception))
            self.assertIn("dynamic spatial dim H unsupported", str(ctx.exception))

        # 5. HailoAdapter.sync_config_with_inputs handles multi-input and clears stale net_input_shapes
        adapter = HailoAdapter()
        synced_multi = adapter.sync_config_with_inputs(
            {"parser": {"net_input_shapes": {"old": [1, 3, 16, 16]}}},
            "models/multi.onnx",
            [
                {"name": "a", "shape": [None, 3, 32, 32], "dtype": "float32"},
                {"name": "b", "shape": ["N", 32, 32, 3], "dtype": "float32"},
            ],
        )
        self.assertEqual(
            synced_multi["parser"]["net_input_shapes"],
            {"a": [1, 3, 32, 32], "b": [1, 32, 32, 3]},
        )
        self.assertEqual(synced_multi["model"]["inputs"][0]["layout"], "NCHW")
        self.assertEqual(synced_multi["model"]["inputs"][1]["layout"], "NHWC")

        synced_dyn_hw = adapter.sync_config_with_inputs(
            {"parser": {"net_input_shapes": {"old": [1, 3, 16, 16]}}},
            "models/dyn_hw.onnx",
            [{"name": "x", "shape": [None, 3, "H", "W"], "dtype": "float32"}],
        )
        self.assertNotIn("net_input_shapes", synced_dyn_hw["parser"])

    def test_hailo_on_model_uploaded_preserves_explicit_compression_level(self):
        from app.vendors.hailo import HailoAdapter

        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)

            class LocalHailo(HailoAdapter):
                @property
                def active_config_path(self) -> Path:
                    return cmon / "config.yaml"

            adapter = LocalHailo()
            small_profile = {"ok": True, "profile": {"params": {"total_params": 4_000_000}}}

            # Unset -> applies smart default 0 for <20M params
            self.assertEqual(
                adapter.on_model_uploaded({}, small_profile),
                {"optimize.flavor.compression_level": 0},
            )
            # Explicit None -> still unset -> applies smart default
            self.assertEqual(
                adapter.on_model_uploaded({"optimize": {"flavor": {"compression_level": None}}}, small_profile),
                {"optimize.flavor.compression_level": 0},
            )
            # Explicitly configured (e.g. template default 1 or user value 2) -> preserved (no override)
            self.assertEqual(
                adapter.on_model_uploaded({"optimize": {"flavor": {"compression_level": 1}}}, small_profile),
                {},
            )
            self.assertEqual(
                adapter.on_model_uploaded({"optimize": {"flavor": {"compression_level": 2}}}, small_profile),
                {},
            )

    def test_hailo15l_alls_and_override_validation_host_and_worker(self):
        from unittest.mock import MagicMock, patch
        from app.vendors.hailo import HailoAdapter, validate_hailo15l_script
        from vendor_containers.hailo.cmon.app import converter as hailo_conv_mod

        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)
            model_file = cmon / "m.onnx"
            model_file.write_bytes(b"ONNX")
            (cmon / "calibration").mkdir(parents=True, exist_ok=True)
            (cmon / "output").mkdir(parents=True, exist_ok=True)

            class LocalHailo(HailoAdapter):
                @property
                def active_config_path(self) -> Path:
                    return cmon / "config.yaml"

            adapter = LocalHailo()

            def _base_cfg(arch: str = "hailo15l", **extra_opt) -> dict:
                opt = {"flavor": {"optimization_level": 2, "compression_level": 1}, **extra_opt}
                return {
                    "hardware": {"hw_arch": arch},
                    "model": {"path": "m.onnx"},
                    "calibration": {"directory": "calibration/"},
                    "output": {"directory": "output/", "name": "model"},
                    "optimize": opt,
                }

            # 1. a16_w16 rejected on hailo15l (layer_overrides & .alls), allowed on hailo10h
            err_a16 = adapter.config_error(
                _base_cfg("hailo15l", layer_overrides=["quantization_param(conv1, precision_mode=a16_w16)"])
            )
            self.assertIsNotNone(err_a16)
            self.assertIn("a16_w16", err_a16)

            self.assertIsNone(
                adapter.config_error(
                    _base_cfg("hailo10h", layer_overrides=["quantization_param(conv1, precision_mode=a16_w16)"])
                )
            )

            alls_path = cmon / "bad.alls"
            alls_path.write_text(
                "resize(resize1, method=bilinear, pixels_mode=half_pixels)\n",
                encoding="utf-8",
            )
            err_resize = adapter.config_error(_base_cfg("hailo15l", model_script="bad.alls"))
            self.assertIsNotNone(err_resize)
            self.assertIn("half_pixels", err_resize)

            # Comments mentioning banned directives must be ignored
            alls_path.write_text(
                "# quantization_param(conv1, precision_mode=a16_w16)\n"
                "# resize(resize1, method=bilinear, pixels_mode=half_pixels)\n"
                "quantization_param(conv1, precision_mode=a16_w8, quantization_groups=[conv1, conv2])\n",
                encoding="utf-8",
            )
            self.assertIsNone(adapter.config_error(_base_cfg("hailo15l", model_script="bad.alls")))

            # 2. a16_w8 / a16_w4 missing quantization_groups, empty groups, wildcard, and disallowed layer names
            for bad_line in (
                "quantization_param(conv1, precision_mode=a16_w8)",
                "quantization_param(conv1, precision_mode=a16_w4, quantization_groups=[])",
                "quantization_param(*, precision_mode=a16_w8, quantization_groups=[conv1])",
                "quantization_param(softmax1, precision_mode=a16_w8, quantization_groups=[softmax1])",
            ):
                err = adapter.config_error(_base_cfg("hailo15l", layer_overrides=[bad_line]))
                self.assertIsNotNone(err, msg=f"Expected hailo15l error for {bad_line!r}")
                self.assertEqual(err, hailo_conv_mod.validate_hailo15l_script(bad_line, "hailo15l"))
                self.assertEqual(err, validate_hailo15l_script(bad_line, "hailo15l"))

            # 3. Worker enforces HAR layer-type restrictions before optimize()
            parsed_har = cmon / "output" / "model.parsed.har"
            parsed_har.write_bytes(b"PARSED")
            cfg_file = cmon / "config.yaml"
            cfg_file.write_text("{}", encoding="utf-8")

            fake_runner = MagicMock()
            fake_runner.get_hn_dict.return_value = {
                "layers": {
                    "my_pool": {"type": "pooling", "output_shape": [1, 8, 8, 32]},
                    "input_layer1": {"type": "input_layer", "output_shape": [1, 32, 32, 3]},
                }
            }
            with patch.object(hailo_conv_mod, "ClientRunner", return_value=fake_runner):
                conv = hailo_conv_mod.Converter(cfg_file)
                conv.cfg = _base_cfg(
                    "hailo15l",
                    layer_overrides=[
                        "quantization_param(my_pool, precision_mode=a16_w8, quantization_groups=[my_pool])"
                    ],
                )
                with self.assertRaises(ValueError) as ctx:
                    conv.optimize_har(input_har_path=parsed_har, output_har_path=cmon / "output" / "model.optimized.har")
            self.assertIn("pooling", str(ctx.exception))
            fake_runner.optimize.assert_not_called()

    def test_hailo_auto_alls_staging_zip_and_save_har_warning(self):
        import asyncio
        import contextlib
        import io
        import zipfile
        from unittest.mock import MagicMock, patch
        from app.api.downloads import build_history_download_response
        from app.core.history_db import init_db, record_conversion, stage_run_artifacts
        from app.vendors.hailo import HailoAdapter
        from vendor_containers.hailo.cmon.app import converter as hailo_conv_mod

        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)
            out_dir = cmon / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            hef_file = out_dir / "demo.hef"
            hef_file.write_bytes(b"HEF_BYTES")
            (out_dir / "demo.auto.alls").write_text("# auto default\n", encoding="utf-8")
            (out_dir / "net_custom.auto.alls").write_text("# auto named\n", encoding="utf-8")

            # 1. HailoAdapter.artifact_candidates includes both <out_name>.auto.alls and *.auto.alls
            adapter = HailoAdapter()
            primary, companion = adapter.artifact_candidates(out_dir, "demo", {})
            self.assertEqual(primary, [hef_file])
            self.assertIn(out_dir / "demo.auto.alls", companion)
            self.assertIn(out_dir / "net_custom.auto.alls", companion)

            # 2. stage_run_artifacts isolates *.auto.alls into output/runs/<run_id>/ and ZIP download includes them
            cfg = {"output": {"directory": "output", "name": "demo"}}
            art_name, staged_paths = stage_run_artifacts("hailo", cmon, cfg, "run_auto_1")
            self.assertEqual(art_name, "demo.hef")
            staged_names = {Path(p).name for p in staged_paths}
            self.assertIn("demo.hef", staged_names)
            self.assertIn("demo.auto.alls", staged_names)
            self.assertIn("net_custom.auto.alls", staged_names)

            db_path = cmon / "history.db"
            init_db(db_path=db_path)
            rec = record_conversion(
                vendor_slug="hailo",
                vendor_name="Hailo",
                original_model_name="demo.onnx",
                artifact_name=art_name,
                artifact_paths=staged_paths,
                settings_summary="hailo10h",
                io_details="{}",
                status="completed",
                db_path=db_path,
            )
            resp = build_history_download_response(rec["id"], db_path=db_path)
            self.assertEqual(resp.media_type, "application/zip")

            async def _read_stream(stream_resp) -> bytes:
                chunks: list[bytes] = []
                async for chunk in stream_resp.body_iterator:
                    chunks.append(chunk if isinstance(chunk, bytes) else chunk.encode("utf-8"))
                return b"".join(chunks)

            with zipfile.ZipFile(io.BytesIO(asyncio.run(_read_stream(resp))), "r") as zf:
                zip_names = set(zf.namelist())
            self.assertIn("demo.auto.alls", zip_names)
            self.assertIn("net_custom.auto.alls", zip_names)

            # 3. compile_har logs clear context when runner.save_har() fails while keeping .hef intact
            opt_har = out_dir / "demo.optimized.har"
            opt_har.write_bytes(b"OPT")
            cfg_file = cmon / "config.yaml"
            cfg_file.write_text("{}", encoding="utf-8")

            fake_runner = MagicMock()
            fake_runner.compile.return_value = b"NEW_HEF"
            fake_runner.save_har.side_effect = RuntimeError("disk full on compiled har")

            buf = io.StringIO()
            with (
                patch.object(hailo_conv_mod, "ClientRunner", return_value=fake_runner),
                patch.object(hailo_conv_mod.Converter, "profile_har", return_value=(None, None)),
                contextlib.redirect_stdout(buf),
            ):
                conv = hailo_conv_mod.Converter(cfg_file)
                conv.cfg = {
                    "hardware": {"hw_arch": "hailo10h"},
                    "compile": {"compiler_optimization_level": "max"},
                    "output": {"directory": str(out_dir), "name": "demo"},
                }
                produced_hef = conv.compile_har(input_har_path=opt_har, output_hef_path=hef_file)

            self.assertEqual(produced_hef.read_bytes(), b"NEW_HEF")
            warn_out = buf.getvalue()
            self.assertIn("Failed to save compiled HAR", warn_out)
            self.assertIn("RuntimeError: disk full on compiled har", warn_out)
            self.assertIn("keeping HEF output intact", warn_out)


class HailoNmsClassesTests(unittest.TestCase):
    def test_classes_field_and_validation(self):
        from app.vendors.hailo import validate_hailo_nms_config

        adapter = HailoAdapter()
        fields = {f["key"]: f for f in adapter.config_fields}
        self.assertIn("optimize.nms.classes", fields)
        cls_field = fields["optimize.nms.classes"]
        self.assertEqual(cls_field["label"], "Classes")
        self.assertTrue(cls_field["optional"])
        self.assertIsNone(cls_field["default"])
        self.assertEqual(
            cls_field["disabled_when"],
            fields["optimize.nms.nms_scores_th"]["disabled_when"],
        )

        # Valid: None, "", and integer >= 1
        self.assertIsNone(validate_hailo_nms_config({"meta_arch": "yolov8", "classes": None}))
        self.assertIsNone(validate_hailo_nms_config({"meta_arch": "yolov8", "classes": ""}))
        self.assertIsNone(validate_hailo_nms_config({"meta_arch": "yolov8", "classes": 80}))
        self.assertIsNone(validate_hailo_nms_config({"meta_arch": "yolov8", "classes": 1}))

        # Invalid: bool, float, 0, negative
        for bad in (True, False, 3.5, 0, -1, "abc"):
            self.assertIsNotNone(
                validate_hailo_nms_config({"meta_arch": "yolov8", "classes": bad}),
                f"Expected error for classes={bad!r}",
            )

    def test_classes_patch_alls_host_and_worker_parity(self):
        from app.vendors.hailo import patch_alls_nms_postprocess
        import converter as worker_conv

        base = "normalization1 = normalization([0, 0, 0], [255, 255, 255])"
        for patch_fn in (patch_alls_nms_postprocess, worker_conv.patch_alls_nms_postprocess):
            # Set classes -> appended
            out_set = patch_fn(
                base,
                {"meta_arch": "yolov8", "bbox_decoding_only": False, "nms_scores_th": 0.25, "classes": 20},
            )
            self.assertIn(
                "nms_postprocess(meta_arch=yolov8, engine=cpu, nms_scores_th=0.25, classes=20)",
                out_set,
            )

            # None / empty -> omitted
            for empty_val in (None, ""):
                out_empty = patch_fn(
                    base,
                    {"meta_arch": "yolov8", "bbox_decoding_only": False, "classes": empty_val},
                )
                self.assertIn("nms_postprocess(meta_arch=yolov8, engine=cpu)", out_empty)
                self.assertNotIn("classes=", out_empty)

    def test_build_effective_script_matches_worker_nms_output(self):
        adapter = HailoAdapter()
        cfg = {
            "hardware": {"hw_arch": "hailo10h"},
            "optimize": {
                "normalization": {"mode": "ui", "preset": "zero_one"},
                "flavor": {"optimization_level": 2, "compression_level": 1},
                "nms": {
                    "meta_arch": "yolov8",
                    "bbox_decoding_only": False,
                    "nms_scores_th": 0.2,
                    "nms_iou_th": 0.7,
                    "classes": 80,
                },
            },
        }
        preview = adapter.build_effective_script(cfg)
        self.assertIsNotNone(preview)
        expected_line = "nms_postprocess(meta_arch=yolov8, engine=cpu, nms_scores_th=0.2, nms_iou_th=0.7, classes=80)"
        self.assertIn(expected_line, preview["effective_text"])

        cfg["optimize"]["nms"] = {
            "meta_arch": "yolov5",
            "bbox_decoding_only": True,
            "nms_scores_th": 0.2,
            "nms_iou_th": 0.7,
            "classes": 20,
        }
        preview_decode = adapter.build_effective_script(cfg)
        self.assertIn(
            "nms_postprocess(meta_arch=yolov5, engine=cpu, bbox_decoding_only=True, classes=20)",
            preview_decode["effective_text"],
        )
        self.assertNotIn("nms_scores_th", preview_decode["effective_text"])


class HailoInputModificationsTests(unittest.TestCase):
    def test_fields_and_validation(self):
        from app.vendors.hailo import (
            HAILO_INPUT_CONVERSION_MODES,
            validate_hailo_input_conversion_config,
            validate_hailo_resize_config,
        )

        adapter = HailoAdapter()
        fields = {f["key"]: f for f in adapter.config_fields}
        for key in (
            "optimize.input_conversion.mode",
            "optimize.resize.enabled",
            "optimize.resize.height",
            "optimize.resize.width",
            "optimize.resize.method",
            "optimize.resize.engine",
        ):
            self.assertIn(key, fields)
            self.assertTrue(fields[key]["advanced"])
            self.assertEqual(fields[key]["section"], "Input Modifications")

        self.assertEqual(fields["optimize.input_conversion.mode"]["options"], list(HAILO_INPUT_CONVERSION_MODES))
        self.assertEqual(fields["optimize.resize.height"]["visible_when"], ("optimize.resize.enabled", True))
        self.assertEqual(fields["optimize.resize.width"]["visible_when"], ("optimize.resize.enabled", True))

        # Validation
        self.assertIsNone(validate_hailo_input_conversion_config({"mode": "none"}))
        self.assertIsNone(validate_hailo_input_conversion_config({"mode": "bgr_to_rgb"}))
        self.assertIsNotNone(validate_hailo_input_conversion_config({"mode": "bogus"}))

        self.assertIsNone(validate_hailo_resize_config({"enabled": False}))
        self.assertIsNone(
            validate_hailo_resize_config(
                {"enabled": True, "height": 720, "width": 1280, "method": "bilinear", "engine": "nn_core"}
            )
        )
        for bad_cfg in (
            {"enabled": True, "height": None, "width": 640},
            {"enabled": True, "height": 0, "width": 640},
            {"enabled": True, "height": -1, "width": 640},
            {"enabled": True, "height": True, "width": 640},
            {"enabled": True, "height": 480.5, "width": 640},
            {"enabled": True, "height": 480, "width": 0},
            {"enabled": True, "height": 480, "width": 640, "method": "cubic"},
            {"enabled": True, "height": 480, "width": 640, "engine": "gpu"},
        ):
            self.assertIsNotNone(validate_hailo_resize_config(bad_cfg), f"Expected error for {bad_cfg!r}")

    def test_reverse_script_order_in_place_replace_and_parity(self):
        from app.vendors.hailo import (
            patch_alls_input_conversion,
            patch_alls_normalization,
            patch_alls_resize,
        )
        import converter as worker_conv

        norm_cfg = {"mode": "ui", "preset": "zero_one"}
        resize_cfg = {"enabled": True, "height": 720, "width": 1280, "method": "bilinear", "engine": "nn_core"}
        ic_cfg = {"mode": "nv12_to_rgb"}

        def _apply(script, norm_fn, res_fn, ic_fn):
            s = norm_fn(script, norm_cfg)
            s = res_fn(s, resize_cfg)
            s = ic_fn(s, ic_cfg)
            return s

        host_out = _apply("", patch_alls_normalization, patch_alls_resize, patch_alls_input_conversion)
        worker_out = _apply(
            "",
            worker_conv.patch_alls_normalization,
            worker_conv.patch_alls_resize,
            worker_conv.patch_alls_input_conversion,
        )
        self.assertEqual(host_out, worker_out)

        norm_idx = host_out.index("normalization1 = normalization(")
        resize_idx = host_out.index(
            "resize1 = resize(resize_shapes=[720, 1280], resize_method=bilinear, engine=nn_core)"
        )
        ic_idx = host_out.index("input_conversion1 = input_conversion(nv12_to_rgb)")
        self.assertLess(norm_idx, resize_idx)
        self.assertLess(resize_idx, ic_idx)

        # Disabled / none leaves existing script untouched
        existing = (
            "normalization1 = normalization([0, 0, 0], [255, 255, 255])\n"
            "resize1 = resize(resize_shapes=[480, 640], resize_method=nearest_neighbor, engine=cpu)\n"
            "input_conversion1 = input_conversion(bgr_to_rgb)"
        )
        self.assertEqual(patch_alls_resize(existing, {"enabled": False}), existing)
        self.assertEqual(patch_alls_input_conversion(existing, {"mode": "none"}), existing)

        # Enabled replaces in place without duplicating
        replaced = patch_alls_resize(existing, resize_cfg)
        replaced = patch_alls_input_conversion(replaced, ic_cfg)
        self.assertEqual(replaced.count("resize("), 1)
        self.assertEqual(replaced.count("input_conversion("), 1)
        self.assertIn("resize_shapes=[720, 1280]", replaced)
        self.assertIn("input_conversion(nv12_to_rgb)", replaced)

        # build_effective_script matches worker ordering
        adapter = HailoAdapter()
        preview = adapter.build_effective_script(
            {
                "hardware": {"hw_arch": "hailo10h"},
                "optimize": {
                    "normalization": norm_cfg,
                    "resize": resize_cfg,
                    "input_conversion": ic_cfg,
                    "flavor": {"optimization_level": 2, "compression_level": 1},
                },
            }
        )
        text = preview["effective_text"]
        self.assertLess(text.index("normalization1"), text.index("resize1"))
        self.assertLess(text.index("resize1"), text.index("input_conversion1"))

    def test_prepare_calibration_overrides_hw_when_resize_enabled(self):
        from unittest.mock import patch

        adapter = HailoAdapter()
        cfg = {
            "hardware": {"hw_arch": "hailo10h"},
            "model": {"path": "models/test.onnx", "inputs": [{"name": "images", "shape": [1, 3, 640, 640], "dtype": "float32"}]},
            "calibration": {"directory": "calibration/", "preprocessing": {"resize_strategy": "letterbox"}},
            "optimize": {
                "resize": {"enabled": True, "height": 720, "width": 1280, "method": "bilinear", "engine": "nn_core"},
            },
        }
        with (
            patch(
                "app.core.calibration_pipeline.resolve_target_hw_dtype_and_layout",
                return_value=(640, 640, "float32", "NHWC"),
            ),
            patch("app.core.calibration_pipeline.generate_calibration_dataset", return_value=10) as mock_gen,
        ):
            count = adapter.prepare_calibration(cfg, dest_dir=Path("/tmp/fake_cal"))
        self.assertEqual(count, 10)
        self.assertEqual(mock_gen.call_args.kwargs["target_h"], 720)
        self.assertEqual(mock_gen.call_args.kwargs["target_w"], 1280)

    def test_input_conversion_color_format_sync_and_warning(self):
        from app.services.workspace import field_warning

        adapter = HailoAdapter()
        fields = {f["key"]: f for f in adapter.config_fields}
        ic_field = fields["optimize.input_conversion.mode"]
        cf_field = fields["calibration.preprocessing.color_format"]

        # Selecting bgr_to_rgb auto-sets color_format to bgr
        self.assertEqual(
            ic_field["on_change_updates"]("bgr_to_rgb"),
            {"calibration.preprocessing.color_format": "bgr"},
        )
        # Clearing / disabling resets color_format to rgb
        for val in ("", None, "none", "nv12_to_rgb", "yuy2_to_rgb"):
            self.assertEqual(
                ic_field["on_change_updates"](val),
                {"calibration.preprocessing.color_format": "rgb"},
            )

        # Mismatched bgr_to_rgb + rgb triggers warning on both fields
        mismatched = {
            "optimize": {"input_conversion": {"mode": "bgr_to_rgb"}},
            "calibration": {"preprocessing": {"color_format": "rgb"}},
        }
        warn_ic = field_warning(mismatched, ic_field)
        warn_cf = field_warning(mismatched, cf_field)
        self.assertIsNotNone(warn_ic)
        self.assertIn("swaps R/B", warn_ic)
        self.assertEqual(warn_ic, warn_cf)

        # Matching bgr_to_rgb + bgr clears warning
        matched = {
            "optimize": {"input_conversion": {"mode": "bgr_to_rgb"}},
            "calibration": {"preprocessing": {"color_format": "bgr"}},
        }
        self.assertIsNone(field_warning(matched, ic_field))
        self.assertIsNone(field_warning(matched, cf_field))

    def test_worker_optimize_stage_wires_input_modifications_and_preserves_alls(self):
        import numpy as np
        import yaml
        from unittest.mock import MagicMock, patch
        import converter as worker_conv

        with tempfile.TemporaryDirectory() as tmpdir:
            cmon = Path(tmpdir)
            out_dir = cmon / "output"
            cal_dir = cmon / "calibration"
            out_dir.mkdir(parents=True)
            cal_dir.mkdir(parents=True)

            parsed_har = out_dir / "demo.parsed.har"
            parsed_har.write_bytes(b"HAR")
            opt_har = out_dir / "demo.optimized.har"

            # Save resized calibration dataset (480x640, different from ONNX 640x640)
            calib_arr = np.zeros((4, 480, 640, 3), dtype=np.uint8)
            np.save(cal_dir / "data.npy", calib_arr)

            original_alls = "model_optimization_config(calibration, batch_size=2)\n"
            alls_file = cmon / "model_script.alls"
            alls_file.write_text(original_alls, encoding="utf-8")

            cfg = {
                "project": {"workdir": str(cmon)},
                "hardware": {"hw_arch": "hailo10h"},
                "calibration": {"directory": str(cal_dir)},
                "inputs": {"calibration": {"mode": "npy", "path": str(cal_dir / "data.npy")}},
                "output": {"directory": str(out_dir), "name": "demo"},
                "optimize": {
                    "model_script": str(alls_file),
                    "normalization": {"mode": "ui", "preset": "zero_one"},
                    "input_conversion": {"mode": "bgr_to_rgb"},
                    "resize": {
                        "enabled": True,
                        "height": 480,
                        "width": 640,
                        "method": "bilinear",
                        "engine": "nn_core",
                    },
                    "flavor": {"optimization_level": 2, "compression_level": 1},
                },
            }
            cfg_file = cmon / "config.yaml"
            cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            fake_runner = MagicMock()
            fake_runner.get_hn_dict.return_value = {"layers": {}}

            with (
                patch.object(worker_conv, "ClientRunner", return_value=fake_runner),
                patch.object(
                    worker_conv.Converter,
                    "_extract_har_io",
                    return_value=({"images": [1, 640, 640, 3]}, {"out": [1, 10]}),
                ),
            ):
                conv = worker_conv.Converter(cfg_file)
                conv.optimize_har(input_har_path=parsed_har, output_har_path=opt_har)

            # Assert load_model_script received reverse-execution order
            self.assertEqual(fake_runner.load_model_script.call_count, 1)
            loaded_script = fake_runner.load_model_script.call_args.args[0]
            norm_idx = loaded_script.index("normalization1 = normalization(")
            resize_idx = loaded_script.index(
                "resize1 = resize(resize_shapes=[480, 640], resize_method=bilinear, engine=nn_core)"
            )
            ic_idx = loaded_script.index("input_conversion1 = input_conversion(bgr_to_rgb)")
            self.assertLess(norm_idx, resize_idx)
            self.assertLess(resize_idx, ic_idx)

            # Byte-for-byte parity with HailoAdapter.build_effective_script
            adapter = HailoAdapter()
            with patch.object(HailoAdapter, "cmon_dir", new=cmon):
                preview = adapter.build_effective_script(cfg)
            self.assertEqual(loaded_script, preview["effective_text"])

            # Assert runner.optimize received the resized (4, 480, 640, 3) dataset
            self.assertEqual(fake_runner.optimize.call_count, 1)
            passed_ds = fake_runner.optimize.call_args.args[0]
            self.assertEqual(passed_ds.shape, (4, 480, 640, 3))

            # Assert .alls file on disk was NOT mutated
            self.assertEqual(alls_file.read_text(encoding="utf-8"), original_alls)


class HailoAdditionalAllsOptionsTests(unittest.TestCase):
    def test_template_defaults(self):
        adapter = HailoAdapter()
        tpl = yaml.safe_load(adapter.config_template_path.read_text(encoding="utf-8"))
        opt = tpl["optimize"]
        self.assertEqual(opt["calibration_params"], {"calibset_size": None, "batch_size": None})
        self.assertEqual(
            opt["compression_params"],
            {"auto_4bit_weights_ratio": 0.0, "auto_16bit_weights_ratio": 0.0},
        )
        self.assertEqual(opt["determinism"], {"enabled": False, "seed": 42})
        self.assertEqual(tpl["compile"]["resources"], {"max_utilization": None})

    def test_validation_rules(self):
        from app.vendors.hailo import (
            validate_hailo_calibration_params,
            validate_hailo_compression_params,
            validate_hailo_determinism_config,
            validate_hailo_resources_config,
        )

        # calibration_params
        self.assertIsNone(validate_hailo_calibration_params({"calibset_size": 64, "batch_size": 8}))
        for bad in (0, -1, True, 1.5):
            self.assertIsNotNone(validate_hailo_calibration_params({"calibset_size": bad, "batch_size": 8}))
            self.assertIsNotNone(validate_hailo_calibration_params({"calibset_size": 64, "batch_size": bad}))

        # compression_params
        self.assertIsNone(
            validate_hailo_compression_params(
                {"auto_4bit_weights_ratio": 0.25, "auto_16bit_weights_ratio": 0.0}
            )
        )
        self.assertIsNone(
            validate_hailo_compression_params(
                {"auto_4bit_weights_ratio": 0.0, "auto_16bit_weights_ratio": 1.0},
                hw_arch="hailo10h",
            )
        )
        # Mutual exclusion
        self.assertIsNotNone(
            validate_hailo_compression_params(
                {"auto_4bit_weights_ratio": 0.2, "auto_16bit_weights_ratio": 1.0}
            )
        )
        # hailo15l blocks 16-bit
        self.assertIsNotNone(
            validate_hailo_compression_params(
                {"auto_4bit_weights_ratio": 0.0, "auto_16bit_weights_ratio": 1.0},
                hw_arch="hailo15l",
            )
        )
        # Invalid 16-bit ratio
        self.assertIsNotNone(
            validate_hailo_compression_params(
                {"auto_4bit_weights_ratio": 0.0, "auto_16bit_weights_ratio": 0.5}
            )
        )

        # resources.max_utilization
        self.assertIsNone(validate_hailo_resources_config({"max_utilization": 0.75}))
        self.assertIsNone(validate_hailo_resources_config({"max_utilization": 1.0}))
        for bad in (0.0, -0.2, 1.01, True, "abc"):
            self.assertIsNotNone(validate_hailo_resources_config({"max_utilization": bad}))

        # determinism
        self.assertIsNone(validate_hailo_determinism_config({"enabled": False, "seed": -1}))
        self.assertIsNone(validate_hailo_determinism_config({"enabled": True, "seed": 0}))
        for bad in (-1, True, 3.5):
            self.assertIsNotNone(validate_hailo_determinism_config({"enabled": True, "seed": bad}))

    def test_patchers_parity_and_worker_e2e(self):
        import numpy as np
        from unittest.mock import MagicMock, patch
        import converter as worker_conv
        from app.vendors.hailo import (
            patch_alls_calibration_params,
            patch_alls_compression_params,
            patch_alls_determinism,
            reconcile_hailo_compile_script,
        )

        # Compression params omitted when both 0.0 and not in script
        self.assertEqual(
            patch_alls_compression_params(
                "normalization1 = normalization([0, 0, 0], [255, 255, 255])",
                {"auto_4bit_weights_ratio": 0.0, "auto_16bit_weights_ratio": 0.0},
            ),
            "normalization1 = normalization([0, 0, 0], [255, 255, 255])",
        )

        # Calibration params null/empty leaves uploaded .alls untouched (host/worker parity)
        existing_cal = "model_optimization_config(calibration, batch_size=2, calibset_size=1024)\n# keep"
        self.assertEqual(
            patch_alls_calibration_params(existing_cal, {"calibset_size": None, "batch_size": None}),
            existing_cal,
        )
        self.assertEqual(
            worker_conv.patch_alls_calibration_params(existing_cal, {"calibset_size": "", "batch_size": None}),
            existing_cal,
        )

        # model_optimization_flavor replaced in place (no duplicate), preserving comments
        from app.vendors.hailo import patch_alls_flavor
        existing_flavor = "# header\nmodel_optimization_flavor(optimization_level=0, compression_level=0)\n# footer"
        expected_flavor = "# header\nmodel_optimization_flavor(optimization_level=2, compression_level=1)\n# footer"
        self.assertEqual(
            patch_alls_flavor(existing_flavor, {"optimization_level": 2, "compression_level": 1}),
            expected_flavor,
        )
        self.assertEqual(
            worker_conv.patch_alls_flavor(existing_flavor, {"optimization_level": 2, "compression_level": 1}),
            expected_flavor,
        )

        # build_target_tag sets CUDA BASE_IMAGE for hailo only when GPU is available
        from app.services import sdks
        hailo_target = sdks.sdk_targets()["hailo"]
        with (
            patch.object(sdks, "_detected_package", return_value="hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl"),
            patch.object(sdks, "is_docker_gpu_available", return_value=True),
        ):
            _, gpu_args = sdks.build_target_tag(hailo_target)
        self.assertEqual(gpu_args.get("BASE_IMAGE"), "nvidia/cuda:12.5.1-cudnn-devel-ubuntu22.04")
        with (
            patch.object(sdks, "_detected_package", return_value="hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl"),
            patch.object(sdks, "is_docker_gpu_available", return_value=False),
        ):
            _, cpu_args = sdks.build_target_tag(hailo_target)
        self.assertNotIn("BASE_IMAGE", cpu_args)
        # Explicitly clear both uploaded ratios
        existing_comp = "model_optimization_config(compression_params, auto_4bit_weights_ratio=0.5)"
        self.assertEqual(
            patch_alls_compression_params(
                existing_comp,
                {"clear_uploaded_ratios": True, "auto_4bit_weights_ratio": 0.0, "auto_16bit_weights_ratio": 0.0},
            ),
            "model_optimization_config(compression_params, auto_4bit_weights_ratio=0, auto_16bit_weights_ratio=0)",
        )

        # Host/worker compile script parity & Performance Flow conflict handling
        for level in ("0", "1"):
            cfg_lvl = {"compiler_optimization_level": level, "resources": {"max_utilization": 0.8}}
            h = reconcile_hailo_compile_script("", cfg_lvl)
            w = worker_conv.reconcile_hailo_compile_script("", cfg_lvl)
            self.assertEqual(h["compile_script"], w["compile_script"])
            self.assertIn("resources_param(max_utilization=0.8)", h["compile_script"])

        # Omitted when max_utilization is None
        cfg_null = {"compiler_optimization_level": "1", "resources": {"max_utilization": None}}
        self.assertNotIn("resources_param", reconcile_hailo_compile_script("", cfg_null)["compile_script"])

        # Omitted (and conflicting line stripped) when compiler_optimization_level is 2 or max
        script_with_res = "resources_param(max_utilization=0.75)\n"
        adapter = HailoAdapter()
        for perf_lvl in ("2", "max"):
            cfg_perf = {"compiler_optimization_level": perf_lvl, "resources": {"max_utilization": 0.8}}
            h_perf = reconcile_hailo_compile_script(script_with_res, cfg_perf)
            w_perf = worker_conv.reconcile_hailo_compile_script(script_with_res, cfg_perf)
            self.assertEqual(h_perf["compile_script"], w_perf["compile_script"])
            self.assertNotIn("resources_param", h_perf["compile_script"])
            err = adapter.config_error(
                {
                    "hardware": {"hw_arch": "hailo10h"},
                    "model": {"path": "models/test.onnx"},
                    "output": {"directory": "output/", "name": "model"},
                    "compile": cfg_perf,
                }
            )
            self.assertIsNotNone(err)
            self.assertIn("Performance Flow", err)

        compile_cfg = {"compiler_optimization_level": "1", "resources": {"max_utilization": 0.8}}
        host_comp = reconcile_hailo_compile_script("", compile_cfg)
        worker_comp = worker_conv.reconcile_hailo_compile_script("", compile_cfg)
        self.assertEqual(host_comp["compile_script"], worker_comp["compile_script"])
        self.assertIn("resources_param(max_utilization=0.8)", host_comp["compile_script"])

        # End-to-end mocked ClientRunner optimize + compile
        with tempfile.TemporaryDirectory() as tmpdir:
            cmon = Path(tmpdir)
            out_dir = cmon / "output"
            cal_dir = cmon / "calibration"
            out_dir.mkdir(parents=True)
            cal_dir.mkdir(parents=True)
            parsed_har = out_dir / "demo.parsed.har"
            parsed_har.write_bytes(b"HAR")
            opt_har = out_dir / "demo.optimized.har"
            hef_file = out_dir / "demo.hef"
            np.save(cal_dir / "data.npy", np.zeros((2, 32, 32, 3), dtype=np.uint8))
            original_alls = "model_optimization_config(calibration, batch_size=2, calibset_size=16)\n"
            alls_file = cmon / "model_script.alls"
            alls_file.write_text(original_alls, encoding="utf-8")

            cfg = {
                "project": {"workdir": str(cmon)},
                "hardware": {"hw_arch": "hailo10h"},
                "calibration": {"directory": str(cal_dir)},
                "inputs": {"calibration": {"mode": "npy", "path": str(cal_dir / "data.npy")}},
                "output": {"directory": str(out_dir), "name": "demo"},
                "optimize": {
                    "model_script": str(alls_file),
                    "normalization": {"mode": "ui", "preset": "zero_one"},
                    "calibration_params": {"calibset_size": 128, "batch_size": 4},
                    "compression_params": {"auto_4bit_weights_ratio": 0.25, "auto_16bit_weights_ratio": 0.0},
                    "determinism": {"enabled": True, "seed": 7},
                    "flavor": {"optimization_level": 2, "compression_level": 1},
                },
                "compile": compile_cfg,
            }
            cfg_file = cmon / "config.yaml"
            cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            fake_runner = MagicMock()
            fake_runner.get_hn_dict.return_value = {"layers": {}}
            fake_runner.compile.return_value = b"HEF_BYTES"

            with (
                patch.object(worker_conv, "ClientRunner", return_value=fake_runner),
                patch.object(
                    worker_conv.Converter,
                    "_extract_har_io",
                    return_value=({"images": [1, 32, 32, 3]}, {"out": [1, 10]}),
                ),
                patch.object(worker_conv.Converter, "profile_har", return_value=(None, None)),
            ):
                conv = worker_conv.Converter(cfg_file)
                conv.optimize_har(input_har_path=parsed_har, output_har_path=opt_har)
                opt_har.write_bytes(b"OPT_HAR")
                conv.compile_har(input_har_path=opt_har, output_hef_path=hef_file)

            opt_script = fake_runner.load_model_script.call_args_list[0].args[0]
            comp_script = fake_runner.load_model_script.call_args_list[1].args[0]

            adapter = HailoAdapter()
            with patch.object(HailoAdapter, "cmon_dir", new=cmon):
                preview = adapter.build_effective_script(cfg)

            self.assertEqual(opt_script, preview["effective_text"])
            self.assertEqual(comp_script, preview["compile_script"])
            self.assertIn("model_optimization_config(calibration, batch_size=4, calibset_size=128)", opt_script)
            self.assertIn(
                "model_optimization_config(compression_params, auto_4bit_weights_ratio=0.25, auto_16bit_weights_ratio=0)",
                opt_script,
            )
            self.assertIn("set_seed(seed=7)", opt_script)
            self.assertIn("resources_param(max_utilization=0.8)", comp_script)
            self.assertEqual(alls_file.read_text(encoding="utf-8"), original_alls)


class HailoNmsConfigJsonTests(unittest.TestCase):
    def test_validate_nms_config_json_file(self):
        from app.vendors.hailo import validate_nms_config_json_file

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Valid JSON object
            valid = root / "nms.json"
            valid.write_text('{"nms_scores_th": 0.25, "nms_iou_th": 0.65}', encoding="utf-8")
            self.assertIsNone(validate_nms_config_json_file(valid))

            # Non-.json extension
            bad_ext = root / "nms.txt"
            bad_ext.write_text("{}", encoding="utf-8")
            self.assertIsNotNone(validate_nms_config_json_file(bad_ext))

            # Empty file
            empty = root / "empty.json"
            empty.write_text("   \n", encoding="utf-8")
            self.assertIsNotNone(validate_nms_config_json_file(empty))

            # Invalid JSON syntax
            bad_syntax = root / "bad.json"
            bad_syntax.write_text("{not valid json", encoding="utf-8")
            self.assertIsNotNone(validate_nms_config_json_file(bad_syntax))

            # Non-object top-level JSON
            array_json = root / "array.json"
            array_json.write_text("[1, 2, 3]", encoding="utf-8")
            self.assertIsNotNone(validate_nms_config_json_file(array_json))

            # Missing file
            self.assertIsNotNone(validate_nms_config_json_file(root / "missing.json"))

    def test_patch_alls_with_config_json_omits_inline_args_and_matches_worker(self):
        from unittest.mock import patch
        from vendor_containers.hailo.cmon.app import converter as worker_conv
        from app.services.workspace import is_field_disabled
        from app.vendors.hailo import patch_alls_nms_postprocess

        base = "# comment\nnms_postprocess(meta_arch=yolov5, engine=cpu, nms_scores_th=0.5)\n# end"
        nms_cfg = {
            "meta_arch": "yolov8",
            "config_json": "nms_config.json",
            "bbox_decoding_only": False,
            "nms_scores_th": 0.1,
            "nms_iou_th": 0.4,
            "classes": 80,
        }

        host_out = patch_alls_nms_postprocess(base, nms_cfg, config_json_path="/workspace/cmon/nms_config.json")
        worker_out = worker_conv.patch_alls_nms_postprocess(
            base, nms_cfg, config_json_path="/workspace/cmon/nms_config.json"
        )
        self.assertEqual(host_out, worker_out)
        self.assertEqual(
            host_out,
            '# comment\nnms_postprocess("/workspace/cmon/nms_config.json", meta_arch=yolov8, engine=cpu)\n# end',
        )
        self.assertNotIn("nms_scores_th", host_out)
        self.assertNotIn("nms_iou_th", host_out)
        self.assertNotIn("classes=", host_out)

        # With bbox_decoding_only=True
        nms_decode = {**nms_cfg, "bbox_decoding_only": True}
        self.assertIn(
            'nms_postprocess("/workspace/cmon/nms_config.json", meta_arch=yolov8, engine=cpu, bbox_decoding_only=True)',
            patch_alls_nms_postprocess(base, nms_decode, config_json_path="/workspace/cmon/nms_config.json"),
        )

        # Inline fields disabled when config_json is attached
        adapter = HailoAdapter()
        fields_by_key = {f["key"]: f for f in adapter.config_fields}
        cfg = {"optimize": {"nms": nms_cfg}}
        for k in ("optimize.nms.nms_scores_th", "optimize.nms.nms_iou_th", "optimize.nms.classes"):
            self.assertTrue(is_field_disabled(cfg, fields_by_key[k]))

        # build_effective_script resolves container path cleanly
        with tempfile.TemporaryDirectory() as tmpdir:
            cmon = Path(tmpdir)
            (cmon / "nms_config.json").write_text('{"nms_scores_th": 0.3}', encoding="utf-8")
            with patch.object(HailoAdapter, "cmon_dir", new=cmon):
                preview = adapter.build_effective_script(
                    {
                        "hardware": {"hw_arch": "hailo10h"},
                        "optimize": {
                            "normalization": {"mode": "ui", "preset": "zero_one"},
                            "flavor": {"optimization_level": 2, "compression_level": 1},
                            "nms": nms_cfg,
                        },
                    }
                )
            self.assertIn(
                'nms_postprocess("/workspace/cmon/nms_config.json", meta_arch=yolov8, engine=cpu)',
                preview["effective_text"],
            )


if __name__ == "__main__":
    unittest.main()
