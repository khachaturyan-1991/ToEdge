"""Unit tests for the Hailo Analytics workflow (no Hailo SDK or Docker daemon required)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

from fastapi import HTTPException
from fastapi.responses import FileResponse
from nicegui import Client, app, core, ui
from nicegui.page import page
import numpy as np
import onnx
from onnx import TensorProto, helper

from app.core.analytics import (
    AnalyticsJob,
    load_analytics_summary,
    run_vendor_analytics,
)
from app.core.config import load_config, save_config
from app.core.converter import get_export_lock
from app.core.history_db import init_db, list_conversions
from app.ui import pages
from app.vendors.hailo import HailoAdapter
from app.vendors.nxp import NxpAdapter
from vendor_containers.hailo.cmon.app import converter as hailo_converter_mod
from vendor_containers.hailo.cmon.app import main as hailo_main_mod


def _write_rgb_onnx(path: Path, shape: list[int] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    eff_shape = shape or [1, 3, 32, 32]
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, eff_shape)
    out = helper.make_tensor_value_info("output0", TensorProto.FLOAT, eff_shape)
    node = helper.make_node("Identity", ["images"], ["output0"])
    model = helper.make_model(helper.make_graph([node], "hailo_analytics_test", [inp], [out]))
    onnx.save(model, str(path))


class HailoAnalyticsAdapterTests(unittest.TestCase):
    def test_section_order_and_vendor_adapter_defaults(self):
        hailo = HailoAdapter()
        nxp = NxpAdapter()

        # Non-analytics vendor defaults
        self.assertFalse(nxp.supports_analytics)
        self.assertIsNone(nxp.analytics_docker_command(Path("/workspace/cmon/config.yaml")))
        self.assertIsNone(nxp.analytics_report_path({}))
        self.assertIsNone(nxp.analytics_summary_path({}))

        # Hailo basic (top-level) sections appear in exact order: Hardware -> Calibration -> Analytics (above Advanced)
        basic_fields = [f for f in hailo.config_fields if not f.get("advanced", False)]
        advanced_fields = [f for f in hailo.config_fields if f.get("advanced", False)]
        self.assertTrue(advanced_fields)

        basic_sections: list[str] = []
        for field in basic_fields:
            sec = field["section"]
            if not basic_sections or basic_sections[-1] != sec:
                basic_sections.append(sec)
        self.assertEqual(basic_sections, ["Hardware", "Calibration", "Analytics"])

        # Calibration section includes calibration.directory followed immediately by optimize.normalization.*
        calib_keys = [f["key"] for f in basic_fields if f["section"] == "Calibration"]
        self.assertEqual(
            calib_keys,
            [
                "calibration.directory",
                "optimize.normalization.preset",
                "optimize.normalization.mean",
                "optimize.normalization.std",
            ],
        )

        # Analytics section contains data_count, batch_size, and vendor-agnostic analytics_panel widget
        analytics_fields = [f for f in basic_fields if f["section"] == "Analytics"]
        self.assertEqual(
            [f["key"] for f in analytics_fields],
            ["analytics.data_count", "analytics.batch_size", "analytics.action"],
        )
        panel_spec = analytics_fields[2]
        self.assertEqual(panel_spec["type"], "analytics_panel")
        self.assertTrue(panel_spec.get("optional"))
        self.assertFalse(panel_spec.get("required", True))

        # Template includes default analytics settings
        tpl = load_config(str(hailo.config_template_path))
        self.assertEqual(tpl["analytics"], {"data_count": 16, "batch_size": 2})

    def test_config_error_validates_analytics_data_count_and_batch_size(self):
        hailo = HailoAdapter()
        base = {"hardware": {"hw_arch": "hailo10h"}}

        self.assertIsNone(
            hailo.config_error({**base, "analytics": {"data_count": 16, "batch_size": 2}})
        )
        self.assertIsNone(
            hailo.config_error({**base, "analytics": {"data_count": "32", "batch_size": 1}})
        )

        for bad_cfg in (
            {**base, "analytics": "not_a_dict"},
            {**base, "analytics": {"data_count": 0, "batch_size": 2}},
            {**base, "analytics": {"data_count": -4, "batch_size": 2}},
            {**base, "analytics": {"data_count": True, "batch_size": 2}},
            {**base, "analytics": {"data_count": 1.5, "batch_size": 2}},
            {**base, "analytics": {"data_count": "abc", "batch_size": 2}},
            {**base, "analytics": {"data_count": 16, "batch_size": 0}},
            {**base, "analytics": {"data_count": 16, "batch_size": -1}},
            {**base, "analytics": {"data_count": 16, "batch_size": False}},
        ):
            with self.subTest(bad_cfg=bad_cfg):
                err = hailo.config_error(bad_cfg)
                self.assertIsNotNone(err)
                self.assertIn("analytics", err)

    def test_analytics_docker_command_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmon_root = Path(tmp)

            class LocalHailo(HailoAdapter):
                @property
                def active_config_path(self) -> Path:
                    return cmon_root / "config.yaml"

            adapter = LocalHailo()
            self.assertTrue(adapter.supports_analytics)
            cfg_arg = Path("/workspace/cmon/output/.jobs/analytics_123/config.yaml")
            self.assertEqual(
                adapter.analytics_docker_command(cfg_arg),
                [
                    "python3",
                    "-m",
                    "app.convert",
                    "--config",
                    "/workspace/cmon/output/.jobs/analytics_123/config.yaml",
                    "--analyze-only",
                ],
            )

            self.assertEqual(
                adapter.analytics_report_path({}),
                cmon_root / "output" / "analytics_report.html",
            )
            self.assertEqual(
                adapter.analytics_summary_path({}),
                cmon_root / "output" / "analytics_summary.json",
            )
            self.assertEqual(
                adapter.analytics_report_path({"output": {"directory": "custom_out"}}),
                cmon_root / "custom_out" / "analytics_report.html",
            )
            self.assertEqual(
                adapter.analytics_summary_path({"output": {"directory": "custom_out"}}),
                cmon_root / "custom_out" / "analytics_summary.json",
            )

            with self.assertRaises(ValueError):
                adapter.analytics_report_path({"output": {"directory": "../../outside"}})
            with self.assertRaises(ValueError):
                adapter.analytics_summary_path({"output": {"directory": "../../outside"}})


class HailoWorkerRunAnalyticsTests(unittest.TestCase):
    def test_run_analytics_clamps_counts_skips_compile_invokes_profiler_and_writes_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            onnx_file = work_root / "models" / "detector.onnx"
            _write_rgb_onnx(onnx_file, [1, 3, 32, 32])

            calib_dir = work_root / "calibration"
            calib_dir.mkdir(parents=True, exist_ok=True)
            calib_npy = calib_dir / "data.npy"
            # Only 6 samples available -> requested data_count=16, batch_size=8 must clamp to 6 and 6
            np.save(calib_npy, np.zeros((6, 32, 32, 3), dtype=np.uint8))

            alls_file = work_root / "model_script.alls"
            alls_file.write_text(
                "normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])\n",
                encoding="utf-8",
            )

            out_dir = work_root / "output"
            cfg = {
                "project": {"workdir": str(work_root)},
                "hardware": {"hw_arch": "hailo10h"},
                "model": {
                    "path": "models/detector.onnx",
                    "inputs": [{"name": "images", "shape": [1, 3, 32, 32], "dtype": "float32"}],
                },
                "calibration": {"directory": "calibration/"},
                "optimize": {
                    "model_script": "model_script.alls",
                    "normalization": {
                        "preset": "imagenet",
                        "mean": [123.675, 116.28, 103.53],
                        "std": [58.395, 57.12, 57.375],
                    },
                    "flavor": {"optimization_level": 2, "compression_level": 1},
                },
                "analytics": {"data_count": 16, "batch_size": 8},
                "output": {"directory": "output", "name": "detector"},
            }

            fake_runner = MagicMock()
            fake_runner.get_hn_dict.return_value = {
                "layers": {
                    "input_layer1": {
                        "type": "input_layer",
                        "output_shapes": [[-1, 32, 32, 3]],
                        "snr_db": 42.0,
                    },
                    "conv_sensitive": {
                        "type": "conv",
                        "output_shapes": [[-1, 16, 16, 32]],
                        "noise": {"snr_db": 8.42},
                    },
                    "conv_worst": {
                        "type": "conv",
                        "output_shapes": [[-1, 8, 8, 64]],
                        "snr_db": 5.15,
                    },
                    "conv_good": {
                        "type": "conv",
                        "output_shapes": [[-1, 8, 8, 64]],
                        "snr_db": 19.3,
                        "is_output": True,
                    },
                }
            }

            def _fake_save_har(har_path_str: str) -> None:
                Path(har_path_str).write_bytes(b"HAR_STUB")

            fake_runner.save_har.side_effect = _fake_save_har
            fake_runner_cls = MagicMock(return_value=fake_runner)

            def _fake_subprocess_run(cmd, check=False, **kwargs):
                self.assertTrue(check)
                self.assertEqual(cmd[:2], ["hailo", "profiler"])
                self.assertEqual(cmd[3], "--out-path")
                Path(cmd[4]).write_text("<html><body>Hailo Profiler Report</body></html>", encoding="utf-8")
                return Mock(returncode=0)

            with (
                patch.object(hailo_converter_mod, "ClientRunner", fake_runner_cls),
                patch.object(hailo_converter_mod.subprocess, "run", side_effect=_fake_subprocess_run) as mock_sub,
            ):
                conv = hailo_converter_mod.Converter(cfg)
                report_path = conv.run_analytics()

            expected_report = out_dir / "analytics_report.html"
            expected_summary = out_dir / "analytics_summary.json"
            expected_opt_har = out_dir / "detector.optimized.har"

            self.assertEqual(report_path, expected_report)
            self.assertTrue(expected_report.is_file())
            self.assertTrue(expected_summary.is_file())
            self.assertFalse((out_dir / "detector.hef").exists())

            # Verify compile() was never called
            fake_runner.compile.assert_not_called()

            # Verify analyze_noise received clamped data_count=6 and batch_size=6
            fake_runner.analyze_noise.assert_called_once_with(
                str(calib_npy),
                batch_size=6,
                data_count=6,
            )

            # Verify hailo profiler CLI invocation
            mock_sub.assert_called_once_with(
                ["hailo", "profiler", str(expected_opt_har), "--out-path", str(expected_report)],
                check=True,
            )

            # Verify on-disk .alls was NOT mutated by in-memory normalization patching
            self.assertIn(
                "[0.0, 0.0, 0.0], [255.0, 255.0, 255.0]",
                alls_file.read_text(encoding="utf-8"),
            )
            loaded_script = fake_runner.load_model_script.call_args.args[0]
            self.assertIn("123.675", loaded_script)

            # Verify analytics_summary.json schema & ascending low_snr_layers sort
            summary = json.loads(expected_summary.read_text(encoding="utf-8"))
            self.assertEqual(summary["model_name"], "detector")
            self.assertEqual(summary["data_count"], 6)
            self.assertEqual(summary["batch_size"], 6)
            self.assertEqual(summary["report_file"], "analytics_report.html")
            self.assertEqual(summary["low_snr_threshold_db"], 10.0)
            self.assertEqual(summary["total_layers"], 4)
            self.assertEqual(
                summary["low_snr_layers"],
                [
                    {"name": "conv_worst", "snr_db": 5.15},
                    {"name": "conv_sensitive", "snr_db": 8.42},
                ],
            )
            self.assertNotIn("note", summary)

    def test_run_analytics_graceful_snr_fallback_and_cli_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            onnx_file = work_root / "models" / "m.onnx"
            _write_rgb_onnx(onnx_file, [1, 3, 16, 16])
            calib_dir = work_root / "calibration"
            calib_dir.mkdir(parents=True, exist_ok=True)
            np.save(calib_dir / "data.npy", np.zeros((4, 16, 16, 3), dtype=np.uint8))

            cfg_file = work_root / "config.yaml"
            save_config(
                {
                    "project": {"workdir": str(work_root)},
                    "hardware": {"hw_arch": "hailo8"},
                    "model": {"path": "models/m.onnx"},
                    "calibration": {"directory": "calibration/"},
                    "analytics": {"data_count": 4, "batch_size": 2},
                    "output": {"directory": "output", "name": "m"},
                },
                str(cfg_file),
            )

            fake_runner = MagicMock()
            fake_runner.get_hn_dict.return_value = {"layers": {"l1": {"type": "conv"}}}
            fake_runner.profile.return_value = None
            fake_runner.save_har.side_effect = lambda p: Path(p).write_bytes(b"HAR")

            with (
                patch.object(hailo_converter_mod, "ClientRunner", MagicMock(return_value=fake_runner)),
                patch.object(
                    hailo_converter_mod.subprocess,
                    "run",
                    side_effect=lambda cmd, check=False, **kw: Path(cmd[4]).write_text("<html/>", encoding="utf-8"),
                ),
                patch("sys.argv", ["main.py", "--config", str(cfg_file), "--analyze-only"]),
            ):
                hailo_main_mod.main()

            fake_runner.compile.assert_not_called()
            summary = json.loads((work_root / "output" / "analytics_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["low_snr_layers"], [])
            self.assertIn("note", summary)


class AnalyticsJobAndRouteTests(unittest.IsolatedAsyncioTestCase):
    def test_analytics_job_promotes_report_respects_lock_and_does_not_pollute_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cmon_dir = root / "hailo_cmon"
            cmon_dir.mkdir(parents=True, exist_ok=True)
            db_path = root / "history.db"
            init_db(db_path)

            class IsolatedHailo(HailoAdapter):
                @property
                def active_config_path(self) -> Path:
                    return cmon_dir / "config.yaml"

            adapter = IsolatedHailo()
            _write_rgb_onnx(cmon_dir / "models" / "net.onnx", [1, 3, 32, 32])

            cfg = {
                "hardware": {"hw_arch": "hailo10h"},
                "model": {"path": "models/net.onnx"},
                "calibration": {"directory": "calibration/"},
                "analytics": {"data_count": 8, "batch_size": 2},
                "output": {"directory": "output/", "name": "net"},
            }

            # 1. Missing calibration data fails cleanly before launching Docker
            no_cal_factory = Mock()
            job_missing_cal = AnalyticsJob("hailo", cfg)
            job_missing_cal.start(adapter, runner_factory=no_cal_factory, image_checker=lambda _: None)
            self.assertEqual(job_missing_cal.status, "failed")
            self.assertIn("Calibration data not found", job_missing_cal.error)
            no_cal_factory.assert_not_called()

            # 2. Populate calibration data; held export lock blocks concurrent AnalyticsJob
            (cmon_dir / "calibration").mkdir(parents=True, exist_ok=True)
            np.save(cmon_dir / "calibration" / "data.npy", np.zeros((8, 32, 32, 3), dtype=np.uint8))

            lock = get_export_lock("hailo")
            self.assertTrue(lock.acquire(blocking=False))
            try:
                locked_factory = Mock()
                job_locked = AnalyticsJob("hailo", cfg)
                job_locked.start(adapter, runner_factory=locked_factory, image_checker=lambda _: None)
                self.assertEqual(job_locked.status, "failed")
                self.assertIn("already running", job_locked.error)
                locked_factory.assert_not_called()
            finally:
                lock.release()

            # 3. Successful mocked DockerRunner run promotes report & summary without creating history rows
            streamed_lines: list[str] = []
            runner = Mock()

            def _fake_run_container(image, **kwargs):
                cmd = kwargs["command"]
                self.assertEqual(cmd[-1], "--analyze-only")
                container_cfg_rel = Path(cmd[cmd.index("--config") + 1]).relative_to("/workspace/cmon")
                snap_cfg = load_config(str(cmon_dir / container_cfg_rel))
                run_out = cmon_dir / snap_cfg["output"]["directory"]
                run_out.mkdir(parents=True, exist_ok=True)
                (run_out / "analytics_report.html").write_text(
                    "<!doctype html><html><body>Mock Hailo Profiler</body></html>",
                    encoding="utf-8",
                )
                (run_out / "analytics_summary.json").write_text(
                    json.dumps(
                        {
                            "model_name": "net",
                            "generated_at": "2026-12-10T12:00:00+00:00",
                            "data_count": 8,
                            "batch_size": 2,
                            "report_file": "analytics_report.html",
                            "low_snr_threshold_db": 10.0,
                            "low_snr_layers": [{"name": "conv_head", "snr_db": 7.3}],
                            "total_layers": 18,
                        }
                    ),
                    encoding="utf-8",
                )
                return "analytics-cid-1"

            runner.run_container.side_effect = _fake_run_container
            runner.stream_logs.return_value = [b"Analyzing layer SNR...\n", b"Report ready.\n"]
            runner.wait.return_value = 0

            with patch.dict(os.environ, {"TOEDGE_HISTORY_DB": str(db_path)}):
                job = run_vendor_analytics(
                    adapter,
                    cfg,
                    on_log=streamed_lines.append,
                    runner_factory=lambda: runner,
                    image_checker=lambda _: None,
                )
                self.assertEqual(job.status, "completed", msg=job.error)
                self.assertEqual(job.report_path, cmon_dir / "output" / "analytics_report.html")
                self.assertTrue(job.report_path.is_file())
                self.assertIn("Analyzing layer SNR...", "".join(streamed_lines))
                self.assertEqual(list_conversions(db_path=db_path), [])

            loaded = load_analytics_summary(adapter, cfg)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["low_snr_layers"], [{"name": "conv_head", "snr_db": 7.3}])

            # Corrupt JSON returns None safely
            (cmon_dir / "output" / "analytics_summary.json").write_text("{corrupt", encoding="utf-8")
            self.assertIsNone(load_analytics_summary(adapter, cfg))

    async def test_analytics_report_route_and_vendor_ui_panel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cmon_dir = root / "hailo_cmon"
            cmon_dir.mkdir(parents=True, exist_ok=True)
            outside_html = root / "secret.html"
            outside_html.write_text("<html>outside</html>", encoding="utf-8")

            class RouteHailo(HailoAdapter):
                @property
                def active_config_path(self) -> Path:
                    return cmon_dir / "config.yaml"

            adapter = RouteHailo()
            _write_rgb_onnx(cmon_dir / "models" / "m.onnx", [1, 3, 32, 32])
            (cmon_dir / "calibration").mkdir(parents=True, exist_ok=True)
            np.save(cmon_dir / "calibration" / "data.npy", np.zeros((4, 32, 32, 3), dtype=np.uint8))

            save_config(
                {
                    "hardware": {"hw_arch": "hailo10h"},
                    "model": {
                        "path": "models/m.onnx",
                        "inputs": [{"name": "images", "shape": [1, 3, 32, 32], "dtype": "float32"}],
                    },
                    "calibration": {"directory": "calibration/"},
                    "analytics": {"data_count": 4, "batch_size": 2},
                    "output": {"directory": "output/", "name": "m"},
                },
                str(adapter.active_config_path),
            )

            h_info = dict(pages.VENDORS["hailo"], adapter=adapter, enabled=True)
            with patch.dict(pages.VENDORS, hailo=h_info):
                # 1. Unsupported vendor (nxp) and unknown vendor -> 404
                with self.assertRaises(HTTPException) as ctx_nxp:
                    pages.get_vendor_analytics_report("nxp")
                self.assertEqual(ctx_nxp.exception.status_code, 404)

                with self.assertRaises(HTTPException) as ctx_unknown:
                    pages.get_vendor_analytics_report("nonexistent")
                self.assertEqual(ctx_unknown.exception.status_code, 404)

                # 2. Missing report file -> 404
                with self.assertRaises(HTTPException) as ctx_missing:
                    pages.get_vendor_analytics_report("hailo")
                self.assertEqual(ctx_missing.exception.status_code, 404)

                # 3. Write report + summary -> route returns 200 text/html FileResponse
                out_dir = cmon_dir / "output"
                out_dir.mkdir(parents=True, exist_ok=True)
                report_file = out_dir / "analytics_report.html"
                report_file.write_text("<html><body>Interactive SNR Report</body></html>", encoding="utf-8")
                (out_dir / "analytics_summary.json").write_text(
                    json.dumps(
                        {
                            "model_name": "m",
                            "generated_at": "2026-12-10T12:15:00+00:00",
                            "data_count": 4,
                            "batch_size": 2,
                            "report_file": "analytics_report.html",
                            "low_snr_threshold_db": 10.0,
                            "low_snr_layers": [{"name": "conv23", "snr_db": 6.8}],
                            "total_layers": 12,
                        }
                    ),
                    encoding="utf-8",
                )

                resp = pages.get_vendor_analytics_report("hailo")
                self.assertIsInstance(resp, FileResponse)
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.media_type, "text/html")
                self.assertEqual(Path(resp.path), report_file.resolve())

                # Verify route is registered on NiceGUI's FastAPI `app`
                route_paths = {getattr(r, "path", None) for r in app.routes}
                self.assertIn("/api/vendor/{slug}/analytics-report", route_paths)

                # 4. Path traversal in config.yaml -> rejected with 403
                save_config(
                    {
                        "hardware": {"hw_arch": "hailo10h"},
                        "output": {"directory": "../", "name": "m"},
                    },
                    str(adapter.active_config_path),
                )
                with self.assertRaises(HTTPException) as ctx_traversal:
                    pages.get_vendor_analytics_report("hailo")
                self.assertEqual(ctx_traversal.exception.status_code, 403)

                # Symlink inside output/ pointing outside cmon_dir -> rejected with 403
                report_file.unlink()
                report_file.symlink_to(outside_html)
                save_config(
                    {
                        "hardware": {"hw_arch": "hailo10h"},
                        "model": {
                            "path": "models/m.onnx",
                            "inputs": [{"name": "images", "shape": [1, 3, 32, 32], "dtype": "float32"}],
                        },
                        "calibration": {"directory": "calibration/"},
                        "analytics": {"data_count": 4, "batch_size": 2},
                        "output": {"directory": "output/", "name": "m"},
                    },
                    str(adapter.active_config_path),
                )
                with self.assertRaises(HTTPException) as ctx_symlink:
                    pages.get_vendor_analytics_report("hailo")
                self.assertEqual(ctx_symlink.exception.status_code, 403)

                # Restore real report file and verify vendor_config_page UI state & SNR pill rendering
                report_file.unlink()
                report_file.write_text("<html><body>Interactive SNR Report</body></html>", encoding="utf-8")

                with (
                    patch.object(core, "loop", asyncio.get_running_loop()),
                    patch.object(pages, "check_vendor_image", return_value=None),
                    patch.object(pages.ui, "timer"),
                ):
                    with Client(page("/_test_hailo_analytics"), request=None) as temp_client:
                        with ui.column():
                            pages.vendor_config_page("hailo")
                        run_btn = next(
                            e for e in temp_client.elements.values()
                            if isinstance(e, ui.button) and e.text == "Run Analysis"
                        )
                        open_btn = next(
                            e for e in temp_client.elements.values()
                            if isinstance(e, ui.button) and e.text == "Open Report"
                        )
                        self.assertTrue(run_btn.enabled)
                        self.assertTrue(open_btn.enabled)
                        self.assertEqual(open_btn._props.get("href"), "/api/vendor/hailo/analytics-report")
                        self.assertEqual(open_btn._props.get("target"), "_blank")
                        pill_texts = [e.text for e in temp_client.elements.values() if isinstance(e, ui.label)]
                        self.assertTrue(any("conv23: 6.8 dB" in t for t in pill_texts))
                    await asyncio.sleep(0.02)
                    temp_client.delete()


if __name__ == "__main__":
    unittest.main()
