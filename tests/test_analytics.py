"""Unit tests for Hailo and AIMET-ONNX quantization sensitivity analytics (no SDKs or Docker required)."""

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
from app.core.onnx_profiler import onnx_docker_image
from app.ui import pages
from app.vendors.deepx import DeepxAdapter
from app.vendors.hailo import HailoAdapter
from app.vendors.nxp import NxpAdapter
from app.vendors.qaihub import QaiHubAdapter
from app.vendors.qualcomm import QualcommAdapter
from vendor_containers.hailo.cmon.app import converter as hailo_converter_mod
from vendor_containers.hailo.cmon.app import main as hailo_main_mod
from vendor_containers.onnx.cmon.app import sensitivity as onnx_sensitivity_mod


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
        qaihub = QaiHubAdapter()

        # Non-analytics vendor defaults
        self.assertFalse(qaihub.supports_analytics)
        self.assertIsNone(qaihub.analytics_docker_command(Path("/workspace/cmon/config.yaml")))
        self.assertIsNone(qaihub.analytics_report_path({}))
        self.assertIsNone(qaihub.analytics_summary_path({}))

        # Hailo basic (top-level) sections appear in exact order: Hardware -> Calibration -> Analytics (above Advanced)
        basic_fields = [f for f in hailo.config_fields if not f.get("advanced", False)]
        advanced_fields = [f for f in hailo.config_fields if f.get("advanced", False)]
        self.assertTrue(advanced_fields)

        basic_sections: list[str] = []
        for field in basic_fields:
            sec = field["section"]
            if not basic_sections or basic_sections[-1] != sec:
                basic_sections.append(sec)
        self.assertEqual(
            basic_sections,
            ["Hardware", "Calibration", "Image Preprocessing", "Calibration", "Analytics", "Output"],
        )

        # Calibration section includes calibration.directory and optimize.normalization.*;
        # Image Preprocessing section includes calibration.preprocessing.*
        calib_keys = [f["key"] for f in basic_fields if f["section"] == "Calibration"]
        self.assertEqual(
            calib_keys,
            [
                "calibration.directory",
                "optimize.normalization.mode",
                "optimize.normalization.preset",
                "optimize.normalization.mean",
                "optimize.normalization.std",
            ],
        )
        prep_keys = [f["key"] for f in basic_fields if f["section"] == "Image Preprocessing"]
        self.assertEqual(
            prep_keys,
            [
                "calibration.preprocessing.resize_strategy",
                "calibration.preprocessing.interpolation",
                "calibration.preprocessing.pad_value",
                "calibration.preprocessing.pad_position",
                "calibration.preprocessing.color_format",
            ],
        )

        # Analytics section contains data_count, batch_size, and vendor-agnostic analytics_panel widget
        analytics_fields = [f for f in basic_fields if f["section"] == "Analytics"]
        self.assertEqual(
            [f["key"] for f in analytics_fields],
            ["analytics.data_count", "analytics.dataset_directory", "analytics.batch_size", "analytics.action"],
        )
        panel_spec = analytics_fields[-1]
        self.assertEqual(panel_spec["type"], "analytics_panel")
        self.assertTrue(panel_spec.get("optional"))
        self.assertFalse(panel_spec.get("required", True))

        # Template includes default analytics settings
        tpl = load_config(str(hailo.config_template_path))
        self.assertEqual(tpl["analytics"], {"data_count": 64, "batch_size": 2, "dataset_directory": ""})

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
                    },
                    "conv_sensitive": {
                        "type": "conv",
                        "output_shapes": [[-1, 16, 16, 32]],
                    },
                    "conv_worst": {
                        "type": "conv",
                        "output_shapes": [[-1, 8, 8, 64]],
                    },
                    "conv_good": {
                        "type": "conv",
                        "output_shapes": [[-1, 8, 8, 64]],
                        "is_output": True,
                    },
                }
            }
            fake_runner.get_params_statistics.return_value = {
                "detector/conv_sensitive/layer_noise_analysis/noise_results/conv_good": np.array([8.42]),
                "detector/conv_worst/layer_noise_analysis/noise_results/conv_good": [5.15],
                "detector/conv_good/layer_noise_analysis/noise_results/conv_good": 19.3,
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
            self.assertEqual(summary["analyzed_layers"], 3)
            self.assertEqual(summary["coverage_status"], "complete")
            self.assertEqual(summary["output_layers"], ["conv_good"])
            self.assertEqual(summary["hw_arch"], "hailo10h")
            self.assertIsNotNone(summary["model_sha256"])
            self.assertIsNotNone(summary["calibration_sha256"])
            self.assertIsNotNone(summary["effective_script_sha256"])
            self.assertEqual(
                summary["low_snr_layers"],
                [
                    {
                        "name": "conv_worst",
                        "snr_db": 5.15,
                        "worst_output": "conv_good",
                        "per_output_snr": {"conv_good": 5.15},
                        "layer_type": "conv",
                    },
                    {
                        "name": "conv_sensitive",
                        "snr_db": 8.42,
                        "worst_output": "conv_good",
                        "per_output_snr": {"conv_good": 8.42},
                        "layer_type": "conv",
                    },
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
            self.assertIn("run_identity", loaded)
            self.assertEqual(loaded["run_identity"]["vendor"], "hailo")
            self.assertEqual(loaded["run_identity"]["target_arch"], "hailo10h")

            from app.core.analytics import load_analytics_state

            fresh_state = load_analytics_state(adapter, cfg)
            self.assertFalse(fresh_state["is_stale"], msg=fresh_state["stale_reasons"])
            self.assertEqual(fresh_state["stale_reasons"], [])

            stale_state = load_analytics_state(adapter, {**cfg, "hardware": {"hw_arch": "hailo15l"}})
            self.assertTrue(stale_state["is_stale"])
            self.assertIn("Target architecture changed", stale_state["stale_reasons"])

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
                # 1. Unsupported vendor (qaihub) and unknown vendor -> 404
                with self.assertRaises(HTTPException) as ctx_qaihub:
                    pages.get_vendor_analytics_report("qaihub")
                self.assertEqual(ctx_qaihub.exception.status_code, 404)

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
                from app.core.analytics import build_analytics_run_identity

                route_cfg = load_config(str(adapter.active_config_path))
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
                            "coverage_status": "complete",
                            "analyzed_layers": 10,
                            "run_identity": build_analytics_run_identity(adapter, route_cfg),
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
                    temp_client = Client(page("/_test_hailo_analytics"), request=None)
                    try:
                        with temp_client:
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
                    finally:
                        temp_client.delete()


class OnnxQuantSensitivityTests(unittest.IsolatedAsyncioTestCase):
    def test_onnx_analytics_adapters_sections_validation_and_vendor_isolation(self):
        expected_onnx_img = onnx_docker_image()

        # Hailo keeps its own native SDK image; QaiHub keeps supports_analytics=False
        hailo = HailoAdapter()
        self.assertTrue(hailo.supports_analytics)
        self.assertEqual(hailo.analytics_docker_image(), hailo.docker_image())
        self.assertIsNone(hailo.analytics_image_requirement_label())

        qaihub = QaiHubAdapter()
        self.assertFalse(qaihub.supports_analytics)
        self.assertIsNone(qaihub.analytics_image_requirement_label())

        vendor_cases = (
            ("qualcomm", QualcommAdapter, ["Calibration", "Image Preprocessing", "Analytics", "Output"], {}),
            ("nxp", NxpAdapter, ["Target", "Calibration", "Image Preprocessing", "Analytics", "Output"], {"target": {"soc": "imx95"}}),
            ("deepx", DeepxAdapter, ["Target", "Calibration", "Image Preprocessing", "Analytics", "Output"], {"target": {"npu": "DX-M1"}}),
        )
        for slug, adapter_cls, expected_basic_sections, base_cfg in vendor_cases:
            with self.subTest(vendor=slug), tempfile.TemporaryDirectory() as tmp:
                cmon_root = Path(tmp)

                class LocalAdapter(adapter_cls):
                    @property
                    def active_config_path(self) -> Path:
                        return cmon_root / "config.yaml"

                adapter = LocalAdapter()
                self.assertTrue(adapter.supports_analytics)
                self.assertEqual(adapter.analytics_docker_image(), expected_onnx_img)
                self.assertEqual(
                    adapter.analytics_image_requirement_label(),
                    f"ONNX Utilities ({expected_onnx_img})",
                )
                cfg_arg = Path("/workspace/cmon/output/.jobs/analytics_abc/config.yaml")
                self.assertEqual(
                    adapter.analytics_docker_command(cfg_arg),
                    [
                        "python",
                        "/opt/onnx_profiler/app/sensitivity.py",
                        "--config",
                        "/workspace/cmon/output/.jobs/analytics_abc/config.yaml",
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

                # Analytics section sits directly above Advanced
                basic_fields = [f for f in adapter.config_fields if not f.get("advanced", False)]
                adv_fields = [f for f in adapter.config_fields if f.get("advanced", False)]
                self.assertTrue(adv_fields)
                basic_sections: list[str] = []
                for field in basic_fields:
                    sec = field["section"]
                    if not basic_sections or basic_sections[-1] != sec:
                        basic_sections.append(sec)
                self.assertEqual(basic_sections, expected_basic_sections)

                analytics_fields = [f for f in basic_fields if f["section"] == "Analytics"]
                self.assertEqual(
                    [f["key"] for f in analytics_fields],
                    ["analytics.data_count", "analytics.action"],
                )
                self.assertEqual(analytics_fields[0]["default"], 8)
                self.assertEqual(analytics_fields[1]["type"], "analytics_panel")

                tpl = load_config(str(adapter.config_template_path))
                self.assertEqual(tpl["analytics"], {"data_count": 8})

                # analytics.data_count validation (> 0 int)
                self.assertIsNone(adapter.config_error({**base_cfg, "analytics": {"data_count": 8}}))
                self.assertIsNone(adapter.config_error({**base_cfg, "analytics": {"data_count": "16"}}))
                for invalid_analytics in (
                    "bad",
                    {"data_count": 0},
                    {"data_count": -2},
                    {"data_count": True},
                    {"data_count": 1.5},
                    {"data_count": "nan"},
                ):
                    err = adapter.config_error({**base_cfg, "analytics": invalid_analytics})
                    self.assertIsNotNone(err)
                    self.assertIn("analytics", err)

    def test_analytics_job_launches_onnx_image_and_fails_cleanly_when_image_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cmon_dir = root / "qualcomm_cmon"
            cmon_dir.mkdir(parents=True, exist_ok=True)
            db_path = root / "history.db"
            init_db(db_path)

            class LocalQualcomm(QualcommAdapter):
                @property
                def active_config_path(self) -> Path:
                    return cmon_dir / "config.yaml"

            adapter = LocalQualcomm()
            _write_rgb_onnx(cmon_dir / "models" / "qnet.onnx", [1, 3, 16, 16])
            cal_dir = cmon_dir / "calibration"
            cal_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(3):
                np.save(
                    cal_dir / f"{idx:05d}.npy",
                    np.full((1, 3, 16, 16), 0.25 * (idx + 1), dtype=np.float32),
                )

            cfg = {
                "docker_version": "2.45",
                "model": {"path": "models/qnet.onnx"},
                "calibration": {"directory": "calibration/"},
                "analytics": {"data_count": 3},
                "output": {"directory": "output/", "name": "qnet"},
            }

            # 1. Missing onnx-local:1.0 fails cleanly before launching DockerRunner
            missing_factory = Mock()
            missing_job = AnalyticsJob("qualcomm", cfg)
            missing_job.start(
                adapter,
                runner_factory=missing_factory,
                image_checker=lambda img: f"Image {img} missing",
            )
            self.assertEqual(missing_job.status, "failed")
            self.assertIn("ONNX Utilities", missing_job.error)
            self.assertIn("/install", missing_job.error)
            missing_factory.assert_not_called()

            # 2. Installed onnx-local:1.0 launches onnx_docker_image() (not qairt-local:2.45)
            checked_images: list[str] = []
            runner = Mock()

            def _fake_run_container(image, **kwargs):
                self.assertEqual(image, onnx_docker_image())
                self.assertEqual(
                    kwargs["volumes"],
                    {str(cmon_dir): {"bind": "/workspace/cmon", "mode": "rw"}},
                )
                cmd = kwargs["command"]
                self.assertEqual(cmd[:2], ["python", "/opt/onnx_profiler/app/sensitivity.py"])
                container_cfg_rel = Path(cmd[cmd.index("--config") + 1]).relative_to("/workspace/cmon")
                snap_cfg = load_config(str(cmon_dir / container_cfg_rel))
                run_out = cmon_dir / snap_cfg["output"]["directory"]
                run_out.mkdir(parents=True, exist_ok=True)
                (run_out / "analytics_report.html").write_text("<html>AIMET Report</html>", encoding="utf-8")
                (run_out / "analytics_summary.json").write_text(
                    json.dumps(
                        {
                            "model_name": "qnet",
                            "generated_at": "2026-12-11T11:00:00+00:00",
                            "data_count": 3,
                            "report_file": "analytics_report.html",
                            "low_snr_threshold_db": 10.0,
                            "low_snr_layers": [],
                            "total_layers": 6,
                        }
                    ),
                    encoding="utf-8",
                )
                return "onnx-sens-cid"

            runner.run_container.side_effect = _fake_run_container
            runner.stream_logs.return_value = [b"Running AIMET-ONNX QuantAnalyzer...\n"]
            runner.wait.return_value = 0

            with patch.dict(os.environ, {"TOEDGE_HISTORY_DB": str(db_path)}):
                ok_job = run_vendor_analytics(
                    adapter,
                    cfg,
                    runner_factory=lambda: runner,
                    image_checker=lambda img: checked_images.append(img) and None,
                )
                self.assertEqual(ok_job.status, "completed", msg=ok_job.error)
                self.assertEqual(checked_images, [onnx_docker_image()])
                self.assertTrue((cmon_dir / "output" / "analytics_report.html").is_file())
                self.assertEqual(list_conversions(db_path=db_path), [])

    async def test_analytics_panel_ui_disabled_with_install_link_when_onnx_image_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmon_dir = Path(tmp)

            class UiQualcomm(QualcommAdapter):
                @property
                def active_config_path(self) -> Path:
                    return cmon_dir / "config.yaml"

            adapter = UiQualcomm()
            _write_rgb_onnx(cmon_dir / "models" / "m.onnx", [1, 3, 16, 16])
            save_config(
                {
                    "model": {
                        "path": "models/m.onnx",
                        "inputs": [{"name": "images", "shape": [1, 3, 16, 16], "dtype": "float32"}],
                    },
                    "calibration": {"directory": "calibration/"},
                    "analytics": {"data_count": 8},
                    "output": {"directory": "output/", "name": "m"},
                },
                str(adapter.active_config_path),
            )

            def _selective_image_check(img: str, allow_any_repo_tag: bool = False):
                # Qualcomm conversion image is ready, but onnx-local:1.0 is NOT installed
                if "onnx-local" in str(img):
                    return "not installed"
                return None

            q_info = dict(pages.VENDORS["qualcomm"], adapter=adapter, enabled=True)
            with (
                patch.dict(pages.VENDORS, qualcomm=q_info),
                patch.object(core, "loop", asyncio.get_running_loop()),
                patch.object(pages, "check_vendor_image", side_effect=_selective_image_check),
                patch.object(pages.ui, "timer"),
            ):
                temp_client = Client(page("/_test_qualcomm_missing_onnx"), request=None)
                try:
                    with temp_client:
                        with ui.column():
                            pages.vendor_config_page("qualcomm")

                        run_btn = next(
                            e for e in temp_client.elements.values()
                            if isinstance(e, ui.button) and e.text == "Run Analysis"
                        )
                        self.assertFalse(run_btn.enabled)

                        sample_inputs = [
                            e for e in temp_client.elements.values()
                            if isinstance(e, ui.number) and int(e.value or 0) == 8
                        ]
                        self.assertTrue(sample_inputs)
                        self.assertFalse(sample_inputs[0].enabled)

                        banners = [
                            e for e in temp_client.elements.values()
                            if "analytics-missing-banner" in getattr(e, "_classes", [])
                        ]
                        self.assertEqual(len(banners), 1)
                        self.assertTrue(banners[0].visible)

                        labels = [e.text for e in banners[0].descendants() if isinstance(e, ui.label)]
                        self.assertTrue(
                            any("Requires ONNX Utilities (onnx-local:1.0)" in t for t in labels),
                            f"Missing expected ONNX Utilities requirement banner in {labels}",
                        )

                        banner_links = [
                            e for e in banners[0].descendants()
                            if isinstance(e, ui.link)
                            and (
                                e._props.get("href") == "/install"
                                or getattr(e, "target", None) == "/install"
                            )
                        ]
                        self.assertEqual(len(banner_links), 1)
                        self.assertEqual(banner_links[0].text, "Install SDKs")
                    await asyncio.sleep(0.02)
                finally:
                    temp_client.delete()

    def test_onnx_sensitivity_worker_sqnr_callbacks_report_and_atomic_summary(self):
        # 1. Direct SQNR math verification
        ref_out = [[np.array([1.0, 1.0], dtype=np.float32)]]
        exact_sqnr = onnx_sensitivity_mod.compute_sqnr_db(ref_out, ref_out)
        self.assertEqual(exact_sqnr, 100.0)

        # Signal power = 1^2 + 1^2 = 2.0; Noise power = (-0.1)^2 + (0.1)^2 = 0.02 -> 10*log10(100) = 20.0 dB
        noisy_out = [[np.array([0.9, 1.1], dtype=np.float32)]]
        self.assertAlmostEqual(
            onnx_sensitivity_mod.compute_sqnr_db(ref_out, noisy_out),
            20.0,
            places=5,
        )

        # 2. End-to-end sensitivity.py run with dynamic-batch ONNX, NHWC .npy adaptation, and mocked QuantAnalyzer
        with tempfile.TemporaryDirectory() as tmp:
            cmon_root = Path(tmp)
            model_path = cmon_root / "models" / "dyn_net.onnx"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 3, 8, 8])
            out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 3, 8, 8])
            node = helper.make_node("Identity", ["images"], ["logits"], name="Conv_0")
            onnx.save(helper.make_model(helper.make_graph([node], "dyn_net", [inp], [out])), str(model_path))
            orig_model_bytes = model_path.read_bytes()

            # Write 5 per-sample NHWC (1, 8, 8, 3) calibration .npy files (like NXP) while data_count=3
            cal_dir = cmon_root / "calibration"
            cal_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(5):
                np.save(
                    cal_dir / f"{idx:05d}.npy",
                    np.ones((1, 8, 8, 3), dtype=np.float32) * 0.5,
                )

            cfg_file = cmon_root / "config.yaml"
            save_config(
                {
                    "project": {"workdir": str(cmon_root)},
                    "model": {"path": "models/dyn_net.onnx"},
                    "calibration": {"directory": "calibration/"},
                    "quantization": {"weights_bitwidth": 8, "act_bitwidth": 8},
                    "analytics": {"data_count": 3},
                    "output": {"directory": "output", "name": "dyn_net"},
                },
                str(cfg_file),
            )

            evaluated_scores: list[float] = []
            forward_runs: list[tuple[int, ...]] = []

            class FakeSession:
                def __init__(self, scale: float):
                    self.scale = scale

                def run(self, _out_names, feed_dict):
                    arr = feed_dict["images"]
                    forward_runs.append(arr.shape)
                    return [arr * self.scale]

            fake_analyzer = MagicMock()
            fake_sim = object()
            fake_analyzer.create_quantsim_and_encodings.return_value = fake_sim
            fake_analyzer.check_model_sensitivity_to_quantization.return_value = (100.0, 14.2, 12.8)
            fake_analyzer.perform_per_layer_analysis_by_enabling_quantizers.return_value = {
                "Conv_ok": 22.4,
                "Conv_sensitive": 7.15,
            }
            fake_analyzer.perform_per_layer_analysis_by_disabling_quantizers.return_value = {
                "Conv_ok": 12.9,
                "Conv_sensitive": 21.8,
            }
            fake_analyzer.perform_per_layer_mse_loss.return_value = {
                "Conv_ok": 1.2e-4,
                "Conv_sensitive": 4.5e-2,
            }

            def _fake_export_hist(_sim, results_dir: str):
                act_dir = Path(results_dir) / "activations_pdf"
                act_dir.mkdir(parents=True, exist_ok=True)
                (act_dir / "Conv_sensitive_output_q0.html").write_text(
                    "<html><body>AIMET Histogram Plot</body></html>",
                    encoding="utf-8",
                )

            fake_analyzer.export_per_layer_stats_histogram.side_effect = _fake_export_hist

            def _fake_quant_analyzer_ctor(model, dummy_input, forward_pass_callback, eval_callback):
                # Dummy input must be pinned to batch=1 NCHW (1, 3, 8, 8)
                self.assertEqual(dummy_input["images"].shape, (1, 3, 8, 8))
                fwd_fn = getattr(forward_pass_callback, "func", forward_pass_callback)
                ev_fn = getattr(eval_callback, "func", eval_callback)
                fwd_fn(FakeSession(1.0))
                # 1st eval caches FP32 baseline (100 dB) when ort is None; 2nd eval with 10% error = 20 dB
                evaluated_scores.append(ev_fn(FakeSession(1.0)))
                evaluated_scores.append(ev_fn(FakeSession(0.9)))
                return fake_analyzer

            with (
                patch.object(onnx_sensitivity_mod, "ort", None),
                patch.object(onnx_sensitivity_mod, "QuantAnalyzer", side_effect=_fake_quant_analyzer_ctor),
            ):
                report_path = onnx_sensitivity_mod.run_onnx_sensitivity(cfg_file)

            # Source ONNX file on disk was not mutated
            self.assertEqual(model_path.read_bytes(), orig_model_bytes)

            # Callbacks executed on 3 adapted NCHW samples and produced exact 20.0 dB SQNR
            self.assertTrue(all(shape == (1, 3, 8, 8) for shape in forward_runs))
            self.assertEqual(evaluated_scores[0], 100.0)
            self.assertAlmostEqual(evaluated_scores[1], 20.0, places=4)

            fake_analyzer.enable_per_layer_mse_loss.assert_called_once()
            self.assertEqual(
                fake_analyzer.enable_per_layer_mse_loss.call_args.kwargs["num_batches"],
                3,
            )
            fake_analyzer.export_per_layer_stats_histogram.assert_called_once()

            # Verify self-contained HTML report and atomic analytics_summary.json
            # Compare resolved paths: on macOS the temp dir is reached via the /var -> /private/var symlink
            self.assertEqual(report_path.resolve(), (cmon_root / "output" / "analytics_report.html").resolve())
            html_text = report_path.read_text(encoding="utf-8")
            self.assertIn("Conv_sensitive", html_text)
            self.assertIn("7.15 dB", html_text)
            self.assertIn("4.500000e-02", html_text)
            self.assertIn("AIMET Histogram Plot", html_text)

            summary_path = cmon_root / "output" / "analytics_summary.json"
            self.assertTrue(summary_path.is_file())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["model_name"], "dyn_net")
            self.assertEqual(summary["data_count"], 3)
            self.assertEqual(summary["report_file"], "analytics_report.html")
            self.assertEqual(summary["low_snr_threshold_db"], 10.0)
            self.assertEqual(summary["total_layers"], 2)
            self.assertEqual(
                summary["low_snr_layers"],
                [{"name": "Conv_sensitive", "snr_db": 7.15}],
            )


class HailoSmartDefaultsAndSuggestionsTests(unittest.IsolatedAsyncioTestCase):
    def test_on_model_uploaded_compression_level_smart_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmon_dir = Path(tmp)

            class SmartHailo(HailoAdapter):
                @property
                def active_config_path(self) -> Path:
                    return cmon_dir / "config.yaml"

            adapter = SmartHailo()

            # < 20M params -> compression_level=0
            self.assertEqual(
                adapter.on_model_uploaded({}, {"ok": True, "profile": {"params": {"total_params": 5_000_000}}}),
                {"optimize.flavor.compression_level": 0},
            )
            # >= 20M params -> compression_level=1
            self.assertEqual(
                adapter.on_model_uploaded({}, {"ok": True, "profile": {"params": {"total_params": 25_000_000}}}),
                {"optimize.flavor.compression_level": 1},
            )
            # Missing profile -> {}
            self.assertEqual(adapter.on_model_uploaded({}, None), {})

            # If .alls already explicitly sets compression_level, do not override it
            alls_path = cmon_dir / "model_script.alls"
            alls_path.write_text(
                "model_optimization_flavor(optimization_level=2, compression_level=3)\n",
                encoding="utf-8",
            )
            self.assertEqual(
                adapter.on_model_uploaded(
                    {"optimize": {"model_script": "model_script.alls"}},
                    {"ok": True, "profile": {"params": {"total_params": 5_000_000}}},
                ),
                {},
            )

    def test_suggest_analytics_overrides_and_patch_alls_layer_overrides(self):
        adapter = HailoAdapter()
        summary = {
            "low_snr_layers": [
                {"name": "input_layer1", "snr_db": 4.0, "layer_type": "input_layer"},
                {"name": "conv_worst", "snr_db": 5.15, "layer_type": "conv"},
                {"name": "fc_head", "snr_db": 8.4, "layer_type": "fc"},
            ]
        }

        # Standard Hailo arch generates quantization_param(..., precision_mode=a16_w16)
        sug = adapter.suggest_analytics_overrides(
            {**summary, "coverage_status": "complete"},
            {"hardware": {"hw_arch": "hailo10h"}},
        )
        self.assertEqual(sug["target_key"], "optimize.layer_overrides")
        self.assertEqual(
            sug["lines"],
            [
                "quantization_param(conv_worst, precision_mode=a16_w16)",
                "quantization_param(fc_head, precision_mode=a16_w16)",
            ],
        )
        self.assertIsNone(sug["note"])

        # Unavailable coverage returns {} even if low_snr_layers were present
        self.assertEqual(
            adapter.suggest_analytics_overrides(
                {**summary, "coverage_status": "unavailable"},
                {"hardware": {"hw_arch": "hailo10h"}},
            ),
            {},
        )

        # Partial coverage still suggests overrides with clean layer name and a warning note
        sug_partial = adapter.suggest_analytics_overrides(
            {
                "coverage_status": "partial",
                "low_snr_layers": [
                    {"name": "model/conv_split", "snr_db": 0.0, "worst_output": "output_a", "layer_type": "conv"},
                ],
            },
            {"hardware": {"hw_arch": "hailo10h"}},
        )
        self.assertEqual(sug_partial["lines"], ["quantization_param(conv_split, precision_mode=a16_w16)"])
        self.assertIsNotNone(sug_partial["note"])
        self.assertIn("partial", sug_partial["note"].lower())

        # Hailo-15L returns note with empty lines
        sug_15l = adapter.suggest_analytics_overrides(summary, {"hardware": {"hw_arch": "hailo15l"}})
        self.assertEqual(sug_15l["lines"], [])
        self.assertIn("Hailo-15L", sug_15l["note"])

        # patch_alls_layer_overrides deduplicates against active lines and leaves commented lines alone
        base_script = (
            "normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])\n"
            "quantization_param(conv_worst, precision_mode=a16_w16)\n"
        )
        patched = hailo_converter_mod.patch_alls_layer_overrides(
            base_script,
            [
                "quantization_param(conv_worst, precision_mode=a16_w16)",
                "quantization_param(fc_head, precision_mode=a16_w16)",
            ],
        )
        self.assertEqual(patched.count("quantization_param(conv_worst, precision_mode=a16_w16)"), 1)
        self.assertIn("quantization_param(fc_head, precision_mode=a16_w16)", patched)

        # config_error validates optimize.layer_overrides syntax strictly
        base_cfg = {"hardware": {"hw_arch": "hailo10h"}}
        self.assertIsNone(
            adapter.config_error(
                {**base_cfg, "optimize": {"layer_overrides": ["quantization_param(model/conv1, precision_mode=a16_w16)"]}}
            )
        )
        self.assertIsNone(
            adapter.config_error(
                {**base_cfg, "optimize": {"layer_overrides": "quantization_param(conv1, precision_mode=a16_w16)\nquantization_param(conv2, precision_mode=a16_w16)"}}
            )
        )
        for bad_overrides in (
            123,
            [123],
            ["quantization_param(conv1, precision_mode=a16_w16"],
            ["quantization_param(conv1, precision_mode=a16_w16); import os"],
            ["quantization_param(conv1, precision_mode=a16_w16) && echo pwn"],
            ["not_valid_syntax"],
        ):
            with self.subTest(bad_overrides=bad_overrides):
                err = adapter.config_error({**base_cfg, "optimize": {"layer_overrides": bad_overrides}})
                self.assertIsNotNone(err)
                self.assertIn("override", err.lower())

    def test_extract_hailo_layer_snr_from_har_zip_archive(self):
        import io as _io
        import tarfile as _tarfile

        with tempfile.TemporaryDirectory() as tmp:
            har_path = Path(tmp) / "model.optimized.har"
            with _tarfile.open(har_path, "w:gz") as tf:
                hn_bytes = json.dumps(
                    {
                        "layers": {
                            "input_layer1": {"type": "input_layer"},
                            "conv1": {"type": "conv"},
                            "conv2": {"type": "conv"},
                            "output_layer1": {"type": "output_layer"},
                        }
                    }
                ).encode("utf-8")
                ti_hn = _tarfile.TarInfo("model.hn")
                ti_hn.size = len(hn_bytes)
                tf.addfile(ti_hn, _io.BytesIO(hn_bytes))

                stats_bytes = json.dumps(
                    {
                        "model/conv1/layer_noise_analysis/noise_results/output_layer1": [6.25],
                        "model/conv2/layer_noise_analysis/noise_results/output_layer1": 18.9,
                    }
                ).encode("utf-8")
                ti_st = _tarfile.TarInfo("model_stats.json")
                ti_st.size = len(stats_bytes)
                tf.addfile(ti_st, _io.BytesIO(stats_bytes))

            fake_runner = MagicMock()
            fake_runner.get_hn_model.return_value = None
            fake_runner.get_hn_dict.return_value = {}
            fake_runner.get_params_statistics.return_value = None

            details = hailo_converter_mod.extract_hailo_layer_snr_details(
                fake_runner, har_path=har_path
            )
            self.assertIsNone(details["note"])
            self.assertEqual(details["coverage_status"], "complete")
            self.assertEqual(details["analyzed_layers"], 2)
            self.assertEqual(details["total_layers"], 4)
            self.assertEqual(details["output_layers"], ["output_layer1"])
            self.assertEqual(
                details["low_snr_layers"],
                [
                    {
                        "name": "conv1",
                        "snr_db": 6.25,
                        "worst_output": "output_layer1",
                        "per_output_snr": {"output_layer1": 6.25},
                        "layer_type": "conv",
                    }
                ],
            )

    def test_extract_hailo_snr_model_params_multi_output_and_coverage_states(self):
        class _FakeLayer:
            def __init__(self, name: str, layer_type: str):
                self.name = name
                self.layer_type = layer_type

        class _FakeHnModel:
            def get_layers(self):
                return [
                    _FakeLayer("model/input_layer1", "input_layer"),
                    _FakeLayer("model/conv_split", "conv"),
                    _FakeLayer("model/conv_ok", "conv"),
                    _FakeLayer("model/output_a", "output_layer"),
                    _FakeLayer("model/output_b", "output_layer"),
                ]

            def get_output_layers(self):
                return [_FakeLayer("model/output_a", "output_layer"), _FakeLayer("model/output_b", "output_layer")]

        class _GetOnlyModelParams:
            """Non-dict stats object exposing only `.get(key)` like Hailo DFC ModelParams."""

            def __init__(self, data: dict):
                self._data = data

            def get(self, key: str, default=None):
                return self._data.get(key, default)

        # 1. Multi-output SNR [0.0, 30.0] flagged at 0.0 dB (never averaged to 15.0 dB), complete coverage
        runner_complete = MagicMock()
        runner_complete.get_hn_model.return_value = _FakeHnModel()
        runner_complete.get_hn_dict.return_value = {}
        runner_complete.get_params_statistics.return_value = _GetOnlyModelParams(
            {
                "model/conv_split/layer_noise_analysis/noise_results/output_a": np.array([0.0]),
                "model/conv_split/layer_noise_analysis/noise_results/output_b": np.array([30.0]),
                "model/conv_ok/layer_noise_analysis/noise_results/output_a": np.array([22.5]),
            }
        )
        res_complete = hailo_converter_mod.extract_hailo_layer_snr_details(runner_complete)
        self.assertEqual(res_complete["coverage_status"], "complete")
        self.assertEqual(res_complete["analyzed_layers"], 2)
        self.assertEqual(res_complete["total_layers"], 5)
        self.assertIsNone(res_complete["note"])
        self.assertEqual(len(res_complete["low_snr_layers"]), 1)
        flagged = res_complete["low_snr_layers"][0]
        self.assertEqual(flagged["name"], "conv_split")
        self.assertEqual(flagged["snr_db"], 0.0)
        self.assertEqual(flagged["worst_output"], "output_a")
        self.assertEqual(flagged["per_output_snr"], {"output_a": 0.0, "output_b": 30.0})
        self.assertEqual(flagged["layer_type"], "conv")

        # 2. Partial coverage: only 1 of 2 analyzable layers present
        runner_partial = MagicMock()
        runner_partial.get_hn_model.return_value = _FakeHnModel()
        runner_partial.get_hn_dict.return_value = {}
        runner_partial.get_params_statistics.return_value = {
            "model/conv_ok/layer_noise_analysis/noise_results/output_a": 25.0,
        }
        res_partial = hailo_converter_mod.extract_hailo_layer_snr_details(runner_partial)
        self.assertEqual(res_partial["coverage_status"], "partial")
        self.assertEqual(res_partial["analyzed_layers"], 1)
        self.assertIn("Partial SNR coverage", res_partial["note"])

        # 3. Unavailable coverage: 0 analyzable layers have documented noise results
        runner_empty = MagicMock()
        runner_empty.get_hn_model.return_value = _FakeHnModel()
        runner_empty.get_hn_dict.return_value = {}
        runner_empty.get_params_statistics.return_value = {}
        res_unavail = hailo_converter_mod.extract_hailo_layer_snr_details(runner_empty)
        self.assertEqual(res_unavail["coverage_status"], "unavailable")
        self.assertEqual(res_unavail["analyzed_layers"], 0)
        self.assertEqual(res_unavail["low_snr_layers"], [])
        self.assertIsNotNone(res_unavail["note"])

    def test_ui_analytics_snr_pill_coverage_classification(self):
        from app.ui.components import _classify_analytics_snr_pills

        unavail_pills = _classify_analytics_snr_pills(
            {"coverage_status": "unavailable", "low_snr_layers": [], "analyzed_layers": 0, "total_layers": 5}
        )
        self.assertEqual(len(unavail_pills), 1)
        self.assertIn("SNR summary unavailable", unavail_pills[0][0])
        self.assertNotIn("All analyzed layers", unavail_pills[0][0])

        partial_clean = _classify_analytics_snr_pills(
            {"coverage_status": "partial", "low_snr_layers": [], "analyzed_layers": 2, "total_layers": 5}
        )
        texts_pc = [p[0] for p in partial_clean]
        self.assertTrue(any("Partial SNR coverage (2/5 layers)" in t for t in texts_pc))
        self.assertTrue(any("No low-SNR layers in analyzed subset" in t for t in texts_pc))
        self.assertFalse(any("All analyzed layers" in t for t in texts_pc))

        partial_flagged = _classify_analytics_snr_pills(
            {
                "coverage_status": "partial",
                "analyzed_layers": 2,
                "total_layers": 5,
                "low_snr_layers": [
                    {"name": "conv12", "snr_db": 4.2, "worst_output": "output_layer1"},
                ],
            }
        )
        texts_pf = [p[0] for p in partial_flagged]
        self.assertTrue(any("Partial SNR coverage (2/5 layers)" in t for t in texts_pf))
        self.assertTrue(any("conv12: 4.2 dB (output_layer1)" in t for t in texts_pf))

        complete_clean = _classify_analytics_snr_pills(
            {
                "coverage_status": "complete",
                "low_snr_threshold_db": 10.0,
                "low_snr_layers": [],
                "analyzed_layers": 3,
                "total_layers": 5,
            }
        )
        self.assertEqual(len(complete_clean), 1)
        self.assertIn("All analyzed layers ≥ 10 dB (3/5 layers)", complete_clean[0][0])
        self.assertIn("saved", complete_clean[0][1])

    def test_analytics_run_identity_and_freshness_validation(self):
        from app.core.analytics import (
            build_analytics_run_identity,
            evaluate_analytics_freshness,
        )

        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)
            model_path = cmon / "models" / "m.onnx"
            model_path.parent.mkdir(parents=True)
            _write_rgb_onnx(model_path, [1, 3, 16, 16])
            cal_dir = cmon / "calibration"
            cal_dir.mkdir(parents=True)
            np.save(cal_dir / "data.npy", np.zeros((2, 16, 16, 3), dtype=np.uint8))
            alls = cmon / "model_script.alls"
            alls.write_text("normalization1 = normalization([0, 0, 0], [255, 255, 255])\n", encoding="utf-8")

            class _IdHailo(HailoAdapter):
                @property
                def active_config_path(self) -> Path:
                    return cmon / "config.yaml"

            adapter = _IdHailo()
            base_cfg = {
                "model": {"path": "models/m.onnx"},
                "hardware": {"hw_arch": "hailo10h"},
                "calibration": {"directory": "calibration/", "preprocessing": {"resize_strategy": "letterbox"}},
                "optimize": {"model_script": "model_script.alls", "normalization": {"mode": "ui", "preset": "zero_one"}},
            }

            ident = build_analytics_run_identity(adapter, base_cfg, image_digest="sha256:abc123")
            summary = {"low_snr_layers": [], "coverage_status": "complete", "run_identity": ident}

            # 1. Exact match -> fresh
            fresh = evaluate_analytics_freshness(adapter, base_cfg, summary, image_digest="sha256:abc123")
            self.assertFalse(fresh["is_stale"])
            self.assertEqual(fresh["stale_reasons"], [])

            # 2. Legacy summary (no run_identity) -> stale
            legacy = evaluate_analytics_freshness(adapter, base_cfg, {"low_snr_layers": []}, image_digest="sha256:abc123")
            self.assertTrue(legacy["is_stale"])
            self.assertTrue(any("legacy" in r.lower() for r in legacy["stale_reasons"]))

            # 3. Target arch change -> stale
            cfg_arch = {**base_cfg, "hardware": {"hw_arch": "hailo15l"}}
            res_arch = evaluate_analytics_freshness(adapter, cfg_arch, summary, image_digest="sha256:abc123")
            self.assertTrue(res_arch["is_stale"])
            self.assertIn("Target architecture changed", res_arch["stale_reasons"])

            # 4. SDK image digest change -> stale
            res_img = evaluate_analytics_freshness(adapter, base_cfg, summary, image_digest="sha256:def456")
            self.assertTrue(res_img["is_stale"])
            self.assertIn("SDK image changed", res_img["stale_reasons"])

            # 5. Preprocessing change -> stale
            cfg_prep = {
                **base_cfg,
                "calibration": {"directory": "calibration/", "preprocessing": {"resize_strategy": "center_crop"}},
            }
            res_prep = evaluate_analytics_freshness(adapter, cfg_prep, summary, image_digest="sha256:abc123")
            self.assertTrue(res_prep["is_stale"])
            self.assertIn("Calibration dataset or preprocessing changed", res_prep["stale_reasons"])

            # 6. Script change (effective script differs) -> stale
            alls.write_text(
                "normalization1 = normalization([0, 0, 0], [255, 255, 255])\n"
                "performance_param(compiler_optimization_level=max)\n",
                encoding="utf-8",
            )
            res_script = evaluate_analytics_freshness(adapter, base_cfg, summary, image_digest="sha256:abc123")
            self.assertTrue(res_script["is_stale"])
            self.assertIn("Effective model script changed", res_script["stale_reasons"])

            # 7. Model file change -> stale
            _write_rgb_onnx(model_path, [1, 3, 24, 24])
            res_model = evaluate_analytics_freshness(adapter, base_cfg, summary, image_digest="sha256:abc123")
            self.assertTrue(res_model["is_stale"])
            self.assertIn("Model file changed", res_model["stale_reasons"])

    async def test_apply_suggested_overrides_button_updates_config_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmon_dir = Path(tmp)

            class UiSugHailo(HailoAdapter):
                @property
                def active_config_path(self) -> Path:
                    return cmon_dir / "config.yaml"

            adapter = UiSugHailo()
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
            out_dir = cmon_dir / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "analytics_report.html").write_text("<html>Report</html>", encoding="utf-8")
            from app.core.analytics import build_analytics_run_identity

            cfg_on_disk = load_config(str(adapter.active_config_path))
            stale_summary = {
                "model_name": "m",
                "generated_at": "2026-12-11T12:00:00+00:00",
                "data_count": 4,
                "batch_size": 2,
                "report_file": "analytics_report.html",
                "low_snr_threshold_db": 10.0,
                "low_snr_layers": [{"name": "conv23", "snr_db": 6.8, "layer_type": "conv"}],
                "total_layers": 12,
            }
            (out_dir / "analytics_summary.json").write_text(json.dumps(stale_summary), encoding="utf-8")

            h_info = dict(pages.VENDORS["hailo"], adapter=adapter, enabled=True)
            with (
                patch.dict(pages.VENDORS, hailo=h_info),
                patch.object(core, "loop", asyncio.get_running_loop()),
                patch.object(pages, "check_vendor_image", return_value=None),
                patch.object(pages.ui, "timer"),
            ):
                stale_client = Client(page("/_test_hailo_stale_overrides"), request=None)
                try:
                    with stale_client:
                        with ui.column():
                            pages.vendor_config_page("hailo")
                        stale_apply_btn = next(
                            e for e in stale_client.elements.values()
                            if isinstance(e, ui.button) and e.text == "Apply Suggested Overrides"
                        )
                        self.assertFalse(stale_apply_btn.enabled)
                        stale_open_btn = next(
                            e for e in stale_client.elements.values()
                            if isinstance(e, ui.button) and e.text == "Open Stale Report"
                        )
                        self.assertTrue(stale_open_btn.enabled)
                    await asyncio.sleep(0.01)
                finally:
                    stale_client.delete()

            cfg_on_disk = load_config(str(adapter.active_config_path))
            fresh_summary = {
                **stale_summary,
                "coverage_status": "complete",
                "analyzed_layers": 10,
                "run_identity": build_analytics_run_identity(adapter, cfg_on_disk),
            }
            (out_dir / "analytics_summary.json").write_text(json.dumps(fresh_summary), encoding="utf-8")

            with (
                patch.dict(pages.VENDORS, hailo=h_info),
                patch.object(core, "loop", asyncio.get_running_loop()),
                patch.object(pages, "check_vendor_image", return_value=None),
                patch.object(pages.ui, "timer"),
            ):
                temp_client = Client(page("/_test_hailo_apply_overrides"), request=None)
                try:
                    with temp_client:
                        with ui.column():
                            pages.vendor_config_page("hailo")
                        apply_btn = next(
                            e for e in temp_client.elements.values()
                            if isinstance(e, ui.button) and e.text == "Apply Suggested Overrides"
                        )
                        self.assertTrue(apply_btn.enabled)
                        click_handlers = [
                            ev.handler for ev in apply_btn._event_listeners.values()
                            if ev.type == "click"
                        ]
                        self.assertTrue(click_handlers)
                        click_handlers[0](None)
                    await asyncio.sleep(0.02)
                finally:
                    temp_client.delete()

            saved_cfg = load_config(str(adapter.active_config_path))
            self.assertEqual(
                saved_cfg["optimize"]["layer_overrides"],
                ["quantization_param(conv23, precision_mode=a16_w16)"],
            )


    def test_hailo_analytics_defaults_separate_dataset_and_synthetic_guard(self):
        import yaml
        from app.core.analytics import (
            build_analytics_run_identity,
            detect_analytics_dataset_provenance,
            evaluate_analytics_freshness,
        )

        adapter = HailoAdapter()
        tpl = yaml.safe_load(adapter.config_template_path.read_text(encoding="utf-8"))
        self.assertEqual(tpl["analytics"]["data_count"], 64)
        self.assertEqual(tpl["analytics"]["dataset_directory"], "")

        fields_by_key = {f["key"]: f for f in adapter.config_fields}
        self.assertEqual(fields_by_key["analytics.data_count"]["label"], "Noise Analysis Sample Count")
        self.assertEqual(fields_by_key["analytics.data_count"]["default"], 64)
        self.assertIn(">= 64", fields_by_key["analytics.data_count"]["help"])
        self.assertIn("analytics.dataset_directory", fields_by_key)

        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)
            _write_rgb_onnx(cmon / "models" / "m.onnx", [1, 3, 16, 16])
            cal_dir = cmon / "calibration"
            cal_dir.mkdir()
            np.save(cal_dir / "data.npy", np.zeros((4, 16, 16, 3), dtype=np.uint8))

            class _ProvHailo(HailoAdapter):
                @property
                def active_config_path(self) -> Path:
                    return cmon / "config.yaml"

            p_adapter = _ProvHailo()
            # 1. Random mode -> synthetic_random
            prov_rand = detect_analytics_dataset_provenance(
                cmon, {"inputs": {"calibration": {"mode": "random"}}}
            )
            self.assertEqual(prov_rand["analysis_dataset_source"], "synthetic_random")
            self.assertTrue(prov_rand["is_synthetic"])
            self.assertTrue(prov_rand["smoke_test_only"])

            # 2. Separate analysis dataset -> separate + hashed
            sep_dir = cmon / "analytics_data"
            sep_dir.mkdir()
            np.save(sep_dir / "data.npy", np.ones((8, 16, 16, 3), dtype=np.uint8))
            cfg_sep = {
                "model": {"path": "models/m.onnx"},
                "hardware": {"hw_arch": "hailo10h"},
                "calibration": {"directory": "calibration/"},
                "analytics": {"data_count": 64, "batch_size": 2, "dataset_directory": "analytics_data"},
            }
            ident = build_analytics_run_identity(p_adapter, cfg_sep)
            self.assertEqual(ident["analysis_dataset_source"], "separate")
            self.assertFalse(ident["is_synthetic"])
            self.assertIsNotNone(ident["analysis_dataset_hash"])

            # Modifying separate dataset invalidates freshness
            np.save(sep_dir / "data.npy", np.full((8, 16, 16, 3), 2, dtype=np.uint8))
            freshness = evaluate_analytics_freshness(
                p_adapter, cfg_sep, {"low_snr_layers": [], "run_identity": ident}
            )
            self.assertTrue(freshness["is_stale"])

    def test_hailo_worker_separate_analysis_dataset_and_effective_count_reporting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cal_dir = root / "calibration"
            cal_dir.mkdir()
            cal_npy = cal_dir / "data.npy"
            np.save(cal_npy, np.zeros((10, 16, 16, 3), dtype=np.uint8))

            sep_dir = root / "analytics_data"
            sep_dir.mkdir()
            sep_npy = sep_dir / "data.npy"
            np.save(sep_npy, np.ones((12, 16, 16, 3), dtype=np.uint8))

            onnx_path = root / "models" / "m.onnx"
            onnx_path.parent.mkdir()
            _write_rgb_onnx(onnx_path, [1, 3, 16, 16])

            alls_path = root / "model_script.alls"
            alls_path.write_text("normalization1 = normalization([0, 0, 0], [255, 255, 255])\n", encoding="utf-8")

            out_dir = root / "output"
            cfg = {
                "project": {"workdir": str(root)},
                "hardware": {"hw_arch": "hailo10h"},
                "model": {"path": str(onnx_path)},
                "inputs": {"onnx": str(onnx_path), "calibration": {"mode": "npy", "path": str(cal_npy)}},
                "calibration": {"directory": str(cal_dir)},
                "optimize": {"model_script": str(alls_path)},
                "analytics": {"data_count": 64, "batch_size": 4, "dataset_directory": str(sep_dir)},
                "output": {"directory": str(out_dir), "name": "m"},
            }

            fake_runner = MagicMock()
            fake_runner.get_hn_dict.return_value = {
                "layers": {
                    "input_layer1": {"type": "input_layer"},
                    "conv1": {"type": "conv"},
                    "output_layer1": {"type": "output_layer"},
                }
            }
            fake_runner.get_params_statistics.return_value = {
                "m/conv1/layer_noise_analysis/noise_results/output_layer1": 18.0
            }
            fake_runner.save_har.side_effect = lambda p: Path(p).write_bytes(b"HAR")

            def _fake_sub(cmd, check=False, **kwargs):
                Path(cmd[4]).write_text("<html>Report</html>", encoding="utf-8")
                return Mock(returncode=0)

            with (
                patch.object(hailo_converter_mod, "ClientRunner", MagicMock(return_value=fake_runner)),
                patch.object(hailo_converter_mod.subprocess, "run", side_effect=_fake_sub),
            ):
                hailo_converter_mod.Converter(cfg).run_analytics()

            # optimize() received calibration_dataset (10 samples), analyze_noise() received sep_npy (12 samples)
            self.assertEqual(fake_runner.optimize.call_args.args[0].shape[0], 10)
            fake_runner.analyze_noise.assert_called_once_with(str(sep_npy), batch_size=4, data_count=12)

            summary = json.loads((out_dir / "analytics_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["requested_data_count"], 64)
            self.assertEqual(summary["effective_data_count"], 12)
            self.assertEqual(summary["available_samples"], 12)
            self.assertEqual(summary["dataset_source"], "separate")
            self.assertFalse(summary["is_synthetic"])
            self.assertTrue(summary["is_limited_diagnostic"])
            self.assertTrue(any("12/64" in w for w in summary["diagnostic_warnings"]))

            # >= 64 samples sets is_limited_diagnostic=False
            np.save(sep_npy, np.ones((64, 16, 16, 3), dtype=np.uint8))
            fake_runner.analyze_noise.reset_mock()
            with (
                patch.object(hailo_converter_mod, "ClientRunner", MagicMock(return_value=fake_runner)),
                patch.object(hailo_converter_mod.subprocess, "run", side_effect=_fake_sub),
            ):
                hailo_converter_mod.Converter(cfg).run_analytics()
            summary64 = json.loads((out_dir / "analytics_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary64["effective_data_count"], 64)
            self.assertFalse(summary64["is_limited_diagnostic"])

    def test_ui_diagnostic_badges_and_synthetic_apply_guard(self):
        from app.ui.components import _classify_analytics_snr_pills, _format_analytics_summary_status

        status_clamped = _format_analytics_summary_status(
            {"data_count": 16, "requested_data_count": 64, "batch_size": 2}
        )
        self.assertIn("Effective: 16 / 64 requested (batch 2)", status_clamped)

        pills_sep = [p[0] for p in _classify_analytics_snr_pills({"dataset_source": "separate", "low_snr_layers": []})]
        self.assertTrue(any("Separate analysis set" in t for t in pills_sep))

        pills_reused = [p[0] for p in _classify_analytics_snr_pills({"dataset_source": "reused_calibration", "is_limited_diagnostic": True, "low_snr_layers": []})]
        self.assertTrue(any("Reused calibration set" in t for t in pills_reused))
        self.assertTrue(any("Limited diagnostic (< 64 samples)" in t for t in pills_reused))

        pills_synth = [p[0] for p in _classify_analytics_snr_pills({"dataset_source": "synthetic_random", "is_synthetic": True, "low_snr_layers": []})]
        self.assertTrue(any("Synthetic data — build smoke test only" in t for t in pills_synth))
        self.assertTrue(any("Synthetic / Smoke Test Only" in t for t in pills_synth))


if __name__ == "__main__":
    unittest.main()
