import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from vendor_containers.hailo.cmon.app import converter as hailo_converter


class HailoProfilingStep1Tests(unittest.TestCase):
    def _make_converter(self, root: Path, runtime_data: Path | None = None):
        cfg = {
            "project": {"workdir": str(root)},
            "hardware": {"hw_arch": "hailo10h"},
        }
        if runtime_data is not None:
            cfg["profile"] = {"runtime_data": str(runtime_data)}
        return hailo_converter.Converter(cfg)

    def _capture_profile_json(self, conv, har: Path, hef: Path, runner):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            lat, fps = conv.profile_har(har_path=har, hef_path=hef, runner=runner)
        json_lines = [
            ln.split("HAILO_METRICS_JSON:", 1)[1].strip()
            for ln in buf.getvalue().splitlines()
            if ln.startswith("HAILO_METRICS_JSON:")
        ]
        self.assertEqual(len(json_lines), 1, buf.getvalue())
        return lat, fps, json.loads(json_lines[0])

    def test_case_a_runtime_data_succeeds_is_hardware_measured(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            har, hef, rt = root / "m.har", root / "m.hef", root / "rt.bin"
            har.write_bytes(b"h"); hef.write_bytes(b"e"); rt.write_bytes(b"r")

            runner = MagicMock()
            runner.profile.return_value = ({"fps": 120.0, "latency_ms": 8.3}, "", None, None)

            conv = self._make_converter(root, runtime_data=rt)
            lat, fps, payload = self._capture_profile_json(conv, har, hef, runner)
            self.assertEqual((lat, fps), (8.3, 120.0))
            self.assertEqual(payload["source"], "hardware_measured")
            self.assertTrue(payload["runtime_data_attempted"])
            self.assertTrue(payload["runtime_data_used"])
            self.assertIsNone(payload["fallback_reason"])
            self.assertEqual(payload["measurement_scope"], "model_device_only")
            self.assertIn("excludes camera capture", payload["measurement_scope_note"])

    def test_case_b_runtime_data_fails_fallback_is_compiler_estimate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            har, hef, rt = root / "m.har", root / "m.hef", root / "rt.bin"
            har.write_bytes(b"h"); hef.write_bytes(b"e"); rt.write_bytes(b"r")

            active_runner = MagicMock()
            active_runner.profile.side_effect = RuntimeError("corrupt runtime_data header")
            fresh_runner = MagicMock()
            fresh_runner.profile.return_value = ({"fps": 95.0, "latency_ms": 10.5}, "", None, None)

            conv = self._make_converter(root, runtime_data=rt)
            with patch.object(hailo_converter, "ClientRunner", return_value=fresh_runner):
                lat, fps, payload = self._capture_profile_json(conv, har, hef, active_runner)

            self.assertEqual((lat, fps), (10.5, 95.0))
            self.assertEqual(payload["source"], "compiler_estimate")
            self.assertTrue(payload["runtime_data_attempted"])
            self.assertFalse(payload["runtime_data_used"])
            self.assertIn("corrupt runtime_data header", payload["fallback_reason"])
            self.assertEqual(payload["measurement_scope"], "model_device_only")

    def test_case_c_no_runtime_data_is_compiler_estimate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            har, hef = root / "m.har", root / "m.hef"
            har.write_bytes(b"h"); hef.write_bytes(b"e")

            runner = MagicMock()
            runner.profile.return_value = ({"fps": 80.0}, "", None, None)

            conv = self._make_converter(root, runtime_data=None)
            lat, fps, payload = self._capture_profile_json(conv, har, hef, runner)
            self.assertIsNone(lat)
            self.assertEqual(fps, 80.0)
            self.assertEqual(payload["source"], "compiler_estimate")
            self.assertFalse(payload["runtime_data_attempted"])
            self.assertFalse(payload["runtime_data_used"])
            self.assertIsNone(payload["fallback_reason"])

    def test_case_d_no_metrics_or_failure_is_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            har, hef = root / "m.har", root / "m.hef"
            har.write_bytes(b"h"); hef.write_bytes(b"e")

            runner = MagicMock()
            runner.profile.return_value = ({}, "", None, None)

            conv = self._make_converter(root, runtime_data=None)
            lat, fps, payload = self._capture_profile_json(conv, har, hef, runner)
            self.assertEqual((lat, fps), (None, None))
            self.assertEqual(payload["source"], "unavailable")
            self.assertIsNotNone(payload["unavailable_reason"])
            self.assertEqual(payload["measurement_scope"], "model_device_only")

    def test_step2_format_performance_summary_and_extract_details(self):
        from app.core.converter import extract_performance_details
        from app.core.history_db import format_performance_summary

        # New canonical labels
        self.assertTrue(
            format_performance_summary(120.0, 8.3, "hardware_measured", {"device": "hailo10h"}).startswith(
                "Hardware-measured:"
            )
        )
        self.assertTrue(
            format_performance_summary(95.0, 10.5, "compiler_estimate", {"device": "hailo10h"}).startswith(
                "Compiler estimate:"
            )
        )
        self.assertIn(
            "Unavailable",
            format_performance_summary(None, None, "unavailable", {"unavailable_reason": "multi-context"}),
        )

        # Legacy DB rows still render cleanly
        self.assertTrue(
            format_performance_summary(100.0, 10.0, "measured").startswith("Hardware-measured:")
        )
        self.assertTrue(
            format_performance_summary(100.0, 10.0, "estimated").startswith("Compiler estimate:")
        )

        # extract_performance_details parses HAILO_METRICS_JSON with fallback_reason & scope note
        log_line = "HAILO_METRICS_JSON: " + json.dumps(
            {
                "latency_ms": 10.5,
                "fps": 95.0,
                "source": "compiler_estimate",
                "device": "hailo10h",
                "runtime": "hailo_dfc",
                "runtime_data_attempted": True,
                "runtime_data_used": False,
                "fallback_reason": "bad header",
                "measurement_scope": "model_device_only",
                "measurement_scope_note": "Model/device inference only.",
            }
        )
        parsed = extract_performance_details(log_line)
        self.assertEqual(parsed["metric_source"], "compiler_estimate")
        self.assertEqual(parsed["metric_meta"]["fallback_reason"], "bad header")
        self.assertFalse(parsed["metric_meta"]["runtime_data_used"])
        self.assertEqual(parsed["metric_meta"]["measurement_scope"], "model_device_only")
        self.assertEqual(parsed["metric_meta"]["measurement_scope_note"], "Model/device inference only.")

    def test_step3_ui_provenance_details_and_fallback_warning(self):
        from app.ui.components import format_metric_provenance_details

        hw = format_metric_provenance_details("hardware_measured", {})
        self.assertEqual(hw["label"], "Hardware-measured")
        self.assertIsNone(hw["fallback_warning"])
        self.assertIn("Scope:", hw["scope_note"])

        est_fb = format_metric_provenance_details(
            "compiler_estimate",
            {
                "fallback_reason": "corrupt runtime_data",
                "measurement_scope_note": "Model/device inference only.",
            },
        )
        self.assertEqual(est_fb["label"], "Compiler estimate")
        self.assertIn("corrupt runtime_data", est_fb["fallback_warning"])
        self.assertIn("NOT used", est_fb["fallback_warning"])
        self.assertEqual(est_fb["scope_note"], "Model/device inference only.")

        unavail = format_metric_provenance_details("unavailable", {})
        self.assertEqual(unavail["label"], "Unavailable")
        self.assertIn("Scope:", unavail["scope_note"])


if __name__ == "__main__":
    unittest.main()
