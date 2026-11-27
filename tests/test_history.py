"""Unit tests for SQLite conversion history store and artifact download endpoint."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from fastapi import HTTPException
from fastapi.responses import FileResponse, Response
import onnx
from onnx import TensorProto, helper

from app.core.converter import ConversionJob
from app.core.history_db import (
    delete_conversions,
    get_conversion,
    init_db,
    list_conversions,
    record_conversion,
)
from app.ui.pages import build_history_download_response
from app.vendors.hailo import HailoAdapter
from app.vendors.qualcomm import QualcommAdapter


def _write_test_onnx(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])
    out = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 3, 64, 64])
    node = helper.make_node("Identity", ["images"], ["output0"])
    model = helper.make_model(helper.make_graph([node], "yolov8_test", [inp], [out]))
    onnx.save(model, str(path))


class HistoryDbTests(unittest.TestCase):
    def test_insert_filter_download_and_delete_with_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "history.db"
            init_db(db_path)

            hef_file = root / "yolov8n.hef"
            hef_file.write_bytes(b"HEF_BINARY_DATA")
            cpp_file = root / "qmodel.cpp"
            bin_file = root / "qmodel.bin"
            cpp_file.write_text("// QNN cpp\n")
            bin_file.write_bytes(b"QNN_BIN")

            rec_hailo = record_conversion(
                vendor_slug="hailo",
                vendor_name="Hailo",
                original_model_name="yolov8n.onnx",
                io_details="in: images [1, 3, 640, 640] float32 | out: output0 [1, 84, 8400] float32",
                settings_summary="W8/A8 · Opt 3 / Comp 4",
                status="completed",
                artifact_name="yolov8n.hef",
                artifact_paths=[str(hef_file)],
                created_at="2026-11-25T16:00:00Z",
                db_path=db_path,
            )
            rec_qnn = record_conversion(
                vendor_slug="qualcomm",
                vendor_name="Qualcomm",
                original_model_name="resnet50.onnx",
                io_details="in: input [1, 3, 224, 224] float32",
                settings_summary="W8/A8",
                status="completed",
                artifact_name="qmodel (.cpp + .bin)",
                artifact_paths=[str(cpp_file), str(bin_file)],
                created_at="2026-11-25T17:00:00Z",
                db_path=db_path,
            )

            all_rows = list_conversions(db_path=db_path)
            self.assertEqual(len(all_rows), 2)
            self.assertEqual(all_rows[0]["id"], rec_qnn["id"])

            hailo_only = list_conversions(vendor_slug="hailo", db_path=db_path)
            self.assertEqual(len(hailo_only), 1)
            self.assertEqual(hailo_only[0]["original_model_name"], "yolov8n.onnx")

            searched = list_conversions(search="Opt 3", db_path=db_path)
            self.assertEqual(len(searched), 1)
            self.assertEqual(searched[0]["id"], rec_hailo["id"])

            # Single-file download (Hailo .hef) returns FileResponse
            resp_single = build_history_download_response(rec_hailo["id"], db_path=db_path)
            self.assertIsInstance(resp_single, FileResponse)
            self.assertEqual(resp_single.filename, "yolov8n.hef")

            # Multi-file download (Qualcomm .cpp + .bin) returns zip Response
            resp_zip = build_history_download_response(rec_qnn["id"], db_path=db_path)
            self.assertIsInstance(resp_zip, Response)
            self.assertEqual(resp_zip.media_type, "application/zip")

            # Delete Hailo record without deleting file from disk
            deleted_count = delete_conversions([rec_hailo["id"]], delete_files=False, db_path=db_path)
            self.assertEqual(deleted_count, 1)
            self.assertTrue(hef_file.is_file())
            self.assertIsNone(get_conversion(rec_hailo["id"], db_path=db_path))

            # Delete Qualcomm record AND delete its artifact files from disk
            deleted_count_2 = delete_conversions([rec_qnn["id"]], delete_files=True, db_path=db_path)
            self.assertEqual(deleted_count_2, 1)
            self.assertFalse(cpp_file.exists())
            self.assertFalse(bin_file.exists())

            with self.assertRaises(HTTPException):
                build_history_download_response(rec_qnn["id"], db_path=db_path)

    def test_qaihub_history_settings_and_artifact_discovery(self):
        from app.core.history_db import discover_artifacts, summarize_settings

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            dlc = out_dir / "detector.dlc"
            dlc.write_bytes(b"DLC_DATA")
            cfg = {
                "target": {"device": "Samsung Galaxy S24 (Family)", "runtime": "qnn_dlc"},
                "quantization": {"weights_bitwidth": 8, "act_bitwidth": 8},
                "output": {"directory": "output", "name": "detector"},
            }
            summary = summarize_settings("qaihub", cfg)
            self.assertIn("Samsung Galaxy S24 (Family)", summary)
            self.assertIn("qnn_dlc", summary)
            self.assertNotIn("W8/A8", summary)
            name, paths = discover_artifacts("qaihub", root, cfg)
            self.assertEqual(name, "detector.dlc")
            self.assertEqual(paths, [str(dlc.resolve())])

            # Hailo settings summary ignores unused quantization.* and reports hardware + flavor
            hailo_summary = summarize_settings(
                "hailo",
                {
                    "hardware": {"hw_arch": "hailo10h"},
                    "quantization": {"weights_bitwidth": 8, "act_bitwidth": 8},
                    "optimize": {"flavor": {"optimization_level": 3, "compression_level": 4}},
                },
            )
            self.assertEqual(hailo_summary, "hailo10h · Opt 3 / Comp 4")
            self.assertNotIn("W8/A8", hailo_summary)

            # NXP settings summary reports effective INT8 or FP16 precision
            self.assertEqual(
                summarize_settings("nxp", {"quantization": {"weights_bitwidth": 8, "act_bitwidth": 8}}),
                "INT8 (W8/A8)",
            )
            self.assertEqual(
                summarize_settings("nxp", {"quantization": {"weights_bitwidth": 16, "act_bitwidth": 16}}),
                "FP16 (W16/A16)",
            )

            # DEEPX (.dxnn) settings summary and artifact discovery
            dxnn = out_dir / "detector.dxnn"
            dx_json = out_dir / "dx_config.json"
            dxnn.write_bytes(b"DXNN_BINARY")
            dx_json.write_text('{"inputs": {}}')
            deepx_cfg = {
                "target": {"npu": "DX-M1"},
                "calibration": {"method": "ema"},
                "quantization": {"weights_bitwidth": 8, "act_bitwidth": 8},
                "output": {"directory": "output", "name": "detector"},
            }
            deepx_summary = summarize_settings("deepx", deepx_cfg)
            self.assertEqual(deepx_summary, "DX-M1 · INT8 · EMA")
            self.assertNotIn("W8/A8", deepx_summary)
            dx_name, dx_paths = discover_artifacts("deepx", root, deepx_cfg)
            self.assertEqual(dx_name, "detector.dxnn")
            self.assertEqual(dx_paths, [str(dxnn.resolve()), str(dx_json.resolve())])

    def test_db_migration_and_qaihub_fps_latency_recording(self):
        import sqlite3
        from vendor_containers.qaihub.cmon.app.convert import _extract_latency_and_fps
        from app.vendors.qaihub import QaiHubAdapter

        # 1. Existing DB without fps/latency_ms is safely migrated on init_db()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "legacy_history.db"
            with sqlite3.connect(str(db_path)) as conn:
                conn.execute(
                    """
                    CREATE TABLE conversions (
                        id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        vendor_slug TEXT NOT NULL,
                        vendor_name TEXT NOT NULL,
                        original_model_name TEXT NOT NULL,
                        io_details TEXT NOT NULL,
                        settings_summary TEXT NOT NULL,
                        status TEXT NOT NULL,
                        artifact_name TEXT NOT NULL,
                        artifact_paths TEXT NOT NULL
                    )
                    """
                )
                conn.commit()

            init_db(db_path)
            with sqlite3.connect(str(db_path)) as conn:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(conversions)").fetchall()}
            self.assertIn("fps", cols)
            self.assertIn("latency_ms", cols)

            # 2. Latency/FPS calculation and device name normalization
            from vendor_containers.qaihub.cmon.app.convert import _normalize_device_name
            self.assertEqual(
                _normalize_device_name("{'value': 8, 'label': 'QCS8550 (Proxy)'}"),
                "QCS8550 (Proxy)",
            )
            lat_ms, fps = _extract_latency_and_fps({"execution_summary": {"estimated_inference_time": 12500}})
            self.assertAlmostEqual(lat_ms, 12.5, places=3)
            self.assertAlmostEqual(fps, 80.0, places=3)

            # 3. ConversionJob extracts QAIHUB_METRICS from container logs and persists fps/latency_ms
            model_path = root / "models" / "yolov8n.onnx"
            _write_test_onnx(model_path)
            out_dir = root / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "hub_model.dlc").write_bytes(b"DLC")

            adapter = Mock()
            adapter.card_title = "Qualcomm AI Hub"
            adapter.active_config_path = root / "config.yaml"
            adapter.input_error.side_effect = QaiHubAdapter().input_error
            adapter.docker_image.return_value = "qaihub-local:1.0"
            adapter.docker_volumes.return_value = {str(root): {"bind": "/workspace/cmon", "mode": "rw"}}
            adapter.docker_command.side_effect = QaiHubAdapter().docker_command

            runner = Mock()
            runner.run_container.return_value = "qaihub-worker"
            runner.stream_logs.return_value = [
                b"Estimated latency: 12.50 ms | Throughput: 80.00 FPS\n",
                b"QAIHUB_METRICS: latency_ms=12.5000 fps=80.0000\n",
            ]
            runner.wait.return_value = 0

            cfg = {
                "model": {"path": "models/yolov8n.onnx"},
                "target": {"device": "Samsung Galaxy S24 (Family)", "runtime": "qnn_dlc"},
                "output": {"directory": "output", "name": "hub_model"},
            }
            job = ConversionJob("qaihub", cfg)
            job.start(adapter, lambda: runner)
            self.assertEqual(job.status, "completed")
            self.assertAlmostEqual(job.latency_ms, 12.5, places=3)
            self.assertAlmostEqual(job.fps, 80.0, places=3)

            rows = list_conversions(db_path=root / "history.db")
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(rows[0]["fps"], 80.0, places=3)
            self.assertAlmostEqual(rows[0]["latency_ms"], 12.5, places=3)

            # 4. Hailo HAR profile metric extraction and HAILO_METRICS log parsing
            from app.core.converter import extract_performance_metrics
            from vendor_containers.hailo.cmon.app.converter import extract_hailo_profile_metrics

            lat_1, fps_1 = extract_hailo_profile_metrics(
                ('{"fps": 250.0, "latency_ms": 4.0}', "layer,fps\n", {"hw_latency": 4.0}, {})
            )
            self.assertAlmostEqual(lat_1, 4.0, places=3)
            self.assertAlmostEqual(fps_1, 250.0, places=3)

            # Multi-context model without runtime_data returns (None, None) gracefully
            lat_mc, fps_mc = extract_hailo_profile_metrics(
                ('{"fps": "N/A", "latency": null}', "layer,fps\n", {}, {})
            )
            self.assertIsNone(lat_mc)
            self.assertIsNone(fps_mc)

            hailo_lat, hailo_fps = extract_performance_metrics([
                "Estimated latency: 4.00 ms | Throughput: 250.00 FPS\n",
                "HAILO_METRICS: latency_ms=4.0000 fps=250.0000\n",
            ])
            self.assertAlmostEqual(hailo_lat, 4.0, places=3)
            self.assertAlmostEqual(hailo_fps, 250.0, places=3)

    def test_conversion_job_records_history_on_completion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model_path = root / "models" / "yolov8n.onnx"
            _write_test_onnx(model_path)
            out_dir = root / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "exported.hef").write_bytes(b"HEF_CONTENT")

            adapter = Mock()
            adapter.card_title = "Hailo"
            adapter.active_config_path = root / "config.yaml"
            adapter.input_error.side_effect = HailoAdapter().input_error
            adapter.docker_image.return_value = "hailo-local:5.3"
            adapter.docker_volumes.return_value = {folder: {"bind": "/workspace/cmon", "mode": "rw"}}
            adapter.docker_command.side_effect = HailoAdapter().docker_command

            runner = Mock()
            runner.run_container.return_value = "worker-1"
            runner.stream_logs.return_value = [b"done\n"]
            runner.wait.return_value = 0

            cfg = {
                "model": {"path": "models/yolov8n.onnx"},
                "quantization": {"weights_bitwidth": 8, "act_bitwidth": 8},
                "optimize": {"flavor": {"optimization_level": 2, "compression_level": 1}},
                "output": {"directory": "output", "name": "exported"},
            }
            job = ConversionJob("hailo", cfg)
            job.start(adapter, lambda: runner)
            self.assertEqual(job.status, "completed")

            rows = list_conversions(db_path=root / "history.db")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["original_model_name"], "yolov8n.onnx")
            self.assertEqual(rows[0]["artifact_name"], "exported.hef")
            self.assertIn("in: images [1, 3, 64, 64] float32", rows[0]["io_details"])
            self.assertIn("out: output0 [1, 3, 64, 64] float32", rows[0]["io_details"])


if __name__ == "__main__":
    unittest.main()
