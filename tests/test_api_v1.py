"""Tests for the `/api/v1` JSON API and the shared workspace service (Docker mocked)."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from onnx import TensorProto, helper

from app.api import v1
from app.core.config import load_config
from app.vendors.nxp import NxpAdapter

HEADERS = {"X-ToEdge-Client": "web"}


def _onnx_bytes(shape=(1, 3, 32, 32)) -> bytes:
    inp = helper.make_tensor_value_info("image", TensorProto.FLOAT, list(shape))
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, list(shape))
    graph = helper.make_graph([helper.make_node("Identity", ["image"], ["out"])], "g", [inp], [out])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]).SerializeToString()


class ApiV1Tests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name) / "nxp" / "cmon"
        root.mkdir(parents=True)

        class TempNxp(NxpAdapter):
            @property
            def active_config_path(self):
                return root / "config.yaml"

        self.adapter = TempNxp()
        self.root = root
        app = FastAPI()
        app.include_router(v1.router)
        self.client = TestClient(app)
        self._patches = [
            patch.object(v1, "get_vendor_adapter", lambda slug: self.adapter if slug == "nxp" else None),
            patch("app.services.workspace.list_installed_vendor_versions", return_value=["1.0"]),
            patch("app.services.workspace.check_vendor_image", return_value=None),
            patch("app.services.uploads.run_onnx_profiler", return_value={"ok": False}),
            patch.dict(os.environ, {"TOEDGE_HISTORY_DB": str(Path(self._tmp.name) / "history.db")}),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    def test_workspace_without_model_explains_why_export_is_blocked(self):
        res = self.client.get("/api/v1/vendors/nxp/workspace")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["vendor"]["slug"], "nxp")
        self.assertFalse(body["readiness"]["ready"])
        self.assertIn("Upload an ONNX model", body["readiness"]["reason"])
        self.assertEqual(body["sdk"]["version"], "1.0")
        keys = {f["key"] for f in body["fields"]}
        self.assertIn("output.name", keys)
        self.assertEqual(body["export"]["status"], "idle")

    def test_mutations_require_the_client_header(self):
        res = self.client.patch("/api/v1/vendors/nxp/config", json={"key": "output.name", "value": "x"})
        self.assertEqual(res.status_code, 403)

    def test_cross_origin_mutations_are_refused(self):
        res = self.client.patch(
            "/api/v1/vendors/nxp/config",
            json={"key": "output.name", "value": "x"},
            headers={**HEADERS, "Origin": "http://evil.example"},
        )
        self.assertEqual(res.status_code, 403)

    def test_update_config_saves_known_keys_and_rejects_unknown_ones(self):
        res = self.client.patch("/api/v1/vendors/nxp/config", json={"key": "output.name", "value": "edge_model"}, headers=HEADERS)
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(load_config(str(self.root / "config.yaml"))["output"]["name"], "edge_model")
        name_field = next(f for f in res.json()["fields"] if f["key"] == "output.name")
        self.assertEqual(name_field["value"], "edge_model")

        bad = self.client.patch("/api/v1/vendors/nxp/config", json={"key": "../../etc", "value": 1}, headers=HEADERS)
        self.assertEqual(bad.status_code, 400)

    def test_model_upload_selects_model_and_reports_inputs(self):
        res = self.client.put(
            "/api/v1/vendors/nxp/model?filename=net.onnx",
            content=_onnx_bytes(),
            headers={**HEADERS, "Content-Type": "application/octet-stream"},
        )
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertTrue(body["result"]["model_path"].endswith("/net.onnx"))
        self.assertEqual(body["workspace"]["model"]["inputs"][0]["name"], "image")
        self.assertTrue((self.root / body["result"]["model_path"]).is_file())
        self.assertFalse(any(p.name.startswith(".staging_") for p in (self.root / "models").iterdir()))

    def test_model_upload_simplify_selects_simplified_and_falls_back_with_warning(self):
        payload = _onnx_bytes()

        def fake_profiler_ok(cmon_dir: Path, rel_path: str, simplify: bool) -> dict:
            self.assertTrue(simplify)
            orig = cmon_dir / rel_path
            simp_rel = str(Path(rel_path).with_name("net.simplified.onnx"))
            (cmon_dir / simp_rel).write_bytes(payload)
            self.assertTrue(orig.is_file())
            return {"ok": True, "simplified_rel_path": simp_rel, "warning": None}

        with patch("app.services.uploads.run_onnx_profiler", side_effect=fake_profiler_ok):
            res = self.client.put(
                "/api/v1/vendors/nxp/model?filename=net.onnx&simplify=true",
                content=payload,
                headers={**HEADERS, "Content-Type": "application/octet-stream"},
            )
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertTrue(body["result"]["model_path"].endswith("/net.simplified.onnx"))
        self.assertIsNone(body["result"]["simplify_warning"])
        self.assertEqual(body["workspace"]["model"]["path"], body["result"]["model_path"])
        orig_path = Path(body["result"]["model_path"]).with_name("net.onnx")
        self.assertTrue((self.root / orig_path).is_file())

        def fake_profiler_skip(cmon_dir: Path, rel_path: str, simplify: bool) -> dict:
            self.assertTrue(simplify)
            return {"ok": True, "simplified_rel_path": None, "warning": "onnxsim not available"}

        with patch("app.services.uploads.run_onnx_profiler", side_effect=fake_profiler_skip):
            res2 = self.client.put(
                "/api/v1/vendors/nxp/model?filename=net.onnx&simplify=true",
                content=payload,
                headers={**HEADERS, "Content-Type": "application/octet-stream"},
            )
        self.assertEqual(res2.status_code, 200, res2.text)
        body2 = res2.json()
        self.assertTrue(body2["result"]["model_path"].endswith("/net.onnx"))
        self.assertEqual(body2["result"]["simplify_warning"], "onnxsim not available")
        self.assertEqual(body2["workspace"]["model"]["path"], body2["result"]["model_path"])

    def test_model_upload_rejects_wrong_extension_and_oversize(self):
        res = self.client.put("/api/v1/vendors/nxp/model?filename=net.txt", content=b"x", headers=HEADERS)
        self.assertEqual(res.status_code, 400)
        with patch("app.services.uploads.max_onnx_upload_bytes", return_value=10):
            res = self.client.put("/api/v1/vendors/nxp/model?filename=net.onnx", content=_onnx_bytes(), headers=HEADERS)
        self.assertEqual(res.status_code, 400)
        self.assertIn("maximum allowed size", res.json()["detail"])
        models = self.root / "models"
        self.assertFalse(models.exists() and any(models.iterdir()))

    def test_calibration_upload_publishes_images(self):
        import io
        from PIL import Image

        def png() -> bytes:
            buf = io.BytesIO()
            Image.new("RGB", (40, 30), (10, 20, 30)).save(buf, format="PNG")
            return buf.getvalue()

        self.client.put("/api/v1/vendors/nxp/model?filename=net.onnx", content=_onnx_bytes(), headers=HEADERS)
        files = [("files", ("a.png", png(), "image/png")), ("files", ("a.png", png(), "image/png"))]
        res = self.client.post("/api/v1/vendors/nxp/calibration", files=files, headers=HEADERS)
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(res.json()["workspace"]["calibration"]["source"], "uploaded")
        self.assertEqual(len(list((self.root / "calibration" / "images").iterdir())), 2)

    def test_export_refuses_when_not_ready(self):
        res = self.client.post("/api/v1/vendors/nxp/export", headers=HEADERS)
        self.assertEqual(res.status_code, 400)
        self.assertIn("Upload an ONNX model", res.json()["detail"])

    def test_unknown_vendor_is_404(self):
        self.assertEqual(self.client.get("/api/v1/vendors/nope/workspace").status_code, 404)

    def test_history_lists_rows(self):
        from app.core.history_db import record_conversion

        record_conversion(
            run_id="c" * 32,
            vendor_slug="nxp",
            vendor_name="NXP",
            original_model_name="net.onnx",
            io_details="image",
            settings_summary="W8/A8",
            status="completed",
            artifact_name="net.tflite",
            artifact_paths=[],
        )
        rows = self.client.get("/api/v1/history", params={"vendor": "nxp"}).json()
        self.assertEqual([r["id"] for r in rows], ["c" * 32])

    def test_history_run_detail_has_provenance_and_artifacts(self):
        from app.core.history_db import record_conversion

        record_conversion(
            run_id="d" * 32,
            vendor_slug="nxp",
            vendor_name="NXP",
            original_model_name="net.onnx",
            io_details="image",
            settings_summary="W8/A8",
            status="completed",
            artifact_name="net.tflite",
            artifact_paths=[str(self.root / "output" / "net.tflite")],
            fps=120.0,
            latency_ms=8.3,
            metric_source="measured",
        )
        detail = self.client.get(f"/api/v1/history/{'d' * 32}").json()
        self.assertEqual(detail["provenance"]["label"], "Hardware-measured")
        self.assertEqual(detail["artifacts"][0]["filename"], "net.tflite")
        # Outside an approved vendor workspace, so it is listed but not offered for download.
        self.assertFalse(detail["artifacts"][0]["available"])
        self.assertEqual(self.client.get(f"/api/v1/history/{'e' * 32}").status_code, 404)

    def test_fields_report_default_and_modified(self):
        def pad_field():
            fields = self.client.get("/api/v1/vendors/nxp/workspace").json()["fields"]
            return next(f for f in fields if f["key"] == "calibration.preprocessing.pad_value")

        before = pad_field()
        self.assertFalse(before["modified"])
        self.client.patch(
            "/api/v1/vendors/nxp/config",
            json={"key": "calibration.preprocessing.pad_value", "value": before["default"] + 1},
            headers=HEADERS,
        )
        self.assertTrue(pad_field()["modified"])
        self.client.patch(
            "/api/v1/vendors/nxp/config",
            json={"key": "calibration.preprocessing.pad_value", "value": before["default"]},
            headers=HEADERS,
        )
        self.assertFalse(pad_field()["modified"])

    def test_export_snapshot_reports_start_and_finish_times(self):
        from types import SimpleNamespace

        from app.services import exports

        job = SimpleNamespace(
            status="completed", run_id="f" * 32, logs=["done\n"], error=None, fps=None, latency_ms=None,
            metric_source=None, metric_meta={}, calibration_source="synthetic",
            config={"model": {"path": "models/abc/net.onnx"}},
        )
        with patch.dict(exports._LATEST_JOBS, {"nxp": job}), patch.dict(exports._JOB_TIMES, {"nxp": (100.0, 160.0)}):
            snap = self.client.get("/api/v1/vendors/nxp/export").json()
        self.assertEqual((snap["started_at"], snap["finished_at"]), (100.0, 160.0))
        self.assertEqual(snap["model_name"], "net.onnx")
        idle = self.client.get("/api/v1/vendors/nxp/export").json()
        self.assertIsNone(idle["started_at"])

    def test_clear_model_leaves_calibration_intact(self):
        up = self.client.put(
            "/api/v1/vendors/nxp/model?filename=net.onnx",
            content=_onnx_bytes(),
            headers={**HEADERS, "Content-Type": "application/octet-stream"},
        )
        self.assertEqual(up.status_code, 200, up.text)
        model_rel = up.json()["result"]["model_path"]
        model_file = self.root / model_rel
        self.assertTrue(model_file.is_file())

        # Create calibration directory & marker image
        cal_images = self.root / "calibration" / "images"
        cal_images.mkdir(parents=True, exist_ok=True)
        marker = cal_images / "sample.png"
        marker.write_bytes(b"fake-png")

        # Ensure calibration.input_shape and calibration.dtype exist in config.yaml
        cfg_path = self.root / "config.yaml"
        cfg = load_config(str(cfg_path))
        cfg.setdefault("calibration", {})["input_shape"] = [1, 3, 32, 32]
        cfg["calibration"]["dtype"] = "float32"
        cfg["calibration"]["directory"] = "calibration/"
        from app.core.config import save_config
        save_config(cfg, str(cfg_path))

        res = self.client.delete("/api/v1/vendors/nxp/model", headers=HEADERS)
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertIsNone(body["model"]["path"])
        self.assertEqual(body["model"]["inputs"], [])
        self.assertFalse(model_file.exists())
        # Calibration untouched
        self.assertTrue(marker.is_file())
        saved = load_config(str(cfg_path))
        self.assertEqual(saved["model"]["path"], "")
        self.assertEqual(saved["model"]["inputs"], [])
        self.assertNotIn("input_shape", saved.get("calibration", {}))
        self.assertNotIn("dtype", saved.get("calibration", {}))
        self.assertEqual(saved["calibration"]["directory"], "calibration/")

    def test_clear_calibration_falls_back_to_synthetic(self):
        cal_images = self.root / "calibration" / "images"
        cal_images.mkdir(parents=True, exist_ok=True)
        (cal_images / "sample.png").write_bytes(b"fake-png")
        (self.root / "calibration" / "data.npy").write_bytes(b"fake-npy")

        cfg_path = self.root / "config.yaml"
        self.client.patch("/api/v1/vendors/nxp/config", json={"key": "output.name", "value": "m"}, headers=HEADERS)
        cfg = load_config(str(cfg_path))
        cfg.setdefault("calibration", {})["directory"] = "calibration/"
        from app.core.config import save_config
        save_config(cfg, str(cfg_path))

        res = self.client.delete("/api/v1/vendors/nxp/calibration", headers=HEADERS)
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertFalse((self.root / "calibration").exists())
        self.assertNotEqual(body["calibration"]["source"], "uploaded")
        self.assertEqual(body["calibration"]["image_count"], 0)
        saved = load_config(str(cfg_path))
        self.assertEqual(saved["calibration"]["directory"], "")

    def test_clear_endpoints_return_409_when_busy_or_locked(self):
        with patch("app.api.v1.exports.is_workspace_busy", return_value=True):
            self.assertEqual(self.client.delete("/api/v1/vendors/nxp/model", headers=HEADERS).status_code, 409)
            self.assertEqual(self.client.delete("/api/v1/vendors/nxp/calibration", headers=HEADERS).status_code, 409)

        from app.core.converter import get_export_lock
        lock = get_export_lock("nxp")
        self.assertTrue(lock.acquire(blocking=False))
        try:
            self.assertEqual(self.client.delete("/api/v1/vendors/nxp/model", headers=HEADERS).status_code, 409)
            self.assertEqual(self.client.delete("/api/v1/vendors/nxp/calibration", headers=HEADERS).status_code, 409)
        finally:
            lock.release()


class WorkspaceServiceTests(unittest.TestCase):
    def test_visibility_and_warning_rules(self):
        from app.services.workspace import field_warning, is_field_visible

        cfg = {"calibration": {"normalization": {"preset": "custom"}}}
        self.assertTrue(is_field_visible(cfg, {"visible_when": ("calibration.normalization.preset", "custom")}))
        self.assertFalse(is_field_visible(cfg, {"visible_when": ("calibration.normalization.preset", ("none",))}))
        self.assertEqual(
            field_warning(cfg, {"warning_when": ("calibration.normalization.preset", ["custom"], "Check values")}),
            "Check values",
        )
        self.assertIsNone(field_warning(cfg, {"warning_when": ("calibration.normalization.preset", "none", "x")}))


if __name__ == "__main__":
    unittest.main()
