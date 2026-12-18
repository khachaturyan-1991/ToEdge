"""Unit and API tests for exportable/importable conversion recipes (workspace + history)."""
from __future__ import annotations

import io
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import zipfile

from fastapi import FastAPI
from fastapi.testclient import TestClient
from onnx import TensorProto, helper
import yaml

from app.api import v1
from app.core.config import load_config, save_config
from app.core.history_db import get_conversion, init_db, record_conversion
from app.services.recipes import EXCLUDED_RECIPE_KEYS, build_recipe, dump_recipe_yaml
from app.vendors.nxp import NxpAdapter

HEADERS = {"X-ToEdge-Client": "web"}


def _onnx_bytes(shape=(1, 3, 32, 32)) -> bytes:
    inp = helper.make_tensor_value_info("image", TensorProto.FLOAT, list(shape))
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, list(shape))
    graph = helper.make_graph([helper.make_node("Identity", ["image"], ["out"])], "g", [inp], [out])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]).SerializeToString()


class RecipeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmp.name)
        self.cmon = self.tmp_root / "nxp" / "cmon"
        self.cmon.mkdir(parents=True)

        class TempNxp(NxpAdapter):
            @property
            def active_config_path(self):
                return self.cmon_dir_override / "config.yaml"

            @property
            def cmon_dir_override(self):
                return self._cmon

        TempNxp._cmon = self.cmon
        self.adapter = TempNxp()

        app = FastAPI()
        app.include_router(v1.router)
        self.client = TestClient(app)
        self.db_path = self.tmp_root / "history.db"
        self._patches = [
            patch.object(v1, "get_vendor_adapter", lambda slug: self.adapter if slug == "nxp" else None),
            patch("app.services.workspace.list_installed_vendor_versions", return_value=["1.0"]),
            patch("app.services.workspace.check_vendor_image", return_value=None),
            patch("app.services.uploads.run_onnx_profiler", return_value={"ok": False}),
            patch.dict(os.environ, {"TOEDGE_HISTORY_DB": str(self.db_path)}),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    def test_build_recipe_sanitizes_local_paths_and_keeps_basic_and_advanced_settings(self):
        cfg = {
            "docker_version": "1.0",
            "model": {"path": "models/abc/net.onnx", "inputs": [{"name": "image", "shape": [1, 3, 32, 32], "dtype": "float32"}]},
            "calibration": {"directory": "calibration/"},
            "target": {"soc": "imx95"},
            "quantization": {"weights_bitwidth": 16, "act_bitwidth": 16},
            "output": {"directory": "output/", "_base_directory": "output/", "name": "custom_out"},
        }
        recipe = build_recipe(self.adapter, cfg)
        self.assertEqual(recipe["recipe_version"], 1)
        self.assertEqual(recipe["vendor"], "nxp")
        self.assertEqual(recipe["docker_version"], "1.0")
        settings = recipe["settings"]
        for bad_key in EXCLUDED_RECIPE_KEYS:
            self.assertNotIn(bad_key, settings)
        self.assertEqual(settings["target.soc"], "imx95")
        self.assertEqual(settings["quantization.weights_bitwidth"], 16)
        self.assertEqual(settings["quantization.act_bitwidth"], 16)
        self.assertEqual(settings["output.name"], "custom_out")

    def test_recipe_export_import_round_trip_preserves_uploaded_model_and_calibration(self):
        # Upload a model so model.path and model.inputs exist in config.yaml
        up = self.client.put(
            "/api/v1/vendors/nxp/model?filename=net.onnx",
            content=_onnx_bytes(),
            headers={**HEADERS, "Content-Type": "application/octet-stream"},
        )
        self.assertEqual(up.status_code, 200)
        original_model_path = up.json()["workspace"]["model"]["path"]

        # Change basic + advanced settings and export recipe (imx8mp supports FP16 W16/A16)
        self.client.patch("/api/v1/vendors/nxp/config", json={"key": "target.soc", "value": "imx8mp"}, headers=HEADERS)
        self.client.patch("/api/v1/vendors/nxp/config", json={"key": "calibration.preprocessing.resize_strategy", "value": "center_crop"}, headers=HEADERS)
        self.client.patch("/api/v1/vendors/nxp/config", json={"key": "quantization.weights_bitwidth", "value": 16}, headers=HEADERS)
        self.client.patch("/api/v1/vendors/nxp/config", json={"key": "quantization.act_bitwidth", "value": 16}, headers=HEADERS)
        self.client.patch("/api/v1/vendors/nxp/config", json={"key": "output.name", "value": "exported_name"}, headers=HEADERS)

        exp = self.client.get("/api/v1/vendors/nxp/recipe")
        self.assertEqual(exp.status_code, 200)
        self.assertIn('attachment; filename="nxp-recipe.yaml"', exp.headers["content-disposition"])
        exported_recipe = yaml.safe_load(exp.text)
        self.assertEqual(exported_recipe["settings"]["target.soc"], "imx8mp")
        self.assertEqual(exported_recipe["settings"]["calibration.preprocessing.resize_strategy"], "center_crop")
        self.assertEqual(exported_recipe["settings"]["quantization.weights_bitwidth"], 16)
        self.assertNotIn("model.path", exported_recipe["settings"])

        # Reset workspace settings back to defaults while keeping the uploaded model
        self.client.patch("/api/v1/vendors/nxp/config", json={"key": "calibration.preprocessing.resize_strategy", "value": "letterbox"}, headers=HEADERS)
        self.client.patch("/api/v1/vendors/nxp/config", json={"key": "quantization.weights_bitwidth", "value": 8}, headers=HEADERS)
        self.client.patch("/api/v1/vendors/nxp/config", json={"key": "quantization.act_bitwidth", "value": 8}, headers=HEADERS)
        self.client.patch("/api/v1/vendors/nxp/config", json={"key": "output.name", "value": "model"}, headers=HEADERS)

        # Import exported YAML recipe
        imp = self.client.post(
            "/api/v1/vendors/nxp/recipe",
            files={"file": ("nxp-recipe.yaml", exp.text.encode("utf-8"), "application/x-yaml")},
            headers=HEADERS,
        )
        self.assertEqual(imp.status_code, 200, imp.text)
        ws = imp.json()
        self.assertEqual(ws["model"]["path"], original_model_path)
        fields = {f["key"]: f["value"] for f in ws["fields"]}
        self.assertEqual(fields["target.soc"], "imx8mp")
        self.assertEqual(fields["calibration.preprocessing.resize_strategy"], "center_crop")
        self.assertEqual(fields["quantization.weights_bitwidth"], 16)
        self.assertEqual(fields["quantization.act_bitwidth"], 16)
        self.assertEqual(fields["output.name"], "exported_name")

        disk_cfg = load_config(str(self.cmon / "config.yaml"))
        self.assertEqual(disk_cfg["model"]["path"], original_model_path)
        self.assertEqual(disk_cfg["target"]["soc"], "imx8mp")

    def test_recipe_import_rejects_mismatch_invalid_keys_and_busy_workspace(self):
        wrong_vendor = dump_recipe_yaml({"recipe_version": 1, "vendor": "hailo", "settings": {}})
        r1 = self.client.post(
            "/api/v1/vendors/nxp/recipe",
            files={"file": ("bad.yaml", wrong_vendor.encode("utf-8"), "application/x-yaml")},
            headers=HEADERS,
        )
        self.assertEqual(r1.status_code, 400)
        self.assertIn("hailo", r1.json()["detail"])

        disallowed_path = json.dumps({"recipe_version": 1, "vendor": "nxp", "settings": {"model.path": "evil.onnx"}})
        r2 = self.client.post(
            "/api/v1/vendors/nxp/recipe",
            files={"file": ("bad.json", disallowed_path.encode("utf-8"), "application/json")},
            headers=HEADERS,
        )
        self.assertEqual(r2.status_code, 400)
        self.assertIn("Disallowed or unknown", r2.json()["detail"])

        invalid_combo = dump_recipe_yaml(
            {"recipe_version": 1, "vendor": "nxp", "settings": {"quantization.weights_bitwidth": 8, "quantization.act_bitwidth": 16}}
        )
        r3 = self.client.post(
            "/api/v1/vendors/nxp/recipe",
            files={"file": ("bad.yaml", invalid_combo.encode("utf-8"), "application/x-yaml")},
            headers=HEADERS,
        )
        self.assertEqual(r3.status_code, 400)

        with patch("app.api.v1.exports.is_workspace_busy", return_value=True):
            r4 = self.client.post(
                "/api/v1/vendors/nxp/recipe",
                files={"file": ("ok.yaml", dump_recipe_yaml({"recipe_version": 1, "vendor": "nxp", "settings": {}}).encode("utf-8"))},
                headers=HEADERS,
            )
            self.assertEqual(r4.status_code, 409)

    def test_history_recipe_migration_persistence_and_downloads(self):
        # Create legacy DB without recipe_json column and verify init_db migrates safely
        with sqlite3.connect(str(self.db_path)) as conn:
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
        init_db(self.db_path)

        out_dir = self.tmp_root / "jobs" / "run12345"
        out_dir.mkdir(parents=True)
        artifact = out_dir / "model.tflite"
        artifact.write_bytes(b"TFL3-DATA")

        recipe = build_recipe(self.adapter, {"target": {"soc": "imx95"}})
        rec = record_conversion(
            run_id="run12345abcdef",
            vendor_slug="nxp",
            vendor_name="NXP",
            original_model_name="net.onnx",
            io_details="image [1, 3, 32, 32]",
            settings_summary="imx95",
            status="completed",
            artifact_name="model.tflite",
            artifact_paths=[str(artifact)],
            recipe_json=json.dumps(recipe),
            db_path=self.db_path,
        )
        self.assertTrue(rec["has_recipe"])
        loaded = get_conversion("run12345abcdef", db_path=self.db_path)
        assert loaded is not None
        self.assertTrue(loaded["has_recipe"])

        # Download standalone recipe
        r_rec = self.client.get("/api/v1/history/run12345abcdef/recipe")
        self.assertEqual(r_rec.status_code, 200)
        self.assertIn('attachment; filename="nxp-run12345-recipe.yaml"', r_rec.headers["content-disposition"])
        parsed_rec = yaml.safe_load(r_rec.text)
        self.assertEqual(parsed_rec["settings"]["target.soc"], "imx95")

        # Default download remains raw binary for single-file artifact
        with patch("app.api.downloads.is_approved_artifact_path", return_value=True):
            r_raw = self.client.get("/api/v1/history/run12345abcdef/download")
            self.assertEqual(r_raw.status_code, 200)
            self.assertEqual(r_raw.content, b"TFL3-DATA")

            # include_recipe=true returns a zip containing artifact + recipe.yaml
            r_zip = self.client.get("/api/v1/history/run12345abcdef/download?include_recipe=true")
            self.assertEqual(r_zip.status_code, 200)
            self.assertEqual(r_zip.headers["content-type"], "application/zip")
            with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
                names = set(zf.namelist())
                self.assertEqual(names, {"model.tflite", "recipe.yaml"})
                self.assertEqual(zf.read("model.tflite"), b"TFL3-DATA")
                z_rec = yaml.safe_load(zf.read("recipe.yaml").decode("utf-8"))
                self.assertEqual(z_rec["settings"]["target.soc"], "imx95")


if __name__ == "__main__":
    unittest.main()
