"""Unit tests for Hailo NMS post-processing configuration, validation, and .alls patching."""

import sys
import tempfile
import unittest
from pathlib import Path

from app.services.workspace import is_field_disabled, is_field_visible, serialize_fields
from app.services.workspace import Workspace
from app.vendors.hailo import (
    HAILO_NMS_META_ARCHS,
    HailoAdapter,
    build_nms_config_payload,
    patch_alls_nms_postprocess,
    validate_hailo_nms_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HAILO_WORKER_DIR = REPO_ROOT / "vendor_containers" / "hailo" / "cmon" / "app"
if str(HAILO_WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(HAILO_WORKER_DIR))

import converter as hailo_converter  # noqa: E402


class HailoNmsConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.adapter = HailoAdapter()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _base_config(self, nms: dict | None = None) -> dict:
        cfg = {
            "hardware": {"hw_arch": "hailo10h"},
            "model": {"path": "models/test.onnx"},
            "output": {"directory": "output/", "name": "model"},
            "optimize": {"flavor": {"optimization_level": 2, "compression_level": 1}},
        }
        if nms is not None:
            cfg["optimize"]["nms"] = nms
        return cfg

    def test_config_fields_expose_nms_under_advanced(self) -> None:
        fields = {f["key"]: f for f in self.adapter.config_fields}
        for key in (
            "optimize.nms.meta_arch",
            "optimize.nms.bbox_decoding_only",
            "optimize.nms.nms_scores_th",
            "optimize.nms.nms_iou_th",
        ):
            self.assertIn(key, fields)
            self.assertTrue(fields[key]["advanced"])
            self.assertEqual(fields[key]["section"], "NMS Post-Processing")

        arch_field = fields["optimize.nms.meta_arch"]
        self.assertEqual(arch_field["type"], "select")
        self.assertEqual(arch_field["options"], ["", *HAILO_NMS_META_ARCHS])
        self.assertEqual(arch_field["option_labels"][""], "None (Disabled)")

        decode_field = fields["optimize.nms.bbox_decoding_only"]
        self.assertEqual(decode_field["type"], "checkbox")
        self.assertEqual(decode_field["default"], False)
        self.assertEqual(
            decode_field["on_change_updates"](True),
            {"optimize.nms.nms_scores_th": None, "optimize.nms.nms_iou_th": None},
        )
        self.assertEqual(decode_field["on_change_updates"](False), {})

        self.assertEqual(fields["optimize.nms.nms_scores_th"]["placeholder"], "0.2")
        self.assertEqual(fields["optimize.nms.nms_iou_th"]["placeholder"], "0.7")

    def test_disabled_when_rules_and_serialization(self) -> None:
        cfg = self._base_config(
            {
                "meta_arch": "",
                "bbox_decoding_only": False,
                "nms_scores_th": None,
                "nms_iou_th": None,
            }
        )
        fields_by_key = {f["key"]: f for f in self.adapter.config_fields}
        self.assertFalse(is_field_disabled(cfg, fields_by_key["optimize.nms.meta_arch"]))
        self.assertTrue(is_field_disabled(cfg, fields_by_key["optimize.nms.bbox_decoding_only"]))
        self.assertTrue(is_field_disabled(cfg, fields_by_key["optimize.nms.nms_scores_th"]))
        self.assertTrue(is_field_disabled(cfg, fields_by_key["optimize.nms.nms_iou_th"]))

        cfg["optimize"]["nms"]["meta_arch"] = "yolov8"
        self.assertFalse(is_field_disabled(cfg, fields_by_key["optimize.nms.bbox_decoding_only"]))
        self.assertFalse(is_field_disabled(cfg, fields_by_key["optimize.nms.nms_scores_th"]))
        self.assertFalse(is_field_disabled(cfg, fields_by_key["optimize.nms.nms_iou_th"]))

        cfg["optimize"]["nms"]["bbox_decoding_only"] = True
        self.assertFalse(is_field_disabled(cfg, fields_by_key["optimize.nms.bbox_decoding_only"]))
        self.assertTrue(is_field_disabled(cfg, fields_by_key["optimize.nms.nms_scores_th"]))
        self.assertTrue(is_field_disabled(cfg, fields_by_key["optimize.nms.nms_iou_th"]))
        self.assertTrue(is_field_visible(cfg, fields_by_key["optimize.nms.nms_scores_th"]))

        ws = Workspace(
            adapter=self.adapter,
            config=cfg,
            config_path=str(Path(self.tmp.name) / "config.yaml"),
            docker_version="5.3",
            version_options=["5.3"],
            installed_versions=["5.3"],
            config_mtime_ns=0,
        )
        serialized = {f["key"]: f for f in serialize_fields(ws)}
        self.assertTrue(serialized["optimize.nms.nms_scores_th"]["disabled"])
        self.assertEqual(serialized["optimize.nms.nms_scores_th"]["placeholder"], "0.2")
        self.assertEqual(serialized["optimize.nms.nms_iou_th"]["placeholder"], "0.7")

    def test_validation_rules(self) -> None:
        self.assertIsNone(validate_hailo_nms_config(None))
        self.assertIsNone(validate_hailo_nms_config({"meta_arch": ""}))
        for arch in HAILO_NMS_META_ARCHS:
            self.assertIsNone(
                validate_hailo_nms_config(
                    {"meta_arch": arch, "bbox_decoding_only": False, "nms_scores_th": 0.25, "nms_iou_th": 0.7}
                )
            )

        # Invalid meta_arch
        err = validate_hailo_nms_config({"meta_arch": "invalid_arch"})
        self.assertIsNotNone(err)
        self.assertIsNotNone(self.adapter.config_error(self._base_config({"meta_arch": "invalid_arch"})))

        # Invalid thresholds when bbox_decoding_only is False
        for bad in (-0.01, 1.01, True, "abc"):
            self.assertIsNotNone(
                validate_hailo_nms_config({"meta_arch": "yolov8", "bbox_decoding_only": False, "nms_scores_th": bad})
            )
            self.assertIsNotNone(
                validate_hailo_nms_config({"meta_arch": "yolov8", "bbox_decoding_only": False, "nms_iou_th": bad})
            )

        # Thresholds are ignored when bbox_decoding_only is True
        self.assertIsNone(
            validate_hailo_nms_config(
                {"meta_arch": "yolov5", "bbox_decoding_only": True, "nms_scores_th": 99.0, "nms_iou_th": -5.0}
            )
        )

    def test_patch_alls_and_config_payload_host_and_worker_parity(self) -> None:
        base = "normalization1 = normalization([0, 0, 0], [255, 255, 255])"

        for patch_fn, payload_fn in (
            (patch_alls_nms_postprocess, build_nms_config_payload),
            (hailo_converter.patch_alls_nms_postprocess, hailo_converter.build_nms_config_payload),
        ):
            # Unset meta_arch -> unchanged
            self.assertEqual(patch_fn(base, {"meta_arch": ""}), base)
            self.assertIsNone(payload_fn({"meta_arch": ""}))

            # Existing active nms_postprocess -> replaced in place preserving comments/surrounding lines
            with_existing = f"# keep comment\n{base}\nnms_postprocess(meta_arch=yolov5, engine=cpu)\n# trailing"
            replaced = patch_fn(
                with_existing,
                {"meta_arch": "yolov5", "bbox_decoding_only": False, "nms_scores_th": 0.001, "nms_iou_th": 0.7},
            )
            self.assertEqual(
                replaced,
                f"# keep comment\n{base}\nnms_postprocess(meta_arch=yolov5, engine=cpu, nms_scores_th=0.001, nms_iou_th=0.7)\n# trailing",
            )

            # Multi-line nms_postprocess with JSON path -> replaced in place cleanly
            with_multiline = (
                f"{base}\n"
                "nms_postprocess(\n"
                '    "nms_config.json",\n'
                "    meta_arch=yolov5,\n"
                "    engine=cpu,\n"
                ")"
            )
            replaced_ml = patch_fn(
                with_multiline,
                {"meta_arch": "yolov5", "bbox_decoding_only": False, "nms_scores_th": 0.001},
            )
            self.assertEqual(
                replaced_ml,
                f"{base}\nnms_postprocess(meta_arch=yolov5, engine=cpu, nms_scores_th=0.001)",
            )

            # Commented nms_postprocess -> preserved while appending active call
            with_commented = f"{base}\n# nms_postprocess(meta_arch=yolov5, engine=cpu)"
            appended = patch_fn(
                with_commented,
                {"meta_arch": "yolov5", "bbox_decoding_only": False, "nms_scores_th": 0.001},
            )
            self.assertEqual(
                appended,
                f"{base}\n# nms_postprocess(meta_arch=yolov5, engine=cpu)\nnms_postprocess(meta_arch=yolov5, engine=cpu, nms_scores_th=0.001)",
            )

            # bbox_decoding_only=True -> emits bbox_decoding_only=True, omits thresholds
            out_decode = patch_fn(
                base,
                {"meta_arch": "yolov5", "bbox_decoding_only": True, "nms_scores_th": 0.2, "nms_iou_th": 0.7},
            )
            self.assertIn("nms_postprocess(meta_arch=yolov5, engine=cpu, bbox_decoding_only=True)", out_decode)
            self.assertNotIn("nms_scores_th", out_decode)
            self.assertNotIn("nms_iou_th", out_decode)
            self.assertIsNone(
                payload_fn({"meta_arch": "yolov5", "bbox_decoding_only": True, "nms_scores_th": 0.2, "nms_iou_th": 0.7})
            )

            # bbox_decoding_only=False with thresholds -> inline thresholds
            out_inline = patch_fn(
                base,
                {"meta_arch": "yolov8", "bbox_decoding_only": False, "nms_scores_th": 0.2, "nms_iou_th": 0.7},
            )
            self.assertIn(
                "nms_postprocess(meta_arch=yolov8, engine=cpu, nms_scores_th=0.2, nms_iou_th=0.7)",
                out_inline,
            )
            self.assertNotIn("bbox_decoding_only", out_inline)
            self.assertEqual(
                payload_fn({"meta_arch": "yolov8", "bbox_decoding_only": False, "nms_scores_th": 0.2, "nms_iou_th": 0.7}),
                {"nms_scores_th": 0.2, "nms_iou_th": 0.7},
            )

            # Empty thresholds omitted
            out_defaults = patch_fn(
                base,
                {"meta_arch": "yolox", "bbox_decoding_only": False, "nms_scores_th": None, "nms_iou_th": ""},
            )
            self.assertIn("nms_postprocess(meta_arch=yolox, engine=cpu)", out_defaults)
            self.assertIsNone(
                payload_fn({"meta_arch": "yolox", "bbox_decoding_only": False, "nms_scores_th": None, "nms_iou_th": ""})
            )

            # External nms_config.json path
            out_json = patch_fn(
                base,
                {"meta_arch": "ssd", "bbox_decoding_only": False, "nms_scores_th": 0.3, "nms_iou_th": 0.6},
                config_json_path="nms_config.json",
            )
            self.assertIn('nms_postprocess("nms_config.json", meta_arch=ssd, engine=cpu)', out_json)

    def test_summarize_settings_includes_nms_arch(self) -> None:
        self.assertNotIn("NMS", self.adapter.summarize_settings(self._base_config({"meta_arch": ""})))
        self.assertIn("NMS yolov8", self.adapter.summarize_settings(self._base_config({"meta_arch": "yolov8"})))

    def test_json_backed_nms_validation_and_warning(self) -> None:
        from unittest.mock import patch
        from app.services.workspace import field_warning
        from app.vendors.hailo import extract_alls_nms_json_path

        cmon = Path(self.tmp.name)
        alls = cmon / "model_script.alls"
        alls.write_text('nms_postprocess("configs/nms_yolov5.json", meta_arch=yolov5, engine=cpu)\n', encoding="utf-8")

        self.assertEqual(
            extract_alls_nms_json_path(alls.read_text(encoding="utf-8")),
            "configs/nms_yolov5.json",
        )
        self.assertIsNone(
            extract_alls_nms_json_path('# nms_postprocess("ignored.json", meta_arch=yolov5)\n')
        )

        cfg_disabled = self._base_config({"meta_arch": ""})
        cfg_disabled["optimize"]["model_script"] = "model_script.alls"
        with patch.object(HailoAdapter, "cmon_dir", new=cmon):
            # Missing JSON triggers config_error
            err = self.adapter.config_error(cfg_disabled)
            self.assertIsNotNone(err)
            self.assertIn("configs/nms_yolov5.json", err)
            self.assertIn("NMS Meta-Architecture", err)

            # Path traversal blocked
            alls.write_text('nms_postprocess("../escape.json", meta_arch=yolov5)\n', encoding="utf-8")
            trav_err = self.adapter.config_error(cfg_disabled)
            self.assertIsNotNone(trav_err)
            self.assertIn("outside", trav_err)

            # Existing JSON inside cmon passes validation
            alls.write_text('nms_postprocess("configs/nms_yolov5.json", meta_arch=yolov5)\n', encoding="utf-8")
            json_path = cmon / "configs" / "nms_yolov5.json"
            json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text("{}", encoding="utf-8")
            self.assertIsNone(self.adapter.config_error(cfg_disabled))

            # UI meta_arch set + JSON-backed .alls triggers replacement warning
            cfg_enabled = self._base_config({"meta_arch": "yolov5"})
            cfg_enabled["optimize"]["model_script"] = "model_script.alls"
            fields = {f["key"]: f for f in self.adapter.config_fields}
            warn = field_warning(cfg_enabled, fields["optimize.nms.meta_arch"])
            self.assertIsNotNone(warn)
            self.assertIn("configs/nms_yolov5.json", warn)
            self.assertIn("replace", warn)


if __name__ == "__main__":
    unittest.main()
