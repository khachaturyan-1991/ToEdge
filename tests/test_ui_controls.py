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
