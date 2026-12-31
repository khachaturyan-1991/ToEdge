import unittest

from app.vendors.qualcomm import QualcommAdapter


class ControlTests(unittest.TestCase):
    def test_qairt_none_warning_matches_unscaled_image_values(self):
        field = next(f for f in QualcommAdapter().config_fields if f["key"] == "calibration.normalization.preset")
        self.assertIn("[0, 255]", field["warning_when"][2])
