import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import snap_boxes


class ApplyRuleTests(unittest.TestCase):
    def test_x1(self):
        box, err = snap_boxes.apply_rule({"x1": 36}, (30.0, 100.0, 200.0, 200.0), 1126, 2436)
        self.assertIsNone(err)
        self.assertEqual(box, (36.0, 100.0, 200.0, 200.0))

    def test_x2(self):
        box, err = snap_boxes.apply_rule({"x2": 930}, (100.0, 0.0, 500.0, 50.0), 1126, 2436)
        self.assertIsNone(err)
        self.assertEqual(box, (100.0, 0.0, 930.0, 50.0))

    def test_width_with_x1(self):
        box, _ = snap_boxes.apply_rule({"x1": 196, "width": 703}, (190.0, 100.0, 890.0, 200.0), 1126, 2436)
        self.assertEqual(box[0], 196.0)
        self.assertEqual(box[2], 899.0)

    def test_height_keeps_center(self):
        box, _ = snap_boxes.apply_rule({"height": 330}, (10.0, 100.0, 200.0, 410.0), 1126, 2436)
        self.assertAlmostEqual(box[1], 90.0)
        self.assertAlmostEqual(box[3], 420.0)

    def test_height_ladder_nearest(self):
        box, _ = snap_boxes.apply_rule({"height_ladder": [131, 199, 260, 330]},
                                       (10.0, 100.0, 200.0, 305.0), 1126, 2436)  # h=205 → 199
        self.assertAlmostEqual(box[3] - box[1], 199.0)
        box, _ = snap_boxes.apply_rule({"height_ladder": [131, 199, 260, 330]},
                                       (10.0, 100.0, 200.0, 370.0), 1126, 2436)  # h=270 → 260
        self.assertAlmostEqual(box[3] - box[1], 260.0)

    def test_box_rule(self):
        box, err = snap_boxes.apply_rule({"box": [17, 292, 1091, 432]}, (10.0, 10.0, 20.0, 20.0), 1126, 2436)
        self.assertIsNone(err)
        self.assertEqual(box, (17.0, 292.0, 1091.0, 432.0))

    def test_center_x(self):
        box, _ = snap_boxes.apply_rule({"center_x": 563}, (344.0, 0.0, 652.0, 40.0), 1126, 2436)
        self.assertAlmostEqual((box[0] + box[2]) / 2, 563.0)

    def test_invalid_box_error(self):
        box, err = snap_boxes.apply_rule({"x1": 500}, (100.0, 100.0, 200.0, 200.0), 1126, 2436)
        self.assertIsNone(box)
        self.assertIsNotNone(err)

    def test_clamp(self):
        box, err = snap_boxes.apply_rule({"box": [-5, 0, 1200, 2436]}, (0.0, 0.0, 10.0, 10.0), 1126, 2436)
        self.assertIsNone(err)
        self.assertEqual(box, (0.0, 0.0, 1126.0, 2436.0))


if __name__ == "__main__":
    unittest.main()
