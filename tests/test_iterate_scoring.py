import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from iterate_lib import scoring


class ScoringTests(unittest.TestCase):
    def test_no_detect_high_score(self):
        sig = scoring.compute_signals([], [], 1126, 2436)
        self.assertTrue(sig["no_detect"])
        self.assertEqual(scoring.score_signals(sig), 2.0)

    def test_low_conf_and_near(self):
        dets = [
            {"cls": 0, "conf": 0.3, "box": (100, 300, 400, 400)},
            {"cls": 0, "conf": 0.55, "box": (100, 500, 400, 600)},
            {"cls": 0, "conf": 0.9, "box": (100, 700, 400, 800)},
        ]
        sig = scoring.compute_signals(dets, [], 1126, 2436)
        self.assertEqual(sig["n_det"], 3)
        self.assertEqual(sig["n_low_conf"], 1)
        self.assertEqual(sig["n_near"], 1)
        self.assertFalse(sig["no_detect"])

    def test_ocr_miss_and_band(self):
        dets = [{"cls": 0, "conf": 0.9, "box": (100, 500, 400, 600)}]
        ocr = [
            {"x": 200, "y": 550, "text": "covered"},
            {"x": 800, "y": 800, "text": "missed"},
            {"x": 200, "y": 50, "text": "status bar"},
            {"x": 200, "y": 2350, "text": "input"},
        ]
        sig = scoring.compute_signals(dets, ocr, 1126, 2436)
        self.assertEqual(sig["ocr_miss"], 1)

    def test_rare_hits(self):
        ocr = [{"x": 200, "y": 500, "text": "这个红包真大"},
               {"x": 200, "y": 600, "text": "普通消息"}]
        sig = scoring.compute_signals([], ocr, 1126, 2436)
        self.assertEqual(sig["rare_hits"], 1)

    def test_score_formula(self):
        sig = {"no_detect": False, "n_low_conf": 3, "ocr_miss": 2, "n_near": 4}
        expected = 1.0 * 3 / 5 + 1.5 * 2 / 5 + 0.5 * 4 / 5
        self.assertAlmostEqual(scoring.score_signals(sig), expected)


if __name__ == "__main__":
    unittest.main()
