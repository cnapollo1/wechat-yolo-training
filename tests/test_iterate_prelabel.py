import tempfile, unittest
from pathlib import Path
import sys
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iterate_lib import prelabel, manifest


class PrelabelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "rounds" / "round-01" / "pending" / "images").mkdir(parents=True)
        (self.root / "dataset").mkdir()
        (self.root / "dataset" / "wechat.yaml").write_text("names:\n  0: bubble_text\n  1: bubble_text_self\n")
        Image.new("RGB", (1126, 2436), (240, 240, 240)).save(
            self.root / "rounds" / "round-01" / "pending" / "images" / "a.png")
        manifest.save_manifest(self.root, 1, {"round": 1, "state": "selected"})

    def test_prelabel_writes_labels(self):
        def predictor(p):
            return [{"cls": 0, "conf": 0.9, "xyxy": [190, 100, 600, 231]}]

        m = prelabel.prelabel_round(self.root, 1, predictor=predictor, snap=False)
        txt = (self.root / "rounds" / "round-01" / "pending" / "labels" / "a.txt").read_text().strip()
        self.assertEqual(len(txt.split()), 5)
        self.assertEqual(txt.split()[0], "0")
        classes = (self.root / "rounds" / "round-01" / "pending" / "labels" / "classes.txt").read_text().splitlines()
        self.assertEqual(classes, ["bubble_text", "bubble_text_self"])
        self.assertEqual(m["state"], "prelabeled")

    def test_requires_selected_state(self):
        manifest.save_manifest(self.root, 1, {"round": 1, "state": "prelabeled"})
        with self.assertRaises(ValueError):
            prelabel.prelabel_round(self.root, 1, predictor=lambda p: [], snap=False)


    def test_prelabel_adds_title_bar(self):
        (self.root / "dataset" / "wechat.yaml").write_text("names:\n  0: bubble_text\n  1: title_bar\n")
        m = prelabel.prelabel_round(
            self.root, 1,
            predictor=lambda p: [{"cls": 0, "conf": 0.9, "xyxy": [190, 300, 600, 431]}],
            snap=False)
        lines = (self.root / "rounds" / "round-01" / "pending" / "labels" / "a.txt").read_text().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(any(l.startswith("1 ") for l in lines))


if __name__ == "__main__":
    unittest.main()
