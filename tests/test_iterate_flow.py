import tempfile, unittest
from pathlib import Path
import sys
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iterate_lib import select, prelabel, merge, train, manifest


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for d in ("dataset/images/train", "dataset/labels/train",
                  "dataset/images/val", "dataset/labels/val", "pool/raw"):
            (self.root / d).mkdir(parents=True)
        (self.root / "dataset" / "wechat.yaml").write_text("names:\n  0: bubble_text\n")
        (self.root / "iterate.yaml").write_text(
            "current_model: weights.pt\nprelabel: {snap: false}\n"
            "train: {epochs: 1, replay: 0}\n")
        (self.root / "weights.pt").write_bytes(b"w")
        Image.new("RGB", (4, 4), (240, 240, 240)).save(self.root / "pool" / "raw" / "a.png")

    def test_default_round_chain(self):
        scorer = lambda p: ({"no_detect": True, "n_low_conf": 0, "ocr_miss": 0, "n_near": 0, "rare_hits": 0}, 1.0)
        predictor = lambda p: [{"cls": 0, "conf": 0.9, "xyxy": [0, 0, 2, 2]}]
        trainer = lambda w, d, a: {"mAP50": 0.5, "mAP50_95": 0.3, "weights": str(self.root / "new.pt")}

        m1 = select.select_round(self.root, None, batch_size=1, scorer=scorer)
        self.assertEqual(m1["round"], 1)
        m2 = prelabel.prelabel_round(self.root, None, predictor=predictor, snap=False)
        self.assertEqual(m2["state"], "prelabeled")
        m3 = merge.merge_round(self.root, None)
        self.assertEqual(m3["state"], "merged")
        m4 = train.train_round(self.root, None, trainer=trainer)
        self.assertEqual(m4["state"], "trained")


if __name__ == "__main__":
    unittest.main()
