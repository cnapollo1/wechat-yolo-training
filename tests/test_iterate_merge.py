import hashlib, tempfile, unittest
from pathlib import Path
import sys
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iterate_lib import merge, manifest


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for d in ("dataset/images/train", "dataset/labels/train", "dataset/images/val", "dataset/labels/val",
                  "rounds/round-01/pending/images", "rounds/round-01/pending/labels"):
            (self.root / d).mkdir(parents=True)
        (self.root / "dataset" / "wechat.yaml").write_text(
            "names:\n  0: bubble_text\n  1: bubble_text_self\n")
        Image.new("RGB", (4, 4), (1, 1, 1)).save(self.root / "dataset/images/train/00001_train_old.png")
        Image.new("RGB", (4, 4), (2, 2, 2)).save(self.root / "dataset/images/val/val1.png")
        self.png_new = self.root / "rounds/round-01/pending/images/new.png"
        Image.new("RGB", (4, 4), (3, 3, 3)).save(self.png_new)
        (self.root / "rounds/round-01/pending/labels/new.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        self.dupsrc = self.root / "rounds/round-01/pending/images/dup.png"
        self.dupsrc.write_bytes((self.root / "dataset/images/val/val1.png").read_bytes())
        (self.root / "rounds/round-01/pending/labels/dup.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        manifest.save_manifest(self.root, 1, {"round": 1, "state": "prelabeled"})

    def test_merge_adds_and_dedupes(self):
        m = merge.merge_round(self.root, 1)
        self.assertEqual(m["state"], "merged")
        self.assertEqual(m["merge"]["added"], 1)
        self.assertEqual(m["merge"]["skipped_duplicate"], 1)
        added = list((self.root / "dataset/images/train").glob("r01_00002_train_new.png"))
        self.assertEqual(len(added), 1)
        self.assertTrue((self.root / "dataset/labels/train/r01_00002_train_new.txt").exists())
        self.assertEqual(m["merge"]["next_seq"], 3)

    def test_invalid_label_rejected(self):
        (self.root / "rounds/round-01/pending/labels/new.txt").write_text("0 0.5 0.5 1.5 0.1\n")
        (self.root / "rounds/round-01/pending/labels/dup.txt").unlink()
        m = merge.merge_round(self.root, 1)
        self.assertEqual(m["merge"]["added"], 0)
        self.assertEqual(len(m["merge"]["rejected"]), 2)

    def test_val_unchanged(self):
        before = sorted(p.name for p in (self.root / "dataset/images/val").iterdir())
        merge.merge_round(self.root, 1)
        self.assertEqual(sorted(p.name for p in (self.root / "dataset/images/val").iterdir()), before)


    def test_edge_touching_rounded_label_accepted(self):
        (self.root / "rounds/round-01/pending/labels/new.txt").write_text(
            "0 0.500000 0.250145 1.000000 0.500291\n")
        (self.root / "rounds/round-01/pending/labels/dup.txt").unlink()
        m = merge.merge_round(self.root, 1)
        self.assertEqual(m["merge"]["added"], 1)

    def test_out_of_bounds_rejected(self):
        (self.root / "rounds/round-01/pending/labels/new.txt").write_text("0 0.05 0.5 0.2 0.1\n")
        m = merge.merge_round(self.root, 1)
        self.assertEqual(m["merge"]["added"], 0)
        self.assertEqual(len(m["merge"]["rejected"]), 1)


if __name__ == "__main__":
    unittest.main()
