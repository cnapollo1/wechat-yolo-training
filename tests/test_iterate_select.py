import json, tempfile, unittest
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iterate_lib import select as select_mod, config


class SelectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "pool" / "raw").mkdir(parents=True)
        for i in range(5):
            (self.root / "pool" / "raw" / f"img{i}.png").write_bytes(bytes([i]) * 16)
        (self.root / "iterate.yaml").write_text("select: {batch_size: 2, conf: 0.25}\n")

    def _scorer(self, p):
        i = int(p.stem[-1])
        return ({"no_detect": i == 0, "n_low_conf": i, "ocr_miss": 0, "n_near": 0, "rare_hits": 0}, float(i))

    def test_select_top_and_copy(self):
        m = select_mod.select_round(self.root, 1, batch_size=2, scorer=self._scorer)
        self.assertEqual(m["state"], "selected")
        names = [Path(s["src"]).name for s in m["select"]["selected"]]
        self.assertEqual(names, ["img4.png", "img3.png"])
        self.assertTrue((self.root / "rounds" / "round-01" / "pending" / "images" / "img4.png").exists())
        m2 = select_mod.select_round(self.root, 2, batch_size=2, scorer=self._scorer)
        names2 = [Path(s["src"]).name for s in m2["select"]["selected"]]
        self.assertEqual(names2, ["img2.png", "img1.png"])

    def test_idempotent_round(self):
        m1 = select_mod.select_round(self.root, 1, batch_size=1, scorer=self._scorer)
        m2 = select_mod.select_round(self.root, 1, batch_size=1, scorer=self._scorer)
        self.assertEqual(m1["select"]["selected"][0]["src"], m2["select"]["selected"][0]["src"])

    def test_empty_pool(self):
        for p in (self.root / "pool" / "raw").glob("*"):
            p.unlink()
        m = select_mod.select_round(self.root, 1, scorer=self._scorer)
        self.assertEqual(m["select"]["selected"], [])


if __name__ == "__main__":
    unittest.main()
