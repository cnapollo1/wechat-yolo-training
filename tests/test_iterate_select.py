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


class SelectStratifyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "pool" / "raw").mkdir(parents=True)
        for i in range(6):
            (self.root / "pool" / "raw" / f"img{i}.png").write_bytes(bytes([i]) * 16)
        (self.root / "iterate.yaml").write_text(
            "select:\n"
            "  batch_size: 4\n"
            "  conf: 0.25\n"
            "  stratify:\n"
            "    enabled: true\n"
            "    quotas: {rare: 0.25, single: 0.25, group: 0.25, boundary: 0.25}\n"
            "    rare_classes: [redpacket]\n")

    def _scorer(self, p):
        i = int(p.stem[-1])
        return ({"no_detect": i == 0, "n_low_conf": i, "ocr_miss": 0, "n_near": 0,
                 "rare_hits": 0}, float(i))

    def _write_index(self, entries):
        import json
        (self.root / "pool" / "index.json").write_text(json.dumps(
            {"version": 1, "images": {f"img{i}.png": {"tags": tags}
                                      for i, tags in entries.items()}},
            ensure_ascii=False), encoding="utf-8")

    def _tag(self, chat_type="single", scenes=(), layout=None):
        return {"chat_type": chat_type, "scenes": list(scenes),
                "layout": layout or {"top_announcement": False, "notification_banner": False,
                                     "has_self": False, "has_other": True,
                                     "long_text": False, "top_cropped": False}}

    def test_quota_selection_one_per_bucket(self):
        self._write_index({
            0: self._tag("group", ["redpacket"]),          # rare，分数最低
            1: self._tag("group", [], {"top_announcement": True}),  # boundary
            2: self._tag("group", ["bubble_text"]),         # group，分数 5
            3: self._tag("single", ["bubble_text"]),        # single
            4: self._tag("single", ["bubble_text"]),        # single 最高分 6
            5: self._tag("group", ["bubble_text"]),         # group 次高 2
        })
        m = select_mod.select_round(self.root, 1, scorer=self._scorer)
        chosen = {Path(s["src"]).name: s["bucket"] for s in m["select"]["selected"]}
        self.assertEqual(chosen, {"img0.png": "rare", "img5.png": "group",
                                  "img4.png": "single", "img1.png": "boundary"})
        self.assertEqual(m["select"]["stratify"]["enabled"], True)
        self.assertEqual(m["select"]["stratify"]["bucket_counts"],
                         {"boundary": 1, "group": 1, "rare": 1, "single": 1})

    def test_missing_bucket_filled_by_score(self):
        self._write_index({
            0: self._tag("single", []),
            1: self._tag("single", []),
            2: self._tag("single", []),
            3: self._tag("single", []),
            4: self._tag("single", []),
            5: self._tag("single", []),
        })
        (self.root / "iterate.yaml").write_text(
            "select:\n"
            "  batch_size: 2\n"
            "  conf: 0.25\n"
            "  stratify:\n"
            "    enabled: true\n"
            "    quotas: {rare: 0.5, single: 0.5}\n"
            "    rare_classes: [redpacket]\n")
        m = select_mod.select_round(self.root, 1, scorer=self._scorer)
        names = [Path(s["src"]).name for s in m["select"]["selected"]]
        self.assertEqual(names, ["img5.png", "img4.png"])

    def test_enabled_without_index_falls_back_to_score(self):
        (self.root / "iterate.yaml").write_text(
            "select:\n"
            "  batch_size: 2\n"
            "  conf: 0.25\n"
            "  stratify: {enabled: true, quotas: {rare: 0.5, single: 0.5}}\n")
        m = select_mod.select_round(self.root, 1, scorer=self._scorer)
        names = [Path(s["src"]).name for s in m["select"]["selected"]]
        self.assertEqual(names, ["img5.png", "img4.png"])

    def test_allocate_slots_largest_remainder(self):
        slots = select_mod.allocate_slots(5, {"rare": 0.25, "single": 0.25,
                                              "group": 0.25, "boundary": 0.25})
        self.assertEqual(sum(slots.values()), 5)
        self.assertEqual(slots["rare"], 2)
        norm = select_mod.allocate_slots(4, {"a": 1, "b": 3})
        self.assertEqual(norm, {"a": 1, "b": 3})


if __name__ == "__main__":
    unittest.main()
