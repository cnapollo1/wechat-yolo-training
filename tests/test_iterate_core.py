import tempfile, unittest
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iterate_lib import config, manifest, dataset


class CoreTests(unittest.TestCase):
    def test_load_config_defaults(self):
        cfg = config.load_config(ROOT)
        self.assertEqual(cfg["select"]["batch_size"], 30)
        self.assertEqual(cfg["train"]["imgsz"], 896)
        self.assertEqual(cfg["train"]["replay"], 30)

    def test_load_class_names(self):
        names = config.load_class_names(ROOT / "dataset" / "wechat.yaml")
        self.assertEqual(names[0], "bubble_text")
        self.assertEqual(len(names), 46)
        self.assertEqual(names[31], "share_code")
        self.assertEqual(names[33], "direct_link")
        self.assertEqual(names[35], "map_location")
        self.assertEqual(names[37], "file_card")
        self.assertEqual(names[39], "tencent_meeting_card")
        self.assertEqual(names[41], "group_invite_card")
        self.assertEqual(names[43], "link_card")

    def test_manifest_roundtrip(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            self.assertEqual(manifest.next_round_number(root), 1)
            manifest.save_manifest(root, 1, {"round": 1, "state": "selected"})
            self.assertEqual(manifest.load_manifest(root, 1)["state"], "selected")
            self.assertEqual(manifest.next_round_number(root), 2)

    def test_next_seq(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "00001_train_a.png").write_bytes(b"")
            (d / "00007_train_b.png").write_bytes(b"")
            self.assertEqual(dataset.next_seq(d), 8)
            (d / "r03_00012_train_c.png").write_bytes(b"")
            (d / "r04_00020_train_d.png").write_bytes(b"")
            self.assertEqual(dataset.next_seq(d), 21)
            self.assertEqual(dataset.next_seq(d / "empty"), 1)

    def test_list_images_and_md5(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "b.jpg").write_bytes(b"x")
            (d / "a.png").write_bytes(b"y")
            (d / "c.txt").write_bytes(b"z")
            self.assertEqual([p.name for p in dataset.list_images(d)], ["a.png", "b.jpg"])
            self.assertEqual(dataset.md5_file(d / "a.png"), dataset.md5_file(d / "a.png"))


    def test_latest_round_number(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            self.assertIsNone(manifest.latest_round_number(root))
            manifest.save_manifest(root, 1, {"round": 1})
            manifest.save_manifest(root, 3, {"round": 3})
            self.assertEqual(manifest.latest_round_number(root), 3)


if __name__ == "__main__":
    unittest.main()
