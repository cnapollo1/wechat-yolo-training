import json, tempfile, unittest
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iterate_lib import train as train_mod, manifest


class TrainTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "dataset/images/val").mkdir(parents=True)
        (self.root / "dataset/labels/val").mkdir(parents=True)
        (self.root / "dataset/images/train").mkdir(parents=True)
        (self.root / "dataset/labels/train").mkdir(parents=True)
        (self.root / "dataset/wechat.yaml").write_text("names:\n  0: bubble_text\n")
        for i in range(5):
            (self.root / f"dataset/images/train/0000{i}_train_old.png").write_bytes(b"old")
        (self.root / "iterate.yaml").write_text(
            "current_model: weights.pt\ntrain: {epochs: 40, imgsz: 896, replay: 2}\n")
        (self.root / "weights.pt").write_bytes(b"w")
        manifest.save_manifest(self.root, 1, {
            "round": 1, "state": "merged",
            "merge": {"files": ["00006_train_new.png"], "added": 1}})
        (self.root / "dataset/images/train/00006_train_new.png").write_bytes(b"new")

    def test_build_train_list_has_replay(self):
        cfg = train_mod.load_cfg(self.root)
        m = manifest.load_manifest(self.root, 1)
        files = train_mod.build_round_train_list(self.root, cfg, m, replay_count=2)
        names = [Path(p).name for p in files]
        self.assertIn("00006_train_new.png", names)
        self.assertEqual(len(files), 3)

    def test_train_round_records_and_updates_current(self):
        calls = {}

        def fake_trainer(weights, data_yaml, args):
            calls["weights"] = str(weights)
            calls["args"] = args
            return {"mAP50": 0.7, "mAP50_95": 0.5, "weights": str(self.root / "new.pt")}

        m = train_mod.train_round(self.root, 1, trainer=fake_trainer)
        self.assertEqual(m["state"], "trained")
        self.assertEqual(m["train"]["eval"]["mAP50"], 0.7)
        cur = json.loads((self.root / "rounds" / "current.json").read_text())
        self.assertEqual(cur["mAP50"], 0.7)
        self.assertEqual(m["train"]["rollback_suggested"], False)

    def test_only_ios_filters_android_images(self):
        from PIL import Image
        Image.new("RGB", (1126, 2436), (240, 240, 240)).save(
            self.root / "dataset/images/train/00006_train_new.png")
        Image.new("RGB", (953, 1819), (240, 240, 240)).save(
            self.root / "dataset/images/train/android_old.png")
        Image.new("RGB", (1126, 2436), (240, 240, 240)).save(
            self.root / "dataset/images/val/ios_val.png")
        (self.root / "iterate.yaml").write_text(
            "current_model: weights.pt\ndata: {only_ios: true, ios_resolution: [1126, 2436]}\n"
            "train: {epochs: 40, imgsz: 896, replay: 10}\n")
        cfg = train_mod.load_cfg(self.root)
        m = manifest.load_manifest(self.root, 1)
        files = train_mod.build_round_train_list(self.root, cfg, m, replay_count=10)
        names = [Path(p).name for p in files]
        self.assertIn("00006_train_new.png", names)
        self.assertFalse(any("android" in n for n in names))
        calls = {}
        def fake_trainer(weights, data_yaml, args):
            calls["data_yaml"] = data_yaml
            return {"mAP50": 0.7, "mAP50_95": 0.5, "weights": str(self.root / "new.pt")}
        train_mod.train_round(self.root, 1, trainer=fake_trainer)
        val_list = (self.root / "rounds" / "round-01" / "val_list.txt").read_text()
        self.assertIn("ios_val.png", val_list)
        self.assertNotIn("android", val_list)

    def test_only_ios_requires_ios_val(self):
        (self.root / "dataset/images/val/android_val.png").write_bytes(b"x")
        (self.root / "iterate.yaml").write_text(
            "current_model: weights.pt\ndata: {only_ios: true, ios_resolution: [1126, 2436]}\n"
            "train: {epochs: 1, imgsz: 896, replay: 1}\n")
        with self.assertRaises(ValueError):
            train_mod.train_round(self.root, 1, trainer=lambda *a: {})

    def test_missing_weights_raises(self):
        (self.root / "weights.pt").unlink()
        with self.assertRaises(FileNotFoundError):
            train_mod.train_round(self.root, 1, trainer=lambda *a: {})

    def test_rollback_when_regressed(self):
        (self.root / "rounds").mkdir(exist_ok=True)
        (self.root / "rounds" / "current.json").write_text(json.dumps(
            {"current_model": str(self.root / "weights.pt"), "mAP50": 0.8}))
        m = train_mod.train_round(
            self.root, 1,
            trainer=lambda *a: {"mAP50": 0.5, "mAP50_95": 0.3, "weights": str(self.root / "new.pt")})
        self.assertTrue(m["train"]["rollback_suggested"])
        cur = json.loads((self.root / "rounds" / "current.json").read_text())
        self.assertEqual(cur["mAP50"], 0.8)


if __name__ == "__main__":
    unittest.main()
