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
        import json
        scene_tags = json.loads((self.root / "rounds" / "round-01" / "pending" / "scene_tags.json").read_text())
        self.assertIn("a", scene_tags)
        self.assertIn("bubble_text", scene_tags["a"]["scenes"])
        self.assertEqual(scene_tags["a"]["chat_type"], "single")
        self.assertTrue(scene_tags["a"]["layout"]["has_other"])
        self.assertEqual(m["prelabel"]["scene_tags"]["images"], 1)

    def test_requires_selected_state(self):
        manifest.save_manifest(self.root, 1, {"round": 1, "state": "prelabeled"})
        with self.assertRaises(ValueError):
            prelabel.prelabel_round(self.root, 1, predictor=lambda p: [], snap=False)


    def test_prelabel_adds_title_bar(self):
        from PIL import ImageDraw
        img_path = self.root / "rounds" / "round-01" / "pending" / "images" / "a.png"
        with Image.open(img_path) as im:
            im = im.copy()
        d = ImageDraw.Draw(im)
        d.rectangle([150, 170, 600, 225], fill=(10, 10, 10))  # 模拟标题文字
        im.save(img_path)
        (self.root / "dataset" / "wechat.yaml").write_text("names:\n  0: bubble_text\n  1: title_bar\n")
        m = prelabel.prelabel_round(
            self.root, 1,
            predictor=lambda p: [{"cls": 0, "conf": 0.9, "xyxy": [190, 300, 600, 431]}],
            snap=False)
        lines = (self.root / "rounds" / "round-01" / "pending" / "labels" / "a.txt").read_text().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(any(l.startswith("1 ") for l in lines))
        tb = prelabel.find_title_box(img_path)
        self.assertIsNotNone(tb)
        self.assertLess(tb[2] - tb[0], 700)  # 只框标题文字，不是整条栏
        self.assertLess(tb[3] - tb[1], 100)

    def test_unread_badge_extracted_and_excluded_from_title_bar(self):
        from PIL import ImageDraw
        img_path = self.root / "rounds" / "round-01" / "pending" / "images" / "a.png"
        im = Image.new("RGB", (1126, 2436), (238, 238, 238))
        d = ImageDraw.Draw(im)
        d.ellipse([96, 162, 167, 233], fill=(214, 214, 214))  # 灰色未读数字圆圈
        d.rectangle([125, 178, 142, 220], fill=(40, 40, 40))  # 数字
        d.rectangle([300, 170, 600, 225], fill=(10, 10, 10))  # 标题文字
        im.save(img_path)
        (self.root / "dataset" / "wechat.yaml").write_text(
            "names:\n  0: bubble_text\n  1: title_bar\n  15: unread_badge\n")
        badge = prelabel.find_title_badge(img_path)
        self.assertIsNotNone(badge)
        self.assertLessEqual(badge[2], 175)
        tbox = prelabel.find_title_box(img_path)
        self.assertIsNotNone(tbox)
        self.assertGreater(tbox[0], badge[2])  # 标题文字框不包含角标
        m = prelabel.prelabel_round(
            self.root, 1,
            predictor=lambda p: [{"cls": 0, "conf": 0.9, "xyxy": [190, 100, 600, 231]}],
            snap=False)
        lines = (self.root / "rounds" / "round-01" / "pending" / "labels" / "a.txt").read_text().splitlines()
        classes = sorted(int(l.split()[0]) for l in lines)
        self.assertIn(15, classes)
        self.assertIn(1, classes)
        title_line = [l for l in lines if int(l.split()[0]) == 1][0].split()
        xc, yc, w, h = map(float, title_line[1:])
        self.assertGreater((xc - w / 2) * 1126, badge[2])

    def test_model_title_badge_predictions_ignored(self):
        from PIL import ImageDraw
        img_path = self.root / "rounds" / "round-01" / "pending" / "images" / "a.png"
        im = Image.new("RGB", (1126, 2436), (238, 238, 238))
        d = ImageDraw.Draw(im)
        d.rectangle([300, 170, 600, 225], fill=(10, 10, 10))
        im.save(img_path)
        (self.root / "dataset" / "wechat.yaml").write_text(
            "names:\n  0: bubble_text\n  1: title_bar\n  15: unread_badge\n")
        m = prelabel.prelabel_round(
            self.root, 1,
            predictor=lambda p: [
                {"cls": 0, "conf": 0.9, "xyxy": [190, 300, 600, 431]},
                {"cls": 1, "conf": 0.9, "xyxy": [150, 100, 700, 260]},   # 模型 title_bar（应忽略）
                {"cls": 15, "conf": 0.9, "xyxy": [100, 140, 220, 260]},   # 模型角标（应忽略）
            ],
            snap=False)
        lines = (self.root / "rounds" / "round-01" / "pending" / "labels" / "a.txt").read_text().splitlines()
        title_lines = [l.split() for l in lines if int(l.split()[0]) == 1]
        self.assertEqual(len(title_lines), 1)
        badge_lines = [l.split() for l in lines if int(l.split()[0]) == 15]
        self.assertEqual(badge_lines, [])

    def test_title_box_excludes_colored_icon(self):
        from PIL import ImageDraw
        img_path = self.root / "rounds" / "round-01" / "pending" / "images" / "a.png"
        with Image.open(img_path) as im:
            im = im.copy()
        d = ImageDraw.Draw(im)
        d.rectangle([300, 170, 500, 225], fill=(10, 10, 10))  # 标题文字
        d.rectangle([520, 180, 560, 215], fill=(30, 100, 220))  # 蓝色企业微信图标
        im.save(img_path)
        tb = prelabel.find_title_box(img_path)
        self.assertIsNotNone(tb)
        self.assertLess(tb[2], 510)  # 不把右侧彩色图标框进来


if __name__ == "__main__":
    unittest.main()
