import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import sys

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iterate_lib import pool_index


class PoolIndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "pool" / "raw").mkdir(parents=True)
        (self.root / "dataset").mkdir(parents=True)
        (self.root / "dataset" / "wechat.yaml").write_text(
            "names:\n"
            "  0: bubble_text\n"
            "  1: name_label\n"
            "  9: transfer\n"
            "  11: system_notification\n"
            "  13: timestamp\n"
            "  17: avatar_self\n"
            "  20: bubble_image_self\n"
            "nc: 21\n", encoding="utf-8")
        self.names = {0: "bubble_text", 1: "name_label", 9: "transfer",
                      11: "system_notification", 13: "timestamp",
                      17: "avatar_self", 20: "bubble_image_self"}
        self.cfg = {
            "dataset_yaml": "dataset/wechat.yaml",
            "pool_raw": "pool/raw",
            "pool_index": "pool/index.json",
            "current_model": "model.pt",
            "data": {"only_ios": False},
            "select": {"conf": 0.25, "stratify": {
                "enabled": True,
                "quotas": {"rare": 0.25, "single": 0.3, "group": 0.3, "boundary": 0.15},
                "rare_classes": ["transfer", "bubble_image_self"],
            }},
        }

    def _img(self, name, color=(240, 240, 240)):
        p = self.root / "pool" / "raw" / name
        im = Image.new("RGB", (1126, 2436), color)
        d = ImageDraw.Draw(im)
        d.rectangle([36, 264, 162, 393], fill=(180, 60, 60))
        d.rectangle([200, 500, 700, 560], fill=(255, 255, 255))
        im.save(p)
        return p

    def test_derive_tags_keywords_layout_and_chat_type(self):
        tags = pool_index.derive_tags(
            {"bubble_text", "bubble_image_self"}, ocr_text="请给我转账",
            chat_type="group", long_text=True, top_cropped=False)
        self.assertEqual(tags["chat_type"], "group")
        self.assertIn("transfer", tags["scenes"])
        self.assertIn("bubble_image_self", tags["scenes"])
        self.assertTrue(tags["layout"]["has_self"])
        self.assertTrue(tags["layout"]["has_other"])
        self.assertTrue(tags["layout"]["long_text"])
        self.assertFalse(tags["layout"]["top_announcement"])

    def test_tag_image_model_and_ocr(self):
        img = self._img("a.png")
        preds = [
            {"cls": 1, "conf": 0.9, "box": [400, 450, 700, 490]},      # name_label → 群聊
            {"cls": 0, "conf": 0.8, "box": [200, 500, 700, 900]},      # 长文本 bubble_text
            {"cls": 17, "conf": 0.9, "box": [958, 500, 1087, 630]},    # avatar_self
        ]
        tags = pool_index.tag_image(img, self.names, lambda p: preds,
                                    ocr=lambda p: ["转账 100 元"])
        self.assertEqual(tags["chat_type"], "group")
        self.assertIn("bubble_text", tags["scenes"])
        self.assertIn("transfer", tags["scenes"])  # OCR 关键词补充
        self.assertTrue(tags["layout"]["has_self"])
        self.assertTrue(tags["layout"]["has_other"])

    def test_tag_pool_incremental_and_sidecar(self):
        img = self._img("a.png")
        self._img("b.png")
        (self.root / "pool" / "raw" / "a.json").write_text(json.dumps({
            "image": "a.png", "chat_id": "abc123", "chat_title": "群聊（4）",
            "chat_type_guess": "group", "screen_index": 1,
            "captured_at": "2026-12-25T10:00:00"}))
        preds = {"a.png": [{"cls": 1, "conf": 0.9, "box": [400, 450, 700, 490]}],
                 "b.png": []}
        calls = []

        def predictor(path):
            calls.append(path.name)
            return preds[path.name]

        first = pool_index.tag_pool(self.root, self.cfg, predictor=predictor,
                                    ocr=lambda p: [])
        self.assertEqual(first["updated"], 2)
        self.assertEqual(first["images"], 2)
        idx = pool_index.load_index(self.root, self.cfg)
        self.assertEqual(idx["a.png"]["tags"]["chat_type"], "group")
        self.assertEqual(idx["a.png"]["collector"]["chat_id"], "abc123")
        self.assertEqual(idx["a.png"]["collector"]["screen_index"], 1)
        self.assertEqual(idx["b.png"]["tags"]["chat_type"], "single")

        second = pool_index.tag_pool(self.root, self.cfg, predictor=predictor,
                                     ocr=lambda p: [])
        self.assertEqual(second["updated"], 0)
        self.assertEqual(second["skipped"], 2)
        self.assertEqual(len(calls), 2)

        # 文件变化后只重标该图
        img.write_bytes(img.read_bytes() + b"\0")
        third = pool_index.tag_pool(self.root, self.cfg, predictor=predictor,
                                    ocr=lambda p: [])
        self.assertEqual(third["updated"], 1)
        self.assertEqual(third["skipped"], 1)
        self.assertEqual(len(calls), 3)

    def test_summary_rare_hits_and_absent(self):
        images = {
            "a.png": {"tags": {"chat_type": "group", "scenes": ["transfer"], "layout": {}}},
            "b.png": {"tags": {"chat_type": "single", "scenes": [], "layout": {}}},
        }
        s = pool_index.summarize_index(images, ["transfer", "bubble_image_self"])
        self.assertEqual(s["chat_types"], {"group": 1, "single": 1})
        self.assertEqual(s["rare_hits"], {"transfer": 1})
        self.assertEqual(s["rare_absent"], ["bubble_image_self"])


if __name__ == "__main__":
    unittest.main()
