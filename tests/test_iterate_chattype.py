import tempfile, unittest
from pathlib import Path
import sys
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iterate_lib import chattype


class ChatTypeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.img = self.root / "a.png"
        im = Image.new("RGB", (200, 400), (240, 240, 240))
        d = ImageDraw.Draw(im)
        d.rectangle([10, 10, 60, 60], fill=(200, 10, 10))    # 头像 A
        d.rectangle([10, 100, 60, 150], fill=(10, 10, 200))  # 头像 B（不同）
        d.rectangle([90, 10, 140, 60], fill=(200, 10, 10))   # 同头像 A（另一位置）
        im.save(self.img)
        self.names = {0: "bubble_text", 1: "name_label", 2: "avatar_other"}

    def _label(self, lines):
        p = self.root / "a.txt"
        p.write_text("\n".join(lines) + "\n")
        return p

    def test_single_when_no_name_no_avatar(self):
        p = self._label(["0 0.5 0.5 0.2 0.1"])
        self.assertEqual(chattype.infer_chat_type(p, self.img, self.names), "single")

    def test_group_by_name_label(self):
        p = self._label(["1 0.5 0.1 0.2 0.05"])
        self.assertEqual(chattype.infer_chat_type(p, self.img, self.names), "group")

    def test_group_by_two_distinct_avatars(self):
        p = self._label([
            "2 0.175 0.0875 0.25 0.125",
            "2 0.175 0.3125 0.25 0.125",
        ])
        self.assertEqual(chattype.infer_chat_type(p, self.img, self.names), "group")

    def test_from_boxes_group_by_name_label(self):
        entries = [{"cls": 1, "box": [400, 100, 700, 140]}]
        self.assertEqual(chattype.infer_chat_type_from_boxes(entries, self.img, self.names), "group")

    def test_from_boxes_single_with_repeated_avatar(self):
        entries = [
            {"cls": 2, "box": [10, 10, 61, 61]},
            {"cls": 2, "box": [10, 100, 61, 151]},
        ]
        self.assertEqual(chattype.infer_chat_type_from_boxes(entries, self.img, self.names), "group")
        same = [
            {"cls": 2, "box": [10, 10, 61, 61]},
            {"cls": 2, "box": [10, 200, 61, 251]},
        ]
        # 同头像重复出现（相同像素）→ 单聊
        im = Image.new("RGB", (200, 400), (240, 240, 240))
        d = ImageDraw.Draw(im)
        d.rectangle([10, 10, 60, 60], fill=(200, 10, 10))
        d.rectangle([10, 200, 60, 250], fill=(200, 10, 10))
        p = self.root / "same.png"; im.save(p)
        self.assertEqual(chattype.infer_chat_type_from_boxes(same, p, self.names), "single")

    def test_single_av_same_avatar_repeated(self):
        p = self._label([
            "2 0.175 0.0875 0.25 0.125",
            "2 0.575 0.0875 0.25 0.125",
        ])
        self.assertEqual(chattype.infer_chat_type(p, self.img, self.names), "single")


if __name__ == "__main__":
    unittest.main()
