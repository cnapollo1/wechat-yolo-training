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

    def test_single_with_self_and_other_avatars(self):
        # 单聊里同时出现自己的头像和对方头像：两者图案不同，但仍应为单聊
        im = Image.new("RGB", (200, 400), (240, 240, 240))
        d = ImageDraw.Draw(im)
        d.rectangle([10, 10, 60, 60], fill=(200, 10, 10))    # 对方
        d.rectangle([130, 100, 180, 150], fill=(10, 10, 200))  # 自己
        p = self.root / "both.png"; im.save(p)
        entries = [
            {"cls": 12, "box": [10, 10, 61, 61]},
            {"cls": 17, "box": [130, 100, 181, 151]},
        ]
        names = {12: "avatar_other", 17: "avatar_self"}
        self.assertEqual(chattype.infer_chat_type_from_boxes(entries, p, names), "single")

    def test_single_ignores_right_side_misclassified_other_avatar(self):
        # 单聊中自己的头像在右侧；即便模型把它误判成 avatar_other，也不应判成群聊
        im = Image.new("RGB", (200, 400), (240, 240, 240))
        d = ImageDraw.Draw(im)
        d.rectangle([10, 10, 60, 60], fill=(200, 10, 10))    # 左侧对方头像
        d.rectangle([10, 100, 60, 150], fill=(200, 10, 10))  # 左侧对方头像（重复）
        d.rectangle([130, 200, 180, 250], fill=(10, 10, 200))  # 右侧自己的头像（误判）
        p = self.root / "right.png"; im.save(p)
        entries = [
            {"cls": 12, "box": [10, 10, 61, 61]},
            {"cls": 12, "box": [10, 100, 61, 151]},
            {"cls": 12, "box": [130, 200, 181, 251]},
        ]
        names = {12: "avatar_other"}
        self.assertEqual(chattype.infer_chat_type_from_boxes(entries, p, names), "single")

    def test_single_ignores_low_conf_and_nonsquare_other_avatar(self):
        im = Image.new("RGB", (200, 400), (240, 240, 240))
        d = ImageDraw.Draw(im)
        d.rectangle([10, 10, 60, 60], fill=(200, 10, 10))
        d.rectangle([10, 100, 60, 150], fill=(200, 10, 10))
        d.rectangle([130, 10, 185, 60], fill=(10, 10, 200))   # 低置信误检
        d.rectangle([5, 200, 90, 260], fill=(10, 170, 10))   # 非正方形误检
        p = self.root / "noise.png"; im.save(p)
        entries = [
            {"cls": 12, "box": [10, 10, 61, 61], "conf": 0.95},
            {"cls": 12, "box": [10, 100, 61, 151], "conf": 0.93},
            {"cls": 12, "box": [130, 10, 186, 61], "conf": 0.40},
            {"cls": 12, "box": [5, 200, 91, 261], "conf": 0.63},
        ]
        names = {12: "avatar_other"}
        self.assertEqual(chattype.infer_chat_type_from_boxes(entries, p, names), "single")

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
