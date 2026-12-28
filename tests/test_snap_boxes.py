import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import snap_boxes


class ApplyRuleTests(unittest.TestCase):
    def test_x1(self):
        box, err = snap_boxes.apply_rule({"x1": 36}, (30.0, 100.0, 200.0, 200.0), 1126, 2436)
        self.assertIsNone(err)
        self.assertEqual(box, (36.0, 100.0, 200.0, 200.0))

    def test_x2(self):
        box, err = snap_boxes.apply_rule({"x2": 930}, (100.0, 0.0, 500.0, 50.0), 1126, 2436)
        self.assertIsNone(err)
        self.assertEqual(box, (100.0, 0.0, 930.0, 50.0))

    def test_width_with_x1(self):
        box, _ = snap_boxes.apply_rule({"x1": 196, "width": 703}, (190.0, 100.0, 890.0, 200.0), 1126, 2436)
        self.assertEqual(box[0], 196.0)
        self.assertEqual(box[2], 899.0)

    def test_height_keeps_center(self):
        box, _ = snap_boxes.apply_rule({"height": 330}, (10.0, 100.0, 200.0, 410.0), 1126, 2436)
        self.assertAlmostEqual(box[1], 90.0)
        self.assertAlmostEqual(box[3], 420.0)

    def test_height_ladder_nearest(self):
        box, _ = snap_boxes.apply_rule({"height_ladder": [131, 199, 260, 330]},
                                       (10.0, 100.0, 200.0, 305.0), 1126, 2436)  # h=205 → 199
        self.assertAlmostEqual(box[3] - box[1], 199.0)
        box, _ = snap_boxes.apply_rule({"height_ladder": [131, 199, 260, 330]},
                                       (10.0, 100.0, 200.0, 370.0), 1126, 2436)  # h=270 → 260
        self.assertAlmostEqual(box[3] - box[1], 260.0)

    def test_box_rule(self):
        box, err = snap_boxes.apply_rule({"box": [17, 292, 1091, 432]}, (10.0, 10.0, 20.0, 20.0), 1126, 2436)
        self.assertIsNone(err)
        self.assertEqual(box, (17.0, 292.0, 1091.0, 432.0))

    def test_center_x(self):
        box, _ = snap_boxes.apply_rule({"center_x": 563}, (344.0, 0.0, 652.0, 40.0), 1126, 2436)
        self.assertAlmostEqual((box[0] + box[2]) / 2, 563.0)

    def test_invalid_box_error(self):
        box, err = snap_boxes.apply_rule({"x1": 500}, (100.0, 100.0, 200.0, 200.0), 1126, 2436)
        self.assertIsNone(box)
        self.assertIsNotNone(err)

    def test_clamp(self):
        box, err = snap_boxes.apply_rule({"box": [-5, 0, 1200, 2436]}, (0.0, 0.0, 10.0, 10.0), 1126, 2436)
        self.assertIsNone(err)
        self.assertEqual(box, (0.0, 0.0, 1126.0, 2436.0))



import tempfile
from PIL import Image


class ProcessLabelsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.images = root / "images"
        self.labels = root / "labels"
        self.images.mkdir()
        self.labels.mkdir()
        self.rules = {
            "resolution": [1126, 2436],
            "classes": {"avatar_other": {"x1": 36, "x2": 162, "height": 129}},
            "bands": {"top": {"y_max": 290}, "input": {"y_min": 2165}},
            "flag_threshold_px": 12,
        }
        self.names = {0: "avatar_other", 9: "other_cls"}

    def _write(self, name, w, h, lines):
        Image.new("RGB", (w, h), (240, 240, 240)).save(self.images / f"{name}.png")
        (self.labels / f"{name}.txt").write_text("\n".join(lines) + "\n")

    def test_dry_run_does_not_modify(self):
        orig = "0 0.084 0.5 0.116 0.053"
        self._write("a", 1126, 2436, [orig])
        rep = snap_boxes.process_labels(self.images, self.labels, self.rules, self.names, apply=False)
        self.assertEqual(rep["images_scanned"], 1)
        self.assertEqual(len(rep["items"]), 1)
        self.assertEqual(rep["items"][0]["class"], "avatar_other")
        self.assertEqual((self.labels / "a.txt").read_text().strip(), orig)

    def test_apply_writes_fixed_box(self):
        self._write("a", 1126, 2436, ["0 0.084 0.5 0.116 0.053"])
        snap_boxes.process_labels(self.images, self.labels, self.rules, self.names, apply=True)
        parts = (self.labels / "a.txt").read_text().split()
        xc, yc, w, h = map(float, parts[1:5])
        x1 = (xc - w / 2) * 1126
        x2 = (xc + w / 2) * 1126
        hh = h * 2436
        self.assertAlmostEqual(x1, 36.0, delta=0.01)
        self.assertAlmostEqual(x2, 162.0, delta=0.01)
        self.assertAlmostEqual(hh, 129.0, delta=0.01)
        self.assertEqual(len(parts), 5)

    def test_non_target_resolution_skipped(self):
        self._write("b", 100, 100, ["0 0.5 0.5 0.1 0.1"])
        rep = snap_boxes.process_labels(self.images, self.labels, self.rules, self.names, apply=False)
        self.assertEqual(rep["images_skipped_resolution"], 1)
        self.assertEqual(rep["items"], [])

    def test_unknown_class_untouched(self):
        line = "9 0.5 0.5 0.2 0.2"
        self._write("c", 1126, 2436, [line])
        snap_boxes.process_labels(self.images, self.labels, self.rules, self.names, apply=True)
        self.assertEqual((self.labels / "c.txt").read_text().strip(), line)

    def test_malformed_line_does_not_crash(self):
        self._write("d", 1126, 2436, ["0 0.5 0.5", "0 0.084 0.5 0.116 0.053"])
        rep = snap_boxes.process_labels(self.images, self.labels, self.rules, self.names, apply=False)
        self.assertEqual(rep["malformed_lines"], 1)
        self.assertEqual(len(rep["items"]), 1)

    def test_row_merge_absorbs_system_notification_into_name_label(self):
        rules = dict(self.rules)
        rules["classes"] = {"name_label": {"x1": 198}}
        rules["row_merge"] = [{"target": "name_label", "absorb": ["system_notification"], "min_y_overlap": 0.5}]
        names = {11: "system_notification", 13: "name_label"}
        # 长昵称被拆成多个 name_label 片段 + system_notification，同一行
        def yline(cls, x1, y1, x2, y2):
            return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
        self._write("m", 1126, 2436, [
            yline(13, 198, 394, 332, 453),
            yline(13, 198, 395, 441, 452),
            yline(11, 418, 400, 851, 446),
            yline(11, 300, 1900, 800, 2000),  # 真正独立的系统通知
            yline(13, 198, 900, 320, 960),    # 另一行普通昵称，不应与上方合并
        ])
        rep = snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        self.assertEqual(rep["boxes_merged"], 2)
        out = [l.split() for l in (self.labels / "m.txt").read_text().splitlines()]
        self.assertEqual(len(out), 3)
        merged = [p for p in out if int(p[0]) == 13 and abs(float(p[2]) - 423/2436) < 0.05]
        self.assertEqual(len(merged), 1)
        xc, yc, w, h = map(float, merged[0][1:])
        x1 = (xc - w / 2) * 1126; x2 = (xc + w / 2) * 1126
        y1 = (yc - h / 2) * 2436; y2 = (yc + h / 2) * 2436
        self.assertAlmostEqual(x1, 198.0, delta=0.5)
        self.assertAlmostEqual(x2, 851.0, delta=0.5)
        self.assertAlmostEqual(y1, 394.0, delta=1.0)
        self.assertAlmostEqual(y2, 453.0, delta=0.5)
        self.assertTrue(any(int(p[0]) == 11 and abs(float(p[2]) - 1950/2436) < 0.01 for p in out))
        self.assertTrue(any(int(p[0]) == 13 and abs(float(p[2]) - 930/2436) < 0.02 for p in out))

    def test_row_merge_fit_text_right(self):
        from PIL import ImageDraw
        rules = dict(self.rules)
        rules["classes"] = {"name_label": {"x1": 198}}
        rules["row_merge"] = [{"target": "name_label", "absorb": ["system_notification"],
                               "min_y_overlap": 0.5, "fit_text_right": True}]
        names = {11: "system_notification", 13: "name_label"}
        def yline(cls, x1, y1, x2, y2):
            return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
        self._write("t", 1126, 2436, [
            yline(13, 198, 394, 332, 453),
            yline(11, 418, 400, 851, 446),
        ])
        img_path = self.images / "t.png"
        with Image.open(img_path) as im:
            im = im.copy()
        d = ImageDraw.Draw(im)
        d.rectangle([860, 405, 900, 435], fill=(120, 120, 120))  # 文字实际延伸到 x=900
        im.save(img_path)
        snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        out = [l.split() for l in (self.labels / "t.txt").read_text().splitlines()]
        self.assertEqual(len(out), 1)
        xc, w = float(out[0][1]), float(out[0][3])
        self.assertAlmostEqual((xc + w / 2) * 1126, 901.0, delta=1.5)

    def test_timestamp_must_be_centered(self):
        rules = dict(self.rules)
        rules["classes"] = {"timestamp": {"center_x": 563, "max_center_offset": 20}}
        names = {14: "timestamp"}
        def yline(cls, x1, y1, x2, y2):
            return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
        self._write("ts", 1126, 2436, [
            yline(14, 400, 300, 726, 360),   # 居中（cx=563）→ 保留
            yline(14, 115, 410, 558, 469),   # 偏左 cx=336 → 丢弃
            yline(14, 320, 359, 862, 408),   # cx=591 偏移 28 → 丢弃
        ])
        rep = snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        self.assertEqual(rep["boxes_dropped"], 2)
        lines = (self.labels / "ts.txt").read_text().splitlines()
        self.assertEqual(len(lines), 1)
        parts = lines[0].split()
        xc, w = float(parts[1]), float(parts[3])
        self.assertAlmostEqual((xc - w / 2) * 1126, 400.0, delta=1.0)
        self.assertAlmostEqual((xc + w / 2) * 1126, 726.0, delta=1.0)

    def test_overlap_resolve_keeps_outer_and_specific(self):
        rules = dict(self.rules)
        rules["classes"] = {}
        rules["overlap_resolve"] = {"min_overlap": 0.8, "generic_classes": ["bubble_text"]}
        names = {0: "bubble_text", 3: "bubble_voice", 7: "card_share"}
        def yline(cls, x1, y1, x2, y2):
            return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
        self._write("ov", 1126, 2436, [
            yline(7, 194, 1166, 970, 2123),    # 外层共享卡片
            yline(0, 190, 1476, 968, 1806),    # 卡片内 bubble_text → 丢弃
            yline(3, 197, 806, 476, 936),      # 语音气泡
            yline(0, 190, 805, 474, 936),      # 与语音重叠的 bubble_text → 丢弃
            yline(0, 190, 350, 500, 450),      # 独立 bubble_text → 保留
            yline(0, 190, 340, 400, 440),      # 与上一个 bubble_text 重叠（更小）→ 丢弃
        ])
        rep = snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        self.assertEqual(rep["boxes_overlap_dropped"], 3)
        out = [l.split() for l in (self.labels / "ov.txt").read_text().splitlines()]
        self.assertEqual(len(out), 3)
        self.assertTrue(any(int(p[0]) == 7 for p in out))
        self.assertTrue(any(int(p[0]) == 3 for p in out))
        texts = [p for p in out if int(p[0]) == 0]
        self.assertEqual(len(texts), 1)
        # 保留的是较大的那个 bubble_text（y=300..400）
        yc, h = float(texts[0][2]), float(texts[0][4])
        self.assertAlmostEqual((yc - h / 2) * 2436, 350.0, delta=1.0)

    def test_infer_name_label_next_to_avatar(self):
        from PIL import ImageDraw
        rules = dict(self.rules)
        rules["classes"] = {"avatar_other": {"x1": 36, "x2": 162, "height": 129},
                            "name_label": {"x1": 198}}
        rules["infer_name_label"] = {"enabled": True, "x1": 198, "pad_top": 10,
                                     "pad_bottom": 13, "pad_right": 3}
        names = {12: "avatar_other", 13: "name_label", 0: "bubble_text"}
        def yline(cls, x1, y1, x2, y2):
            return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
        # 群聊：头像 + 名称文字 + 气泡；名称未检出
        self._write("nm", 1126, 2436, [
            yline(12, 36, 400, 162, 529),
            yline(0, 190, 455, 900, 650),
        ])
        img_path = self.images / "nm.png"
        with Image.open(img_path) as im:
            im = im.copy()
        d = ImageDraw.Draw(im)
        d.rectangle([205, 402, 600, 438], fill=(120, 120, 120))  # 名称文字
        im.save(img_path)
        rep = snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        self.assertEqual(rep["boxes_inferred"], 1)
        lines = [l.split() for l in (self.labels / "nm.txt").read_text().splitlines()]
        nls = [p for p in lines if int(p[0]) == 13]
        self.assertEqual(len(nls), 1)
        xc, yc, w, h = map(float, nls[0][1:])
        x1 = (xc - w / 2) * 1126; x2 = (xc + w / 2) * 1126
        y1 = (yc - h / 2) * 2436; y2 = (yc + h / 2) * 2436
        self.assertAlmostEqual(x1, 198.0, delta=0.5)
        self.assertAlmostEqual(x2, 603.0, delta=1.5)
        self.assertAlmostEqual(y1, 392.0, delta=1.5)
        self.assertAlmostEqual(y2, 451.0, delta=1.5)
        # 单聊：头像和气泡同一行，没有名称，不应补
        self._write("single", 1126, 2436, [
            yline(12, 36, 400, 162, 529),
            yline(0, 190, 401, 900, 600),
        ])
        img2 = self.images / "single.png"
        with Image.open(img2) as im:
            im = im.copy()
        d = ImageDraw.Draw(im)
        d.rectangle([210, 430, 700, 470], fill=(20, 20, 20))  # 气泡内文字
        im.save(img2)
        snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        single_lines = [l.split() for l in (self.labels / "single.txt").read_text().splitlines()]
        self.assertFalse(any(int(p[0]) == 13 for p in single_lines))

    def test_classify_type_by_blue_pixels(self):
        from PIL import ImageDraw
        rules = dict(self.rules)
        rules["classes"] = {"bubble_text": {"x1": 190}, "bubble_text_self": {"x2": 930},
                            "share_code": {"x1": 190}, "share_code_self": {"x2": 930},
                            "direct_link": {"x1": 190}, "direct_link_self": {"x2": 930}}
        rules["classify_type"] = {
            "enabled": True,
            "share_code": {"from": ["bubble_text", "bubble_text_self"], "min_blue_px": 300,
                           "region_x": 0.55, "region_y": 0.55, "min_region_px": 300,
                           "max_bbox_width": 200, "min_bbox_height": 25, "max_bbox_height": 90,
                           "max_right_gap": 140, "max_bottom_gap": 110},
            "direct_link": {"from": ["bubble_text", "bubble_text_self"], "min_blue_px": 300,
                            "min_bbox_width": 200},
            "map_location": {"from": ["card_share", "card_share_self"], "min_pin_px": 300},
        }
        names = {0: "bubble_text", 1: "bubble_text_self", 7: "card_share",
                 31: "share_code", 32: "share_code_self", 33: "direct_link",
                 34: "direct_link_self", 35: "map_location"}
        def yline(cls, x1, y1, x2, y2):
            return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
        self._write("cl", 1126, 2436, [
            yline(0, 190, 400, 900, 600),    # 分享口令：右下紧凑蓝块
            yline(1, 200, 800, 930, 1060),   # 直接链接（自己）：整行宽蓝字
            yline(7, 190, 1200, 900, 1600),  # 地图位置：蓝色图钉
            yline(0, 190, 1700, 900, 1900),  # 普通文本
        ])
        img_path = self.images / "cl.png"
        with Image.open(img_path) as im:
            im = im.copy()
        d = ImageDraw.Draw(im)
        blue = (104, 120, 154)
        d.rectangle([700, 530, 790, 575], fill=blue)       # 紧凑 91x46
        d.rectangle([400, 1000, 700, 1030], fill=blue)     # 宽 301
        d.ellipse([740, 1320, 796, 1395], fill=(52, 125, 246))  # 图钉形状（竖椭圆 56x75）
        d.rectangle([700, 1800, 780, 1850], fill=(95, 156, 208))  # 高饱和 emoji 蓝 → 不算
        im.save(img_path)
        rep = snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        self.assertEqual(rep["boxes_reclassified"], 3)
        out = [l.split() for l in (self.labels / "cl.txt").read_text().splitlines()]
        classes = sorted(int(p[0]) for p in out)
        self.assertEqual(classes, [0, 31, 34, 35])

    def test_card_share_link_icon_review(self):
        import tempfile
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            # 模板：一段深灰图案
            tpl = Image.new("L", (20, 20), 255)
            td = ImageDraw.Draw(tpl)
            td.line([2, 15, 16, 4], fill=120, width=3)
            td.line([12, 3, 17, 9], fill=120, width=2)
            tpl_path = root / "tpl.png"
            tpl.save(tpl_path)

            def make(img_name, with_icon):
                im = Image.new("RGB", (1126, 2436), (255, 255, 255))
                if with_icon:
                    im.paste(tpl.convert("RGB"), (230, 740))
                im.save(images / f"{img_name}.png")
                (labels / f"{img_name}.txt").write_text(
                    "7 0.484 0.267 0.631 0.123\n")  # card_share 约 [190,500,901,800]
            make("with", True)
            make("without", False)
            rules = {"resolution": [1126, 2436], "classes": {},
                     "card_share_link_icon": {"enabled": True, "template": str(tpl_path),
                                              "min_ncc": 0.6, "region_left": 200, "region_bottom": 90}}
            rep = snap_boxes.process_labels(images, labels, rules, {7: "card_share"}, apply=False)
            self.assertEqual(rep["card_share_checked"], 2)
            names = [x["image"] for x in rep["card_share_without_icon"]]
            self.assertEqual(names, ["without.png"])

    def test_classify_card_subtypes(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            # 三个 20x20 模板
            def make_tpl(name, pattern):
                im = Image.new("L", (20, 20), 255)
                d = ImageDraw.Draw(im)
                if pattern == "link":
                    d.line([2, 16, 16, 4], fill=110, width=3)
                    d.line([10, 3, 17, 10], fill=110, width=2)
                elif pattern == "file":
                    d.rectangle([3, 2, 15, 17], outline=140, width=2)
                    d.line([4, 5, 12, 5], fill=140)
                    d.line([4, 9, 12, 9], fill=140)
                else:
                    d.rectangle([2, 5, 17, 16], outline=145, width=2)
                    d.polygon([(5, 14), (9, 9), (13, 14)], outline=145)
                p = root / f"{name}.png"; im.save(p); return p
            tpl_link = make_tpl("link", "link")
            tpl_file = make_tpl("file", "file")
            tpl_group = make_tpl("group", "group")

            rules = {"resolution": [1126, 2436], "classes": {},
                     "classify_card": {
                         "enabled": True,
                         "meeting": {"min_blue_px": 1000, "min_height": 500, "to": "tencent_meeting_card"},
                         "link": {"template": str(tpl_link), "min_ncc": 0.6,
                                  "region_left": 400, "region_bottom": 180, "to": "link_card"},
                         "file": {"templates": [str(tpl_file)], "min_ncc": 0.6, "to": "file_card"},
                         "group_invite": {"templates": [str(tpl_group)], "min_ncc": 0.6,
                                          "to": "group_invite_card"},
                         "plain_text": {"max_colored_px": 100, "max_blue_px": 100,
                                        "min_height": 400, "to": "bubble_text"},
                     }}
            names = {0: "bubble_text", 7: "card_share", 25: "card_share_self",
                     37: "file_card", 38: "file_card_self", 39: "tencent_meeting_card",
                     41: "group_invite_card", 43: "link_card"}
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            def base():
                return Image.new("RGB", (1126, 2436), (255, 255, 255))
            link_tpl_img = Image.open(tpl_link).convert("RGB")
            file_tpl_img = Image.open(tpl_file).convert("RGB")
            group_tpl_img = Image.open(tpl_group).convert("RGB")

            im = base(); im.paste(link_tpl_img, (260, 840))
            im.save(images / "a.png"); (labels / "a.txt").write_text(yline(7, 190, 500, 900, 900) + "\n")
            im = base(); im.paste(file_tpl_img, (720, 560))
            im.save(images / "b.png"); (labels / "b.txt").write_text(yline(25, 190, 500, 900, 900) + "\n")
            im = base(); ImageDraw.Draw(im).rectangle([300, 800, 700, 900], fill=(98, 114, 149))
            im.save(images / "c.png"); (labels / "c.txt").write_text(yline(7, 190, 500, 900, 1100) + "\n")
            im = base(); im.paste(group_tpl_img, (740, 700))
            im.save(images / "d.png"); (labels / "d.txt").write_text(yline(7, 190, 500, 900, 900) + "\n")
            im = base(); ImageDraw.Draw(im).rectangle([220, 560, 800, 1400], fill=(49, 49, 49))
            im.save(images / "e.png"); (labels / "e.txt").write_text(yline(7, 190, 500, 900, 1500) + "\n")

            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_reclassified"], 5)
            got = {n: int((labels / f"{n}.txt").read_text().split()[0])
                   for n in ("a", "b", "c", "d", "e")}
            self.assertEqual(got, {"a": 43, "b": 38, "c": 39, "d": 41, "e": 0})

    def test_infer_system_notification_blocks_and_cleanup(self):
        from PIL import ImageDraw
        rules = {"resolution": [1126, 2436], "classes": {},
                 "infer_system_notification": {
                     "enabled": True, "center_x": 563, "center_tolerance": 12,
                     "y_min": 290, "y_max": 2165, "x_min": 60, "x_max": 1066,
                     "luma_min": 120, "luma_max": 215, "sat_max": 60,
                     "min_line_height": 25, "max_line_height": 75, "min_line_px": 150,
                     "max_dark_frac": 0.03, "bg_min": 226, "bg_max": 246,
                     "group_gap": 50, "pad_x": 8, "pad_y": 6}}
        names = {0: "bubble_text", 11: "system_notification", 14: "timestamp"}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        gray = (170, 170, 170)
        d.rectangle([430, 320, 696, 360], fill=gray)   # 已有 timestamp 的灰行
        d.rectangle([330, 500, 796, 540], fill=gray)   # 系统提示块：两行，gap 38
        d.rectangle([420, 578, 706, 618], fill=gray)
        d.rectangle([380, 700, 746, 740], fill=gray)   # 另一条单行系统提示
        self._write("sys", 1126, 2436, [
            "14 0.5 0.14 0.236 0.017",     # timestamp 覆盖第一行
            "0 0.5 0.24 0.65 0.08",        # 误标 bubble_text（只含灰字）
        ])
        img.save(self.images / "sys.png")
        rep = snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        self.assertEqual(rep["boxes_system_inferred"], 2)
        out = [l.split() for l in (self.labels / "sys.txt").read_text().splitlines()]
        classes = sorted(int(p[0]) for p in out)
        self.assertEqual(classes, [11, 11, 14])
        # 误标 bubble_text 被删
        self.assertFalse(any(int(p[0]) == 0 for p in out))

    def test_infer_system_notification_skips_block_overlapping_name_or_avatar(self):
        from PIL import ImageDraw
        rules = {"resolution": [1126, 2436], "classes": {},
                 "infer_system_notification": {
                     "enabled": True, "center_x": 563, "center_tolerance": 12,
                     "y_min": 290, "y_max": 2165, "x_min": 60, "x_max": 1066,
                     "luma_min": 120, "luma_max": 215, "sat_max": 60,
                     "min_line_height": 25, "max_line_height": 75, "min_line_px": 150,
                     "max_dark_frac": 0.03, "bg_min": 226, "bg_max": 246,
                     "group_gap": 50, "pad_x": 8, "pad_y": 6,
                     "skip_overlap_classes": ["avatar_other", "name_label"],
                     "skip_overlap_ratio": 0.15}}
        names = {11: "system_notification", 12: "avatar_other", 13: "name_label"}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([200, 320, 500, 360], fill=(170, 170, 170))
        def yline(cls, x1, y1, x2, y2):
            return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
        self._write("sys_skip", 1126, 2436, [
            yline(12, 36, 360, 162, 490),
            yline(13, 198, 310, 510, 370)])
        img.save(self.images / "sys_skip.png")
        rep = snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        self.assertEqual(rep["boxes_system_inferred"], 0)
        out = [int(l.split()[0]) for l in (self.labels / "sys_skip.txt").read_text().splitlines() if l.strip()]
        self.assertNotIn(11, out)

    def test_infer_system_notification_replaces_mislabeled_bubble_quote(self):
        from PIL import ImageDraw
        rules = {"resolution": [1126, 2436], "classes": {},
                 "infer_system_notification": {
                     "enabled": True, "center_x": 563, "center_tolerance": 12,
                     "y_min": 290, "y_max": 2165, "x_min": 60, "x_max": 1066,
                     "luma_min": 120, "luma_max": 215, "sat_max": 60,
                     "min_line_height": 25, "max_line_height": 75, "min_line_px": 150,
                     "max_dark_frac": 0.03, "bg_min": 226, "bg_max": 246,
                     "group_gap": 50, "pad_x": 8, "pad_y": 6}}
        names = {5: "bubble_quote", 11: "system_notification"}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([279, 1857, 842, 1901], fill=(170, 170, 170))  # 居中灰字“拍了拍”
        self._write("quote", 1126, 2436, ["5 0.489 0.771 0.574 0.0355"])
        img.save(self.images / "quote.png")
        rep = snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        self.assertEqual(rep["boxes_system_inferred"], 1)
        out = [l.split() for l in (self.labels / "quote.txt").read_text().splitlines()]
        classes = sorted(int(p[0]) for p in out)
        self.assertEqual(classes, [11])
        self.assertFalse(any(int(p[0]) == 5 for p in out))

    def test_infer_system_notification_skips_or_uses_timestamp(self):
        from PIL import ImageDraw
        from unittest.mock import patch
        rules = {"resolution": [1126, 2436], "classes": {},
                 "infer_system_notification": {
                     "enabled": True, "center_x": 563, "center_tolerance": 12,
                     "y_min": 290, "y_max": 2165, "x_min": 60, "x_max": 1066,
                     "luma_min": 120, "luma_max": 215, "sat_max": 60,
                     "min_line_height": 25, "max_line_height": 75, "min_line_px": 150,
                     "max_dark_frac": 0.03, "bg_min": 226, "bg_max": 246,
                     "group_gap": 50, "pad_x": 8, "pad_y": 6}}
        names = {11: "system_notification", 14: "timestamp"}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([330, 1000, 796, 1040], fill=(170, 170, 170))  # 居中灰字日期
        img.save(self.images / "ts.png")
        (self.labels / "ts.txt").write_text("14 0.5 0.413 0.42 0.02\n")
        with patch.object(snap_boxes, "_ocr_crop_texts", return_value=["2025年4月17日 11:28"]):
            rep = snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        out = [l.split()[0] for l in (self.labels / "ts.txt").read_text().splitlines()]
        self.assertEqual(out, ["14"])  # 不改成 system_notification，也不新增重复 timestamp
        # 模型漏检时间戳时补 timestamp 而不是 system_notification
        img2 = Image.new("RGB", (1126, 2436), (237, 237, 237))
        ImageDraw.Draw(img2).rectangle([330, 1000, 796, 1040], fill=(170, 170, 170))
        img2.save(self.images / "ts2.png")
        (self.labels / "ts2.txt").write_text("")
        with patch.object(snap_boxes, "_ocr_crop_texts", return_value=["15:21"]):
            rep2 = snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        out2 = [l.split()[0] for l in (self.labels / "ts2.txt").read_text().splitlines()]
        self.assertEqual(out2, ["14"])
        # 已有偏心 timestamp 与灰字重叠：应替换为居中的 timestamp（不丢时间戳）
        img3 = Image.new("RGB", (1126, 2436), (237, 237, 237))
        ImageDraw.Draw(img3).rectangle([330, 1000, 796, 1040], fill=(170, 170, 170))
        img3.save(self.images / "ts3.png")
        (self.labels / "ts3.txt").write_text("14 0.41 0.413 0.42 0.02\n")
        with patch.object(snap_boxes, "_ocr_crop_texts", return_value=["2025年4月17日 11:28"]):
            snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        out3 = [l.split() for l in (self.labels / "ts3.txt").read_text().splitlines()]
        self.assertEqual([p[0] for p in out3], ["14"])
        xc = float(out3[0][1])
        self.assertAlmostEqual(xc * 1126, 563, delta=2)

    def test_group_announcement_and_video_classification(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {0: "bubble_text", 2: "bubble_image", 4: "bubble_video",
                     10: "bubble_video_self", 19: "group_announcement"}
            rules = {"resolution": [1126, 2436],
                     "classes": {"group_announcement": {"box": [17, 292, 1091, 432]}},
                     "classify_group_announcement": {
                         "enabled": True, "box": [17, 292, 1091, 432],
                         "from": ["bubble_text", "bubble_text_self"],
                         "min_overlap": 0.5, "yellow_min_px": 300},
                     "classify_video": {
                         "enabled": True,
                         "template": str(ROOT / "layout_assets" / "video_play_icon.png"),
                         "white_threshold": 225, "min_ncc": 0.7,
                         "from": ["bubble_image", "bubble_image_self"]}}
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            # 公告条：白底 + 黄色喇叭，bubble_text 覆盖公告区域
            im = Image.new("RGB", (1126, 2436), (237, 237, 237))
            d = ImageDraw.Draw(im)
            d.rounded_rectangle([17, 292, 1091, 432], radius=16, fill=(255, 255, 255))
            d.rectangle([60, 330, 130, 400], fill=(255, 180, 0))
            im.save(images / "ga.png")
            (labels / "ga.txt").write_text(yline(0, 190, 299, 1122, 430) + "\n")
            # 视频：深色画面 + 白色播放按钮
            tpl = Image.open(ROOT / "layout_assets" / "video_play_icon.png").convert("L")
            im2 = Image.new("RGB", (1126, 2436), (237, 237, 237))
            ImageDraw.Draw(im2).rectangle([193, 600, 625, 1106], fill=(40, 40, 40))
            white_layer = Image.new("RGB", tpl.size, (255, 255, 255))
            im2.paste(white_layer, (193 + 141, 600 + 206), tpl.point(lambda v: 255 if v > 127 else 0))
            im2.save(images / "vid.png")
            (labels / "vid.txt").write_text(yline(2, 193, 600, 625, 1106) + "\n")
            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_reclassified"], 2)
            ga = (labels / "ga.txt").read_text().split()
            self.assertEqual(int(ga[0]), 19)
            self.assertAlmostEqual((float(ga[1]) - float(ga[3]) / 2) * 1126, 17.0, delta=1.0)
            vid = (labels / "vid.txt").read_text().split()
            self.assertEqual(int(vid[0]), 4)

    def test_infer_group_announcement_and_moved_content_boundary(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {0: "bubble_text", 19: "group_announcement", 30: "title_bar"}
            rules = {"resolution": [1126, 2436],
                     "classes": {"group_announcement": {"box": [17, 292, 1091, 432]}},
                     "infer_group_announcement": {
                         "enabled": True, "box": [17, 292, 1091, 432],
                         "yellow_min_px": 300, "min_white_frac": 0.6},
                     "content_boundary": {
                         "enabled": True, "y_min": 264, "y_min_group_announcement": 456,
                         "y_max": 2141, "exclude": ["title_bar", "group_announcement"]}}
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            # 群公告条白底+黄色喇叭，模型漏检公告条；顶部裁切气泡 y1=425 应裁到群公告下分隔线 456
            im = Image.new("RGB", (1126, 2436), (237, 237, 237))
            d = ImageDraw.Draw(im)
            d.rounded_rectangle([17, 292, 1091, 432], radius=16, fill=(255, 255, 255))
            d.rectangle([60, 330, 130, 400], fill=(255, 180, 0))
            im.save(images / "ga.png")
            (labels / "ga.txt").write_text(
                yline(0, 190, 425, 969, 556) + "\n" + yline(30, 400, 172, 700, 225) + "\n")
            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_inferred"], 1)
            out = {}
            for l in (labels / "ga.txt").read_text().splitlines():
                q = l.split(); c = int(q[0]); xc, yc, w, h = map(float, q[1:])
                out[c] = [round((xc - w / 2) * 1126), round((yc - h / 2) * 2436),
                          round((xc + w / 2) * 1126), round((yc + h / 2) * 2436)]
            self.assertIn(19, out)
            self.assertEqual(out[19], [17, 292, 1091, 432])
            self.assertEqual(out[0][1], 456)
            self.assertEqual(out[30][1], 172)
            # 无群公告：顶部白色文本气泡（白占比低）不补标，内容边界保持 264
            im2 = Image.new("RGB", (1126, 2436), (237, 237, 237))
            d2 = ImageDraw.Draw(im2)
            d2.rectangle([190, 264, 554, 396], fill=(255, 255, 255))
            d2.rectangle([210, 300, 330, 380], fill=(255, 180, 0))
            im2.save(images / "nga.png")
            (labels / "nga.txt").write_text(yline(0, 190, 240, 554, 396) + "\n")
            rep2 = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            out2 = (labels / "nga.txt").read_text().split()
            self.assertEqual(int(out2[0]), 0)
            self.assertEqual(rep2["boxes_inferred"], 0)
            xc, yc, w, h = map(float, out2[1:])
            self.assertEqual(round((yc - h / 2) * 2436), 264)

    def test_screenshot_bubble_becomes_self_image(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {0: "bubble_text", 20: "bubble_image_self", 17: "avatar_self"}
            rules = {"resolution": [1126, 2436], "classes": {},
                     "classify_screenshot_bubble": {
                         "enabled": True, "from": ["bubble_text", "bubble_text_self"],
                         "luma_threshold": 180, "min_components": 8,
                         "max_glyph_height": 16, "expand_px": 30, "bg_tolerance": 12}}
            im = Image.new("RGB", (1126, 2436), (238, 238, 238))
            d = ImageDraw.Draw(im)
            d.rectangle([958, 470, 1087, 600], fill=(200, 200, 200))   # avatar_self
            d.rectangle([360, 500, 900, 700], fill=(255, 255, 255))    # 表格截图气泡
            for row in range(12):                                     # 极小字体
                for col in range(40):
                    x = 380 + col * 12; y = 520 + row * 14
                    d.rectangle([x, y, x + 4, y + 5], fill=(90, 90, 90))
            im.save(images / "shot.png")
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            (labels / "shot.txt").write_text(
                yline(0, 190, 500, 900, 700) + "\n" + yline(17, 958, 470, 1087, 600) + "\n")
            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_reclassified"], 1)
            out = [l.split() for l in (labels / "shot.txt").read_text().splitlines()]
            img_line = [p for p in out if int(p[0]) == 20]
            self.assertEqual(len(img_line), 1)
            xc, w = float(img_line[0][1]), float(img_line[0][3])
            self.assertAlmostEqual((xc - w / 2) * 1126, 360.0, delta=2.0)
            self.assertAlmostEqual((xc + w / 2) * 1126, 900.0, delta=2.0)

    def test_spam_filter_and_protected_title_bar(self):
        from PIL import ImageDraw
        rules = {"resolution": [1126, 2436], "classes": {},
                 "spam_filter": {
                     "cross_title": {"enabled": True, "y_top": 132, "y_bottom": 264,
                                     "min_x1": 180, "max_width": 850},
                     "composite_bubble": {"enabled": True,
                                          "from": ["bubble_text", "bubble_text_self"],
                                          "contain_classes": ["timestamp", "bubble_quote"],
                                          "min_contain": 0.8}},
                 "overlap_resolve": {"min_overlap": 0.8,
                                     "generic_classes": ["bubble_text", "bubble_text_self"],
                                     "protected_classes": ["title_bar"]}}
        names = {0: "bubble_text", 14: "timestamp", 30: "title_bar"}
        im = Image.new("RGB", (1126, 2436), (237, 237, 237))
        ImageDraw.Draw(im).rectangle([185, 700, 800, 730], fill=(120, 120, 120))
        im.save(self.images / "sp.png")
        def yline(cls, x1, y1, x2, y2):
            return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
        self._write("sp", 1126, 2436, [
            yline(0, 26, 8, 1084, 1038),     # 跨标题栏整屏幻觉框 → 丢
            yline(0, 183, 1244, 976, 2125),  # 包含 timestamp 的合成 bubble_text → 丢
            yline(14, 394, 1777, 727, 1836),
            yline(0, 190, 690, 800, 760),    # 正常气泡
            yline(30, 400, 160, 700, 220),   # title_bar
        ])
        # 重新画测试图片（_write 会覆盖为纯色，这里补画完再跑）
        im2 = Image.new("RGB", (1126, 2436), (237, 237, 237))
        ImageDraw.Draw(im2).rectangle([185, 700, 800, 730], fill=(120, 120, 120))
        im2.save(self.images / "sp.png")
        rep = snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        self.assertEqual(rep["boxes_spam_dropped"], 2)
        out = [l.split() for l in (self.labels / "sp.txt").read_text().splitlines()]
        classes = sorted(int(p[0]) for p in out)
        self.assertEqual(classes, [0, 14, 30])

    def test_meeting_from_bubble_classification(self):
        from PIL import ImageDraw
        rules = {"resolution": [1126, 2436], "classes": {},
                 "classify_type": {"enabled": True,
                                   "meeting_from_bubble": {
                                       "from": ["bubble_text", "bubble_text_self"],
                                       "min_blue_px": 8000, "min_height": 500,
                                       "min_white_frac": 0.5, "max_green_frac": 0.2,
                                       "to": "tencent_meeting_card"}}}
        names = {0: "bubble_text", 39: "tencent_meeting_card"}
        im = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(im)
        d.rectangle([200, 300, 980, 900], fill=(255, 255, 255))    # 白卡片
        d.rectangle([260, 500, 900, 620], fill=(95, 113, 149))      # 大量蓝字区域 640*120
        d.rectangle([260, 700, 800, 760], fill=(50, 50, 50))
        im.save(self.images / "mt.png")
        def yline(cls, x1, y1, x2, y2):
            return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
        self._write("mt", 1126, 2436, [yline(0, 200, 300, 980, 900)])
        im.save(self.images / "mt.png")
        rep = snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        self.assertEqual(rep["boxes_reclassified"], 1)
        self.assertEqual(int((self.labels / "mt.txt").read_text().split()[0]), 39)

    def test_content_boundary_clips_only_crossing_boxes(self):
        rules = {"resolution": [1126, 2436], "classes": {},
                 "content_boundary": {"enabled": True, "y_min": 264, "exclude": ["title_bar"]}}
        names = {2: "bubble_image", 30: "title_bar"}
        self._write("cb", 1126, 2436, [
            "2 0.5 0.205 0.6 0.25",     # bubble_image 跨越分隔线 → y1 裁到 264
            "30 0.5 0.08 0.27 0.04",    # title_bar 不裁
        ])
        snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        out = {}
        for l in (self.labels / "cb.txt").read_text().splitlines():
            q = l.split(); c = int(q[0]); xc, yc, w, h = map(float, q[1:])
            out[c] = [round((xc - w / 2) * 1126), round((yc - h / 2) * 2436),
                      round((xc + w / 2) * 1126), round((yc + h / 2) * 2436)]
        self.assertEqual(out[2][1], 264)
        self.assertLess(out[30][1], 264)

    def test_classify_sticker_bubble(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {0: "bubble_text", 16: "sticker", 1: "bubble_text_self", 29: "sticker_self"}
            rules = {"resolution": [1126, 2436], "classes": {},
                     "classify_sticker_bubble": {
                         "enabled": True, "from": ["bubble_text", "bubble_text_self"],
                         "max_dark_frac": 0.05, "to": "sticker"}}
            im = Image.new("RGB", (1126, 2436), (237, 237, 237))
            d = ImageDraw.Draw(im)
            d.ellipse([200, 400, 320, 520], fill=(255, 200, 50))
            d.ellipse([230, 430, 245, 445], fill=(0, 0, 0))
            d.ellipse([275, 430, 290, 445], fill=(0, 0, 0))
            d.arc([230, 460, 290, 500], start=0, end=180, fill=(0, 0, 0), width=2)
            im.save(images / "st.png")
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            (labels / "st.txt").write_text(yline(0, 190, 400, 320, 520) + "\n")
            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_reclassified"], 1)
            self.assertEqual(int((labels / "st.txt").read_text().split()[0]), 16)
            im2 = Image.new("RGB", (1126, 2436), (237, 237, 237))
            d2 = ImageDraw.Draw(im2)
            for i in range(6):
                d2.rectangle([210 + i*60, 900, 260 + i*60, 940], fill=(40, 40, 40))
            im2.save(images / "tx.png")
            (labels / "tx.txt").write_text(yline(0, 190, 900, 320, 940) + "\n")
            snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(int((labels / "tx.txt").read_text().split()[0]), 0)

    def test_green_map_pin_and_excel_file_card(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {7: "card_share", 25: "card_share_self", 35: "map_location", 38: "file_card_self"}
            rules = {"resolution": [1126, 2436], "classes": {},
                     "classify_type": {"enabled": True,
                         "map_location": {"from": ["card_share", "card_share_self"],
                                          "min_pin_px": 300, "green_pin": True}},
                     "classify_card": {"enabled": True,
                         "file": {"templates": [str(ROOT / "layout_assets" / "file_icon_excel.png")],
                                  "min_ncc": 0.55, "to": "file_card"},
                         "plain_text": {"max_colored_px": 100, "max_blue_px": 100,
                                        "min_height": 400, "to": "bubble_text"}}}
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            im = Image.new("RGB", (1126, 2436), (237, 237, 237))
            d = ImageDraw.Draw(im)
            d.rectangle([190, 400, 600, 800], fill=(255, 255, 255))
            green = (14, 194, 100)
            d.ellipse([362, 445, 438, 521], fill=green)          # 外圆 76x76
            d.ellipse([382, 465, 418, 501], fill=(255, 255, 255))  # 空心
            d.rectangle([392, 505, 408, 570], fill=green)        # 竖杆
            im.save(images / "map.png")
            (labels / "map.txt").write_text(yline(7, 190, 400, 600, 800) + "\n")
            tpl = Image.open(ROOT / "layout_assets" / "file_icon_excel.png").convert("RGB")
            d.rectangle([190, 1100, 900, 1450], fill=(255, 255, 255))
            im.paste(tpl, (738, 1200))
            im.save(images / "xls.png")
            (labels / "xls.txt").write_text(yline(25, 190, 1100, 900, 1450) + "\n")
            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(int((labels / "map.txt").read_text().split()[0]), 35)
            self.assertEqual(int((labels / "xls.txt").read_text().split()[0]), 38)

    def test_classify_notification_banner(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {0: "bubble_text", 18: "notification_banner"}
            rules = {"resolution": [1126, 2436], "classes": {},
                     "classify_notification_banner": {
                         "enabled": True, "from": ["bubble_text", "notification_banner"],
                         "x2_rel_min": 0.985, "y1_rel": [0.095, 0.115],
                         "y2_rel": [0.145, 0.170], "height_rel": [0.048, 0.060],
                         "width_rel": [0.19, 0.33], "min_aspect": 2.0, "max_aspect": 3.3,
                         "min_white_frac": 0.65, "green_min_frac": 0.04,
                         "green_max_frac": 0.15, "max_dark_frac": 0.02,
                         "to": "notification_banner"}}
            im = Image.new("RGB", (1126, 2436), (238, 238, 238))
            d = ImageDraw.Draw(im)
            # 右上白色胶囊：x 790..1120 y 255..383
            d.rounded_rectangle([790, 255, 1120, 383], radius=50, fill=(251, 251, 251))
            # 绿色文字/双箭头块约 4-15%
            d.rectangle([860, 300, 1080, 320], fill=(81, 207, 143))
            im.save(images / "nb.png")
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            (labels / "nb.txt").write_text(yline(0, 790, 255, 1120, 383) + "\n")
            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_reclassified"], 1)
            self.assertEqual(int((labels / "nb.txt").read_text().split()[0]), 18)

    def test_sticker_rejects_green_text_bubble_and_text(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {1: "bubble_text_self", 0: "bubble_text", 29: "sticker_self", 16: "sticker"}
            rules = {"resolution": [1126, 2436], "classes": {},
                     "classify_sticker_bubble": {
                         "enabled": True, "from": ["bubble_text", "bubble_text_self"],
                         "max_dark_frac": 0.05, "min_colored_frac": 0.05,
                         "max_green_bg_frac": 0.25, "to": "sticker"}}
            im = Image.new("RGB", (1126, 2436), (237, 237, 237))
            d = ImageDraw.Draw(im)
            # 绿色自气泡 "好"：彩色占比高但是绿色气泡背景 → 不应成 sticker_self
            d.rounded_rectangle([787, 600, 930, 730], radius=12, fill=(149, 236, 105))
            # 白气泡黑字 "好"：彩色占比 0 → 不应成 sticker
            d.rounded_rectangle([190, 900, 331, 1031], radius=12, fill=(255, 255, 255))
            d.rectangle([230, 930, 290, 1000], fill=(30, 30, 30))
            im.save(images / "t.png")
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            (labels / "t.txt").write_text(
                yline(1, 787, 600, 930, 730) + "\n" + yline(0, 190, 900, 331, 1031) + "\n")
            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_reclassified"], 0)

    def test_input_boundary_keeps_and_clips_crossing(self):
        rules = {"resolution": [1126, 2436], "classes": {},
                 "content_boundary": {"enabled": True, "y_min": 264, "y_max": 2141,
                                      "exclude": ["title_bar"]},
                 "bands": {"input": {"y_min": 2141, "fully_below": True}}}
        names = {0: "bubble_text"}
        def yline(cls, x1, y1, x2, y2):
            return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
        self._write("ib", 1126, 2436, [
            yline(0, 190, 1862, 980, 2160),  # 跨输入栏 → 保留并裁到 2141
        ])
        rep = snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        self.assertEqual(rep["boxes_dropped"], 0)
        parts = (self.labels / "ib.txt").read_text().split()
        yc, h = float(parts[2]), float(parts[4])
        self.assertAlmostEqual((yc + h / 2) * 2436, 2141.0, delta=1.0)

    def test_infer_wecom_icon_kept_in_title_bar(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {30: "title_bar", 45: "wecom_icon"}
            rules = {"resolution": [1126, 2436],
                     "classes": {},
                     "bands": {"top": {"y_max": 264, "fully_above": True}},
                     "infer_wecom_icon": {
                         "enabled": True,
                         "template": str(ROOT / "layout_assets" / "wecom_icon.png"),
                         "x_min": 250, "x_max": 1060, "y_min": 150, "y_max": 245,
                         "min_ncc": 0.8}}
            im = Image.new("RGB", (1126, 2436), (237, 237, 237))
            tpl = Image.open(ROOT / "layout_assets" / "wecom_icon.png").convert("RGB")
            im.paste(tpl, (889, 177))
            im.save(images / "w.png")
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            (labels / "w.txt").write_text(yline(30, 140, 172, 874, 225) + "\n")
            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_inferred"], 1)
            out = [l.split() for l in (labels / "w.txt").read_text().splitlines()]
            icon = [p for p in out if int(p[0]) == 45]
            self.assertEqual(len(icon), 1)
            xc, yc, w, h = map(float, icon[0][1:])
            self.assertAlmostEqual((xc - w / 2) * 1126, 889.0, delta=1.0)
            self.assertAlmostEqual((yc - h / 2) * 2436, 177.0, delta=1.0)

    def test_cross_title_drops_icon_container_and_duplicate_outer(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {7: "card_share", 0: "bubble_text", 45: "wecom_icon"}
            rules = {"resolution": [1126, 2436], "classes": {},
                     "spam_filter": {"cross_title": {
                         "enabled": True, "y_top": 132, "y_bottom": 264,
                         "min_x1": 180, "max_width": 850, "max_white_frac": 0.25,
                         "drop_if_contains": ["wecom_icon"], "dedupe_overlap": 0.8}}}
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            # 白底整屏 card_share（白占比>0.25）覆盖标题栏企业微信图标 → 丢弃
            im = Image.new("RGB", (1126, 2436), (237, 237, 237))
            ImageDraw.Draw(im).rectangle([17, 292, 1091, 432], fill=(255, 255, 255))
            im.save(images / "a.png")
            (labels / "a.txt").write_text(
                yline(45, 721, 177, 773, 219) + "\n" + yline(7, 5, 0, 1105, 435) + "\n")
            # 外层跨标题栏 bubble_text 与内层非跨标题栏 bubble_text 重合 → 丢弃外层
            (labels / "a.txt").write_text(
                (labels / "a.txt").read_text()
                + yline(0, 0, 0, 1094, 774) + "\n" + yline(0, 210, 0, 991, 769) + "\n")
            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_spam_dropped"], 2)
            out = [l.split() for l in (labels / "a.txt").read_text().splitlines()]
            classes = sorted(int(p[0]) for p in out)
            self.assertEqual(classes, [0, 45])

    def test_map_location_pin_ignores_title_bar_icon(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {7: "card_share", 35: "map_location"}
            rules = {"resolution": [1126, 2436], "classes": {},
                     "classify_type": {"enabled": True,
                                       "share_code": {"from": []},
                                       "direct_link": {"from": []},
                                       "map_location": {"from": ["card_share"],
                                                        "min_pin_px": 300, "pin_y_min": 264,
                                                        "green_pin": False}}}
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            # 标题栏里 44x38 蓝图标（>300px），跨标题栏 card_share 不应被判成 map_location
            im = Image.new("RGB", (1126, 2436), (237, 237, 237))
            d = ImageDraw.Draw(im)
            d.rectangle([721, 177, 765, 215], fill=(30, 100, 220))
            d.rectangle([200, 500, 900, 800], fill=(255, 255, 255))
            im.save(images / "m.png")
            (labels / "m.txt").write_text(yline(7, 5, 0, 1105, 435) + "\n")
            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_reclassified"], 0)
            self.assertEqual(int((labels / "m.txt").read_text().split()[0]), 7)

    def test_redpacket_height_ladder_keeps_short_card(self):
        rules = {"resolution": [1126, 2436],
                 "classes": {"redpacket": {"x1": 196, "width": 703,
                                           "height_ladder": [265, 331], "max_height_delta": 30}}}
        names = {8: "redpacket"}
        def yline(cls, x1, y1, x2, y2):
            return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
        self._write("rp", 1126, 2436, [
            yline(8, 189, 1202, 898, 1465),   # 短卡 h=263 → 应吸附到 265 而非 331
            yline(8, 194, 335, 900, 671),     # 高卡 h=336 → 应吸附到 331
        ])
        snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        boxes = []
        for l in (self.labels / "rp.txt").read_text().splitlines():
            q = l.split(); xc, yc, w, h = map(float, q[1:])
            boxes.append((round((yc - h / 2) * 2436), round((yc + h / 2) * 2436)))
        self.assertAlmostEqual(boxes[0][1] - boxes[0][0], 265, delta=1)
        self.assertAlmostEqual(boxes[1][1] - boxes[1][0], 331, delta=1)

    def test_classify_transfer_card_by_check_icon(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {8: "redpacket", 9: "transfer"}
            rules = {"resolution": [1126, 2436], "classes": {},
                     "classify_transfer": {
                         "enabled": True, "from": ["redpacket", "redpacket_self"],
                         "white_threshold": 220,
                         "check_templates": [str(ROOT / "layout_assets" / "transfer_check_icon.png")],
                         "check_min_ncc": 0.7,
                         "label_templates": [str(ROOT / "layout_assets" / "transfer_label_text.png")],
                         "label_min_ncc": 0.7}}
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            im = Image.new("RGB", (1126, 2436), (237, 237, 237))
            d = ImageDraw.Draw(im)
            d.rectangle([196, 400, 899, 730], fill=(253, 206, 157))
            check = Image.open(ROOT / "layout_assets" / "transfer_check_icon.png").convert("RGB")
            im.paste(check, (233, 432))
            d.rectangle([196, 900, 899, 1230], fill=(253, 206, 157))  # 无对勾/转账字样 → 保持 redpacket
            im.save(images / "tr.png")
            (labels / "tr.txt").write_text(
                yline(8, 196, 400, 899, 730) + "\n" + yline(8, 196, 900, 899, 1230) + "\n")
            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_reclassified"], 1)
            out = sorted(int(l.split()[0]) for l in (labels / "tr.txt").read_text().splitlines())
            self.assertEqual(out, [8, 9])

    def test_map_pin_rejects_word_icon_like_blob(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {7: "card_share", 35: "map_location"}
            rules = {"resolution": [1126, 2436], "classes": {},
                     "classify_type": {"enabled": True,
                                       "share_code": {"from": []},
                                       "direct_link": {"from": []},
                                       "map_location": {"from": ["card_share"],
                                                        "min_pin_px": 300, "pin_y_min": 264,
                                                        "green_pin": False,
                                                        "blue_pin": True, "blue_max_px": 6000,
                                                        "blue_min_width": 20, "blue_max_width": 100,
                                                        "blue_min_height": 30, "blue_max_height": 150,
                                                        "blue_min_fill": 0.2, "blue_max_fill": 0.8,
                                                        "blue_min_aspect": 1.15}}}
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            im = Image.new("RGB", (1126, 2436), (237, 237, 237))
            d = ImageDraw.Draw(im)
            d.rectangle([196, 560, 900, 820], fill=(255, 255, 255))
            d.rectangle([724, 609, 855, 774], fill=(43, 125, 210))  # Word 蓝色大图标 132x166 fill≈0.89
            im.save(images / "w.png")
            (labels / "w.txt").write_text(yline(7, 190, 555, 900, 826) + "\n")
            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_reclassified"], 0)
            self.assertEqual(int((labels / "w.txt").read_text().split()[0]), 7)

    def test_word_file_card_template(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {7: "card_share", 37: "file_card"}
            rules = {"resolution": [1126, 2436], "classes": {},
                     "classify_card": {"enabled": True,
                                       "file": {"templates": ["layout_assets/file_icon_word.png"],
                                                "min_ncc": 0.55, "to": "file_card"}}}
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            im = Image.new("RGB", (1126, 2436), (237, 237, 237))
            d = ImageDraw.Draw(im)
            d.rectangle([190, 555, 900, 826], fill=(255, 255, 255))
            word = Image.open(ROOT / "layout_assets" / "file_icon_word.png").convert("RGB")
            im.paste(word, (718, 603))
            im.save(images / "wf.png")
            (labels / "wf.txt").write_text(yline(7, 190, 555, 900, 826) + "\n")
            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_reclassified"], 1)
            self.assertEqual(int((labels / "wf.txt").read_text().split()[0]), 37)

    def test_meeting_requires_ocr_keyword(self):
        from unittest import mock
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {0: "bubble_text", 39: "tencent_meeting_card"}
            rules = {"resolution": [1126, 2436], "classes": {},
                     "classify_type": {"enabled": True,
                                       "share_code": {"from": []},
                                       "direct_link": {"from": []},
                                       "map_location": {"from": []},
                                       "meeting_from_bubble": {
                                           "from": ["bubble_text", "bubble_text_self"],
                                           "min_blue_px": 8000, "min_height": 500,
                                           "min_white_frac": 0.5, "max_green_frac": 0.2,
                                           "require_keywords": ["腾讯会议"],
                                           "to": "tencent_meeting_card"}}}
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            im = Image.new("RGB", (1126, 2436), (237, 237, 237))
            d = ImageDraw.Draw(im)
            d.rectangle([198, 460, 982, 1826], fill=(255, 255, 255))
            d.rectangle([240, 700, 840, 820], fill=(87, 107, 149))  # 60000 蓝像素
            im.save(images / "mt2.png")
            (labels / "mt2.txt").write_text(yline(0, 198, 460, 982, 1826) + "\n")
            with mock.patch.object(snap_boxes, "_ocr_crop_texts", return_value=["一个普通链接文本"]):
                rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
                self.assertEqual(rep["boxes_reclassified"], 0)
                self.assertEqual(int((labels / "mt2.txt").read_text().split()[0]), 0)
            with mock.patch.object(snap_boxes, "_ocr_crop_texts", return_value=["邀请您参加腾讯会议"]):
                rep2 = snap_boxes.process_labels(images, labels, rules, names, apply=True)
                self.assertEqual(rep2["boxes_reclassified"], 1)
                self.assertEqual(int((labels / "mt2.txt").read_text().split()[0]), 39)

    def test_fix_card_sides_by_avatar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {12: "avatar_other", 17: "avatar_self", 43: "link_card",
                     44: "link_card_self", 37: "file_card", 38: "file_card_self"}
            rules = {"resolution": [1126, 2436], "classes": {},
                     "fix_card_sides": {"enabled": True,
                                        "classes": ["link_card", "file_card"],
                                        "min_y_overlap": 20}}
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            self._write("cs", 1126, 2436, [
                yline(44, 194, 1430, 900, 1880),   # link_card_self + 左侧 avatar_other → link_card
                yline(12, 36, 1385, 162, 1514),
                yline(37, 190, 600, 900, 850),     # file_card + 右侧 avatar_self → file_card_self
                yline(17, 958, 580, 1087, 710),
            ])
            rep = snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_reclassified"], 2)
            classes = sorted(int(l.split()[0]) for l in (self.labels / "cs.txt").read_text().splitlines())
            self.assertEqual(classes, [12, 17, 38, 43])

    def test_classify_video_from_notification_banner(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {4: "bubble_video", 18: "notification_banner"}
            rules = {"resolution": [1126, 2436], "classes": {},
                     "classify_video": {
                         "enabled": True,
                         "template": str(ROOT / "layout_assets" / "video_play_icon.png"),
                         "white_threshold": 225, "min_ncc": 0.7,
                         "from": ["notification_banner", "sticker"]}}
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            tpl = Image.open(ROOT / "layout_assets" / "video_play_icon.png").convert("L")
            im = Image.new("RGB", (1126, 2436), (237, 237, 237))
            d = ImageDraw.Draw(im)
            d.rectangle([202, 1680, 766, 2104], fill=(40, 40, 40))
            white_layer = Image.new("RGB", tpl.size, (255, 255, 255))
            im.paste(white_layer, (202 + 141, 1680 + 206), tpl.point(lambda v: 255 if v > 127 else 0))
            im.save(images / "vv.png")
            (labels / "vv.txt").write_text(yline(18, 202, 1674, 770, 2108) + "\n")
            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_reclassified"], 1)
            self.assertEqual(int((labels / "vv.txt").read_text().split()[0]), 4)

    def test_voice_bubble_with_tiny_text_becomes_bubble_text(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {0: "bubble_text", 3: "bubble_voice", 1: "bubble_text_self", 21: "bubble_voice_self"}
            rules = {"resolution": [1126, 2436], "classes": {},
                     "classify_voice_text": {
                         "enabled": True, "from": ["bubble_voice", "bubble_voice_self"],
                         "dark_threshold": 140, "max_dark_px": 200,
                         "max_dark_frac": 0.005, "min_height": 100}}
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            im = Image.new("RGB", (1126, 2436), (237, 237, 237))
            d = ImageDraw.Draw(im)
            d.rounded_rectangle([197, 500, 332, 630], radius=12, fill=(255, 255, 255))
            d.ellipse([241, 561, 247, 567], fill=(20, 20, 20))          # 只有一个点号的短文字
            d.rounded_rectangle([197, 900, 476, 1030], radius=12, fill=(255, 255, 255))
            for i in range(120):                                         # 模拟语音波形/时长（大量深色像素）
                d.rectangle([220 + (i % 20) * 10, 930 + (i // 20) * 8,
                             226 + (i % 20) * 10, 936 + (i // 20) * 8], fill=(90, 90, 90))
            im.save(images / "vt.png")
            (labels / "vt.txt").write_text(
                yline(3, 197, 500, 332, 630) + "\n" + yline(3, 197, 900, 476, 1030) + "\n")
            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_reclassified"], 1)
            classes = sorted(int(l.split()[0]) for l in (labels / "vt.txt").read_text().splitlines())
            self.assertEqual(classes, [0, 3])

    def test_infer_missing_image_bubble_next_to_avatar(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            names = {17: "avatar_self", 12: "avatar_other", 2: "bubble_image",
                     20: "bubble_image_self", 14: "timestamp"}
            rules = {"resolution": [1126, 2436], "classes": {},
                     "infer_image_bubble": {
                         "enabled": True, "bg_tolerance": 12,
                         "min_width": 120, "min_height": 60, "min_area": 8000,
                         "min_fill": 0.35, "min_colored_frac": 0.01,
                         "side_pad": 8, "y_pad": 30, "min_y_overlap": 20}}
            def yline(cls, x1, y1, x2, y2):
                return f"{cls} {(x1+x2)/2/1126:.6f} {(y1+y2)/2/2436:.6f} {(x2-x1)/1126:.6f} {(y2-y1)/2436:.6f}"
            im = Image.new("RGB", (1126, 2436), (237, 237, 237))
            d = ImageDraw.Draw(im)
            d.rectangle([958, 923, 1087, 1052], fill=(150, 170, 190))  # avatar_self
            d.rectangle([363, 923, 923, 1131], fill=(255, 255, 255))  # 白底截图
            d.rectangle([363, 923, 923, 980], fill=(20, 60, 160))     # 蓝色表头 → 有彩色
            im.save(images / "ib.png")
            (labels / "ib.txt").write_text(
                yline(17, 958, 923, 1087, 1052) + "\n" + yline(14, 390, 1200, 730, 1260) + "\n")
            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_inferred"], 1)
            lines = [l.split() for l in (labels / "ib.txt").read_text().splitlines()]
            img_line = [p for p in lines if int(p[0]) == 20]
            self.assertEqual(len(img_line), 1)
            xc, yc, w, h = map(float, img_line[0][1:])
            self.assertAlmostEqual((xc - w / 2) * 1126, 363, delta=4)
            self.assertAlmostEqual((yc - h / 2) * 2436, 923, delta=4)
            # 纯白文字块（无彩色）不应被补成图片
            im2 = Image.new("RGB", (1126, 2436), (237, 237, 237))
            d2 = ImageDraw.Draw(im2)
            d2.rectangle([958, 923, 1087, 1052], fill=(150, 170, 190))
            d2.rectangle([190, 923, 930, 1100], fill=(255, 255, 255))
            im2.save(images / "tb.png")
            (labels / "tb.txt").write_text(yline(17, 958, 923, 1087, 1052) + "\n")
            rep2 = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep2["boxes_inferred"], 0)

    def test_missing_image_counted(self):
        (self.labels / "e.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        rep = snap_boxes.process_labels(self.images, self.labels, self.rules, self.names, apply=False)
        self.assertEqual(rep["images_missing_image"], 1)



import json
import subprocess


class BandCliTests(unittest.TestCase):
    def test_check_band(self):
        bands = {"top": {"y_max": 290}, "input": {"y_min": 2165}}
        self.assertEqual(snap_boxes.check_band((36.0, 200.0, 162.0, 330.0), bands), "top")
        self.assertEqual(snap_boxes.check_band((36.0, 2000.0, 162.0, 2300.0), bands), "input")
        self.assertIsNone(snap_boxes.check_band((36.0, 500.0, 162.0, 630.0), bands))
        # 完全在分隔线以上才丢弃；跨分隔线的首条消息保留
        bands2 = {"top": {"y_max": 264, "fully_above": True}, "input": {"y_min": 2165}}
        self.assertEqual(snap_boxes.check_band((36.0, 100.0, 162.0, 264.0), bands2), "top")
        self.assertIsNone(snap_boxes.check_band((36.0, 100.0, 162.0, 300.0), bands2))
        self.assertIsNone(snap_boxes.check_band((36.0, 267.0, 162.0, 400.0), bands2))
        self.assertIsNone(snap_boxes.check_band((190.0, 275.0, 800.0, 402.0), bands2))
        # status 带同样：跨过状态栏/标题栏的框保留
        bands3 = {"status": {"y_max": 132, "fully_above": True},
                  "top": {"y_max": 264, "fully_above": True}}
        self.assertEqual(snap_boxes.check_band((36.0, 10.0, 162.0, 132.0), bands3), "status")
        self.assertIsNone(snap_boxes.check_band((210.0, 0.0, 989.0, 768.0), bands3))

    def test_build_summary(self):
        items = [
            {"class": "avatar_other", "flag": False},
            {"class": "avatar_other", "flag": True},
            {"class": "bubble_text", "flag": False},
        ]
        s = snap_boxes.build_summary(items)
        self.assertEqual(s["avatar_other"], {"n": 2, "flagged": 1})
        self.assertEqual(s["bubble_text"], {"n": 1, "flagged": 0})

    def test_cli_dry_run_then_apply(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            Image.new("RGB", (1126, 2436), (240, 240, 240)).save(images / "a.png")
            (labels / "a.txt").write_text("0 0.084 0.5 0.116 0.053\n")
            rules = root / "rules.yaml"
            rules.write_text(
                "resolution: [1126, 2436]\n"
                "classes:\n  avatar_other: {x1: 36, x2: 162, height: 129}\n"
                "bands:\n  top: {y_max: 290}\n  input: {y_min: 2165}\n"
                "flag_threshold_px: 12\n"
            )
            names = root / "wechat.yaml"
            names.write_text("names:\n  0: avatar_other\n")
            report = root / "report.json"
            base = [sys.executable, str(ROOT / "scripts" / "snap_boxes.py"),
                    "--images", str(images), "--labels", str(labels),
                    "--rules", str(rules), "--dataset-yaml", str(names), "--report", str(report)]
            before = (labels / "a.txt").read_text()
            r = subprocess.run(base, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("[snap]", r.stdout)
            self.assertTrue(report.exists())
            self.assertEqual((labels / "a.txt").read_text(), before)
            data = json.loads(report.read_text())
            self.assertEqual(data["images_scanned"], 1)
            r = subprocess.run(base + ["--apply"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotEqual((labels / "a.txt").read_text(), before)


    def test_cli_accepts_dry_run_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            Image.new("RGB", (1126, 2436), (240, 240, 240)).save(images / "a.png")
            (labels / "a.txt").write_text("0 0.084 0.5 0.116 0.053\n")
            rules = root / "rules.yaml"
            rules.write_text(
                "resolution: [1126, 2436]\n"
                "classes:\n  avatar_other: {x1: 36, x2: 162, height: 129}\n"
                "flag_threshold_px: 12\n"
            )
            names = root / "wechat.yaml"
            names.write_text("names:\n  0: avatar_other\n")
            base = [sys.executable, str(ROOT / "scripts" / "snap_boxes.py"),
                    "--images", str(images), "--labels", str(labels),
                    "--rules", str(rules), "--dataset-yaml", str(names)]
            before = (labels / "a.txt").read_text()
            r = subprocess.run(base + ["--dry-run"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual((labels / "a.txt").read_text(), before)
            r = subprocess.run(base + ["--dry-run", "--apply"], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)


class BandDropTests(unittest.TestCase):
    def test_band_drop_except_title_bar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            Image.new("RGB", (1126, 2436), (240, 240, 240)).save(images / "a.png")
            (labels / "a.txt").write_text(
                "0 0.5 0.02 0.5 0.02\n"     # bubble_text 在顶栏带 → 丢弃
                "0 0.5 0.95 0.5 0.02\n"     # bubble_text 在输入栏带 → 丢弃
                "1 0.5 0.08 1.0 0.06\n"     # title_bar → 保留
                "2 0.5 0.02 0.3 0.02\n"     # 无规则的 timestamp 在顶栏带 → 丢弃
                "0 0.5 0.5 0.5 0.05\n")     # 正常区域 → 保留
            rules = {
                "resolution": [1126, 2436],
                "classes": {"bubble_text": {"x1": 190}, "title_bar": {"box": [0, 132, 1126, 290]}},
                "bands": {"status": {"y_max": 132}, "top": {"y_max": 264, "fully_above": True},
                          "input": {"y_min": 2165}},
                "flag_threshold_px": 12,
            }
            names = {0: "bubble_text", 1: "title_bar", 2: "timestamp"}
            rep = snap_boxes.process_labels(images, labels, rules, names, apply=True)
            self.assertEqual(rep["boxes_dropped"], 3)
            lines = (labels / "a.txt").read_text().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertTrue(any(l.startswith("1 ") for l in lines))


class RuleFixAdditionalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.images = root / "images"; self.labels = root / "labels"
        self.images.mkdir(); self.labels.mkdir()

    def _yline(self, cls, x1, y1, x2, y2, w=1126, h=2436):
        return f"{cls} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}"

    def _run(self, img, name, lines, rules, names, patches=None, apply=True):
        img.save(self.images / f"{name}.png")
        (self.labels / f"{name}.txt").write_text("\n".join(lines) + "\n")
        base = {"resolution": [1126, 2436], "classes": {}, "bands": {}}
        base.update(rules)
        from contextlib import ExitStack
        from unittest.mock import patch
        with ExitStack() as stack:
            for attr, val in (patches or {}).items():
                stack.enter_context(patch.object(snap_boxes, attr, return_value=val))
            rep = snap_boxes.process_labels(self.images, self.labels, base, names, apply=apply)
        out = [l.split() for l in (self.labels / f"{name}.txt").read_text().splitlines()]
        return rep, out

    def test_namecard_sticker_becomes_card_share(self):
        from PIL import ImageDraw
        names = {7: "card_share", 16: "sticker"}
        rules = {"classify_namecard": {
            "enabled": True, "from": ["sticker", "card_share"],
            "keywords": ["客服名片", "名片"], "min_white_frac": 0.5}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([188, 1626, 897, 1896], fill=(255, 255, 255))
        d.rectangle([250, 1680, 400, 1780], fill=(30, 140, 220))
        _, out = self._run(img, "nc", [self._yline(16, 188, 1626, 897, 1896)], rules, names,
                           patches={"_ocr_crop_texts": ["八爪云在线客服", "客服名片"]})
        self.assertEqual([int(p[0]) for p in out], [7])

    def test_infer_group_invite_card_from_ocr_and_white_card(self):
        from PIL import ImageDraw
        names = {0: "bubble_text", 41: "group_invite_card"}
        rules = {"infer_group_invite_card": {
            "enabled": True, "keywords": ["邀请你加入群聊"], "white_threshold": 245,
            "y_min": 264, "y_max": 2141, "x_min": 150, "x_max": 1000,
            "min_width": 450, "min_height": 140, "row_white_min": 150}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([202, 1236, 904, 1578], fill=(255, 255, 255))
        d.rectangle([230, 1280, 650, 1330], fill=(20, 20, 20))
        rep, out = self._run(img, "inv", [self._yline(0, 200, 500, 900, 600)], rules, names,
                             patches={"_ocr_full_items": [{"text": "邀请你加入群聊",
                                                          "box": [234.0, 1278.0, 631.0, 1328.0]}]})
        classes = [int(p[0]) for p in out]
        self.assertIn(41, classes)
        self.assertEqual(rep["boxes_inferred"], 1)
        ps = [p for p in out if int(p[0]) == 41][0]
        xc, yc, w, h = map(float, ps[1:])
        self.assertAlmostEqual((xc - w / 2) * 1126, 202, delta=3)
        self.assertAlmostEqual((xc + w / 2) * 1126, 904, delta=3)
        self.assertAlmostEqual((yc - h / 2) * 2436, 1236, delta=3)
        self.assertAlmostEqual((yc + h / 2) * 2436, 1578, delta=3)

    def test_trim_name_label_overlap_all_classes(self):
        names = {0: "bubble_text", 8: "redpacket", 13: "name_label", 37: "file_card"}
        rules = {"trim_name_label_overlap": {
            "enabled": True, "name_classes": ["name_label"],
            "exclude_classes": ["title_bar", "group_announcement"], "min_height": 30}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        lines = [self._yline(8, 193, 1549, 905, 1896),
                 self._yline(0, 190, 1590, 700, 1720),
                 self._yline(37, 193, 845, 900, 1200),
                 self._yline(13, 198, 1546, 335, 1605),
                 self._yline(13, 198, 900, 350, 960)]
        rep, out = self._run(img, "rpname", lines, rules, names)
        boxes = {(int(p[0]), round((float(p[1]) - float(p[3]) / 2) * 1126)): p for p in out}
        # 红包与上方 name_label 重叠：裁到姓名框下方
        rp = [p for p in out if int(p[0]) == 8][0]
        xc, yc, w, h = map(float, rp[1:])
        self.assertAlmostEqual((yc - h / 2) * 2436, 1605, delta=2)
        # 普通文字气泡与上方 name_label 重叠也要裁剪
        bt = [p for p in out if int(p[0]) == 0 and float(p[2]) * 2436 > 1600][0]
        xc, yc, w, h = map(float, bt[1:])
        self.assertAlmostEqual((yc - h / 2) * 2436, 1605, delta=2)
        fc = [p for p in out if int(p[0]) == 37][0]
        xc, yc, w, h = map(float, fc[1:])
        self.assertAlmostEqual((yc - h / 2) * 2436, 960, delta=2)

    def test_filter_truncated_timestamp_and_system_reclass(self):
        from PIL import ImageDraw
        names = {11: "system_notification", 14: "timestamp"}
        rules = {"content_boundary": {"enabled": True, "y_min": 264, "y_max": 2141},
                 "filter_truncated_timestamps": {
                     "enabled": True, "classes": ["timestamp", "system_notification"],
                     "min_height": 45, "boundary_tolerance": 3,
                     "system_keywords": ["撤回", "拍了拍", "已添加", "加入了群聊"]}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([300, 264, 800, 296], fill=(165, 165, 165))
        # 截断的日期时间 → 丢弃
        _, out = self._run(img, "tt", [self._yline(14, 300, 264, 800, 296)], rules, names,
                           patches={"_ocr_crop_texts": ["2025年11月14日 08:08"]})
        self.assertEqual(out, [])
        # 原始框跨过顶边界（y1<264）时同样生效
        _, out1b = self._run(img, "tt2", [self._yline(14, 300, 250, 800, 296)], rules, names,
                             patches={"_ocr_crop_texts": ["2025年11月14日 08:08"]})
        self.assertEqual(out1b, [])
        # class 已是 timestamp 且贴边截断：OCR 读不出也要丢弃
        _, out1c = self._run(img, "tt3", [self._yline(14, 300, 264, 800, 296)], rules, names,
                             patches={"_ocr_crop_texts": []})
        self.assertEqual(out1c, [])
        # 截断的系统提示文本 → 改判 system_notification，保留
        _, out2 = self._run(img, "tsys", [self._yline(14, 300, 264, 800, 296)], rules, names,
                            patches={"_ocr_crop_texts": ["你撤回了一条消息"]})
        self.assertEqual([int(p[0]) for p in out2], [11])
        _, out2b = self._run(img, "tsys2", [self._yline(14, 300, 250, 800, 296)], rules, names,
                             patches={"_ocr_crop_texts": ["你撤回了一条消息"]})
        self.assertEqual([int(p[0]) for p in out2b], [11])

    def test_truncated_inferred_system_notification_uses_expanded_ocr(self):
        # 底部截断的 timestamp 被 infer_system_notifications 误补成 system_notification 时，
        # 贴合框 OCR 为空但扩大一点能读到时间，仍应丢弃
        from PIL import ImageDraw
        names = {11: "system_notification", 14: "timestamp"}
        rules = {
            "resolution": [1126, 2436],
            "boundary": {"enabled": True, "y_min": 264, "y_max": 2141},
            "filter_truncated_timestamps": {
                "enabled": True, "classes": ["timestamp", "system_notification"],
                "min_height": 45, "boundary_tolerance": 3,
                "system_keywords": ["撤回了一条消息"]}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        ImageDraw.Draw(img).rectangle([403, 2099, 721, 2141], fill=(150, 150, 150))
        calls = []
        def fake_ocr(im, box):
            calls.append([round(v) for v in box])
            if box[3] - box[1] <= 43:
                return []
            return ["12月8", "10:13"]
        img.save(self.images / "truncsys.png")
        (self.labels / "truncsys.txt").write_text(
            self._yline(11, 403, 2099, 721, 2141) + "\n")
        from unittest.mock import patch
        base = {"resolution": [1126, 2436], "classes": {}, "bands": {}}
        base.update(rules)
        with patch.object(snap_boxes, "_ocr_crop_texts", side_effect=fake_ocr):
            snap_boxes.process_labels(self.images, self.labels, base, names, apply=True)
        out = [l for l in (self.labels / "truncsys.txt").read_text().splitlines() if l.strip()]
        self.assertEqual(out, [])
        self.assertGreaterEqual(len(calls), 2)

    def test_validate_video_without_evidence_reverts_to_image(self):
        from PIL import ImageDraw
        names = {2: "bubble_image", 4: "bubble_video", 20: "bubble_image_self",
                 22: "bubble_video_self"}
        rules = {"classify_video": {
            "enabled": True,
            "template": str(ROOT / "layout_assets" / "video_play_icon.png"),
            "white_threshold": 225, "min_ncc": 0.99,
            "duration_regex": "(?<!\\d)\\d{1,2}:\\d{1,2}(?!\\d)",
            "min_duration_height": 200, "validate_existing": True,
            "from": ["bubble_image", "bubble_image_self"]}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        ImageDraw.Draw(img).rectangle([193, 268, 516, 747], fill=(180, 170, 160))
        # 模型直接预测 video 但既无播放模板也无时长 OCR → 改回 image
        _, out = self._run(img, "vbad", [self._yline(4, 193, 268, 516, 747)],
                           rules, names, patches={"_ocr_crop_texts": []})
        self.assertEqual([int(p[0]) for p in out], [2])
        # OCR 出 60:0（0:09 的误读）且高度足够 → 保留视频
        _, out2 = self._run(img, "vok", [self._yline(22, 605, 464, 930, 1022)],
                            rules, names, patches={"_ocr_crop_texts": ["60:0"]})
        self.assertEqual([int(p[0]) for p in out2], [22])

    def test_video_side_fixed_by_avatar(self):
        from PIL import ImageDraw
        names = {4: "bubble_video", 22: "bubble_video_self", 17: "avatar_self"}
        rules = {
            "classes": {"avatar_self": {"x1": 958, "x2": 1087, "height": 130},
                        "bubble_video_self": {"x2": 930}},
            "fix_card_sides": {"enabled": True, "classes": ["bubble_video"], "min_y_overlap": 20},
        }
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([958, 464, 1087, 594], fill=(120, 170, 200))  # 自己的头像
        d.rectangle([505, 464, 930, 1020], fill=(160, 160, 140))
        lines = [self._yline(17, 958, 464, 1087, 594),
                 self._yline(4, 193, 464, 930, 1020)]
        _, out = self._run(img, "vs", lines, rules, names)
        self.assertIn(22, [int(p[0]) for p in out])

    def test_filter_title_bar_not_top(self):
        names = {30: "title_bar"}
        rules = {"filter_title_bar": {"enabled": True, "max_y_center": 300}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        lines = [self._yline(30, 300, 150, 700, 225),     # 顶部正常
                 self._yline(30, 200, 2100, 750, 2200)]   # 底部误检
        rep, out = self._run(img, "tb", lines, rules, names)
        self.assertEqual(len(out), 1)
        self.assertEqual(rep["boxes_dropped"], 1)

    def test_call_record_from_bubble_text_ocr(self):
        from PIL import ImageDraw
        names = {0: "bubble_text", 1: "bubble_text_self", 9: "call_record",
                 10: "call_record_self"}
        rules = {"classify_call_record_bubble": {
            "enabled": True, "from": ["bubble_text", "bubble_text_self"],
            "keywords": ["通话时长", "取消", "拒绝", "未接听"],
            "min_height": 110, "max_height": 160}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        ImageDraw.Draw(img).rectangle([566, 1977, 930, 2106], fill=(150, 230, 150))
        _, out = self._run(img, "crb", [self._yline(1, 566, 1977, 930, 2106)],
                           rules, names, patches={"_ocr_crop_texts": ["取消"]})
        self.assertEqual([int(p[0]) for p in out], [10])
        # 普通文字不误判
        _, out2 = self._run(img, "txt", [self._yline(1, 566, 1977, 930, 2106)],
                            rules, names, patches={"_ocr_crop_texts": ["好的"]})
        self.assertEqual([int(p[0]) for p in out2], [1])

    def test_video_duration_fallback_without_play_template_match(self):
        from PIL import ImageDraw
        names = {20: "bubble_image_self", 22: "bubble_video_self"}
        rules = {"classify_video": {
            "enabled": True,
            "template": str(ROOT / "layout_assets" / "video_play_icon.png"),
            "white_threshold": 225, "min_ncc": 0.99,
            "duration_regex": "(?<!\\d)\\d{1,2}:\\d{2}(?!\\d)",
            "from": ["bubble_image", "bubble_image_self"]}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        ImageDraw.Draw(img).rectangle([365, 664, 926, 975], fill=(160, 150, 140))
        _, out = self._run(img, "vid", [self._yline(20, 365, 664, 926, 975)],
                           rules, names, patches={"_ocr_crop_texts": ["0:56"]})
        self.assertEqual([int(p[0]) for p in out], [22])
        # 截图里很多文字含时间、或过矮的半截时间戳，不能误判视频
        _, out2 = self._run(img, "shot", [self._yline(20, 365, 664, 926, 975)],
                            rules, names, patches={"_ocr_crop_texts": ["20:32", "个评价", "问答"]})
        self.assertEqual([int(p[0]) for p in out2], [20])
        _, out3 = self._run(img, "clip", [self._yline(20, 412, 149, 724, 305)],
                            rules, names, patches={"_ocr_crop_texts": ["20:54"]})
        self.assertEqual([int(p[0]) for p in out3], [20])

    def test_filter_blank_avatar(self):
        from PIL import ImageDraw
        names = {12: "avatar_other"}
        rules = {"filter_avatar": {"enabled": True, "classes": ["avatar_other"],
                                   "bg_tolerance": 18, "min_nonbg_frac": 0.05}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        ImageDraw.Draw(img).rectangle([300, 500, 400, 600], fill=(180, 60, 60))
        lines = [self._yline(12, 100, 500, 200, 600),   # 空白 → 丢弃
                 self._yline(12, 300, 500, 400, 600)]   # 有内容 → 保留
        rep, out = self._run(img, "av", lines, rules, names)
        self.assertEqual(len(out), 1)
        self.assertEqual(rep["boxes_dropped"], 1)
        ps = out[0]; xc, w = float(ps[1]), float(ps[3])
        self.assertAlmostEqual((xc - w / 2) * 1126, 300, delta=2)
        # 模型原始框在有色区域，但吸附到空白头像区后为空 → 丢弃
        rules2 = dict(rules)
        rules2["classes"] = {"avatar_other": {"x1": 700, "x2": 820, "height": 100}}
        img2 = Image.new("RGB", (1126, 2436), (237, 237, 237))
        ImageDraw.Draw(img2).rectangle([100, 500, 200, 600], fill=(180, 60, 60))
        _, out2 = self._run(img2, "av2", [self._yline(12, 100, 500, 200, 600)], rules2, names)
        self.assertEqual(out2, [])

    def test_clipped_timestamp_from_bubble_image(self):
        from PIL import ImageDraw
        names = {14: "timestamp", 20: "bubble_image_self"}
        rules = {"classify_clipped_timestamp": {
            "enabled": True, "from": ["bubble_image", "bubble_image_self"],
            "max_height": 100, "y1_max": 270, "min_width": 200, "max_width": 450,
            "center_x": 563, "center_tolerance": 40, "max_colored_frac": 0.02,
            "max_dark120_frac": 0.01, "min_dark210_frac": 0.01, "max_dark210_frac": 0.35}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        # 半截灰色时间文字
        for x0 in (430, 510, 590, 660):
            d.rectangle([x0, 272, x0 + 40, 292], fill=(165, 165, 165))
        _, out = self._run(img, "clip", [self._yline(20, 412, 264, 724, 305)], rules, names)
        self.assertEqual([int(p[0]) for p in out], [14])
        # 模型原始框跨过内容上边界（y1 < 264）：裁到边界后只剩扁扁一截灰字 → timestamp
        img2 = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d2 = ImageDraw.Draw(img2)
        for x0 in (430, 510, 590, 660):
            d2.rectangle([x0, 272, x0 + 40, 292], fill=(165, 165, 165))
        _, out2 = self._run(img2, "clip2", [self._yline(20, 412, 149, 724, 305)], rules, names)
        self.assertEqual([int(p[0]) for p in out2], [14])


    def test_classify_image_cards_requires_white_card(self):
        from PIL import ImageDraw
        names = {2: "bubble_image", 37: "file_card"}
        rules = {
            "classify_card": {
                "enabled": False,
                "link": {"template": str(ROOT / "layout_assets" / "link_icon_36.png"),
                         "min_ncc": 0.6, "region_left": 350, "region_bottom": 160},
                "file": {"templates": [str(ROOT / "layout_assets" / "file_icon_excel.png")],
                         "min_ncc": 0.55},
                "group_invite": {"templates": [], "min_ncc": 0.55}},
            "classify_image_cards": {
                "enabled": True,
                "from": ["bubble_image", "bubble_image_self", "file_card", "file_card_self"],
                "min_white_frac": 0.5, "white_luma": 228, "white_max_sat": 20}}
        # 彩色照片底，即使误匹配到文件图标模板也不能判 file_card
        img = Image.new("RGB", (1126, 2436), (60, 120, 180))
        d = ImageDraw.Draw(img)
        for x in range(186, 904, 40):
            d.rectangle([x, 1331, x + 20, 1601],
                        fill=(220, 80, 40) if (x // 40) % 2 else (40, 160, 90))
        tpl = Image.open(ROOT / "layout_assets" / "file_icon_excel.png").convert("RGB")
        img.paste(tpl, (740, 1360))
        _, out = self._run(img, "photo_file", [self._yline(2, 186, 1331, 904, 1601)],
                           rules, names)
        self.assertEqual([int(p[0]) for p in out], [2])
        # 白底卡片 + 模板仍应判 file_card
        img2 = Image.new("RGB", (1126, 2436), (237, 237, 237))
        ImageDraw.Draw(img2).rectangle([186, 1331, 904, 1601], fill=(255, 255, 255))
        img2.paste(tpl, (740, 1360))
        _, out2 = self._run(img2, "white_file", [self._yline(2, 186, 1331, 904, 1601)],
                            rules, names)
        self.assertEqual([int(p[0]) for p in out2], [37])

    def test_overlap_resolve_prefers_self_by_center_side(self):
        from PIL import Image
        rules = {"classes": {}, "overlap_resolve": {
            "min_overlap": 0.8,
            "generic_classes": ["bubble_image", "bubble_image_self"],
            "self_pair_prefer_side": True, "center_x": 563}}
        names = {2: "bubble_image", 20: "bubble_image_self"}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        _, out = self._run(img, "selfside", [
            self._yline(2, 499, 264, 925, 437),
            self._yline(20, 499, 264, 925, 437)], rules, names)
        self.assertEqual([int(p[0]) for p in out], [20])
        _, out2 = self._run(img, "otherside", [
            self._yline(2, 193, 600, 761, 900),
            self._yline(20, 193, 600, 761, 900)], rules, names)
        self.assertEqual([int(p[0]) for p in out2], [2])

    def test_overlap_resolve_expands_direct_link_to_full_bubble(self):
        from PIL import Image
        rules = {"classes": {}, "overlap_resolve": {
            "min_overlap": 0.8, "generic_classes": ["bubble_text"],
            "expand_union_classes": ["direct_link", "direct_link_self"]}}
        names = {0: "bubble_text", 33: "direct_link"}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        _, out = self._run(img, "dlfull", [
            self._yline(0, 190, 264, 1010, 1933),
            self._yline(33, 190, 844, 1002, 2141)], rules, names)
        self.assertEqual(len(out), 1)
        self.assertEqual(int(out[0][0]), 33)
        xc, yc, w, h = map(float, out[0][1:])
        self.assertAlmostEqual((yc - h / 2) * 2436, 264, delta=2)
        self.assertAlmostEqual((yc + h / 2) * 2436, 2141, delta=2)
        self.assertAlmostEqual((xc - w / 2) * 1126, 190, delta=2)
        self.assertAlmostEqual((xc + w / 2) * 1126, 1010, delta=2)

    def test_overlap_resolve_merges_duplicate_bubble_text(self):
        from PIL import Image
        rules = {"classes": {}, "overlap_resolve": {
            "min_overlap": 0.8, "generic_classes": ["bubble_text"],
            "same_class_merge_overlap": 0.5}}
        names = {0: "bubble_text"}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        _, out = self._run(img, "dupbt", [
            self._yline(0, 190, 270, 990, 1543),
            self._yline(0, 190, 613, 992, 2079)], rules, names)
        self.assertEqual(len(out), 1)
        xc, yc, w, h = map(float, out[0][1:])
        self.assertAlmostEqual((yc - h / 2) * 2436, 270, delta=2)
        self.assertAlmostEqual((yc + h / 2) * 2436, 2079, delta=2)

    def test_validate_timestamp_text_reclassifies_system_prompt(self):
        from PIL import Image
        rules = {"validate_timestamp_text": {
            "enabled": True, "classes": ["timestamp"], "target": "system_notification",
            "system_keywords": ["撤回", "拍了拍", "打招呼"]}}
        names = {11: "system_notification", 14: "timestamp"}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        _, out = self._run(img, "ts_prompt", [self._yline(14, 338, 414, 788, 470)],
                           rules, names, patches={"_ocr_crop_texts": ["以上是打招呼的消息"]})
        self.assertEqual([int(p[0]) for p in out], [11])
        _, out2 = self._run(img, "ts_time", [self._yline(14, 395, 806, 731, 861)],
                            rules, names, patches={"_ocr_crop_texts": ["4月14日 20:42"]})
        self.assertEqual([int(p[0]) for p in out2], [14])
        _, out3 = self._run(img, "ts_empty", [self._yline(14, 395, 806, 731, 861)],
                            rules, names, patches={"_ocr_crop_texts": []})
        self.assertEqual([int(p[0]) for p in out3], [14])
        # OCR 只读出数字/星期片段时仍保留 timestamp
        for i, frag in enumerate((["9."], ["35"], ["星期", "15"])):
            _, out4 = self._run(img, f"ts_frag{i}", [self._yline(14, 398, 612, 727, 671)],
                                rules, names, patches={"_ocr_crop_texts": frag})
            self.assertEqual([int(p[0]) for p in out4], [14])
        # “你撤回了一条消息” 之类系统提示改判 system_notification
        _, out5 = self._run(img, "ts_recall", [self._yline(14, 398, 612, 727, 671)],
                            rules, names, patches={"_ocr_crop_texts": ["你撤回了一条消息"]})
        self.assertEqual([int(p[0]) for p in out5], [11])

    def test_classify_image_cards_detects_link_icon_in_bubble_text(self):
        from PIL import ImageDraw
        names = {0: "bubble_text", 1: "bubble_text_self", 43: "link_card", 44: "link_card_self"}
        rules = {
            "classify_card": {
                "enabled": False,
                "link": {"template": str(ROOT / "layout_assets" / "link_icon_36.png"),
                         "min_ncc": 0.6, "region_left": 350, "region_bottom": 160},
                "file": {"templates": [], "min_ncc": 0.55},
                "group_invite": {"templates": [], "min_ncc": 0.55}},
            "classify_image_cards": {
                "enabled": True,
                "from": ["bubble_image", "bubble_image_self", "file_card", "file_card_self",
                         "bubble_text", "bubble_text_self"],
                "min_white_frac": 0.5, "white_luma": 228, "white_max_sat": 20}}
        link = Image.open(ROOT / "layout_assets" / "link_icon_36.png").convert("RGB")
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([190, 1656, 898, 2099], fill=(255, 255, 255))
        img.paste(link, (215, 2030))
        _, out = self._run(img, "bt_link", [self._yline(0, 190, 1656, 898, 2099)],
                           rules, names)
        self.assertEqual([int(p[0]) for p in out], [43])
        img2 = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d2 = ImageDraw.Draw(img2)
        d2.rectangle([222, 1175, 930, 1621], fill=(255, 255, 255))
        img2.paste(link, (247, 1552))
        _, out2 = self._run(img2, "bts_link", [self._yline(1, 222, 1175, 930, 1621)],
                            rules, names)
        self.assertEqual([int(p[0]) for p in out2], [44])

    def test_infer_notification_banner_from_right_pill(self):
        from PIL import ImageDraw
        rules = {"resolution": [1126, 2436], "classes": {},
                 "content_boundary": {"enabled": True, "y_min": 264, "y_max": 2141},
                 "infer_notification_banner": {
                     "enabled": True, "y_search_offset": 20, "y_search": 240,
                     "x_min": 700, "pad_left": 47, "top_offset": 45, "height": 119,
                     "keywords": ["新消息", "群公告", "@"], "min_white_frac": 0.6}}
        names = {18: "notification_banner"}
        img = Image.new("RGB", (1126, 2436), (238, 238, 238))
        d = ImageDraw.Draw(img)
        d.rectangle([763, 309, 1125, 428], fill=(255, 255, 255))
        d.rectangle([810, 349, 1072, 387], fill=(0, 190, 90))
        _, out = self._run(img, "nb_pill", [], rules, names,
                           patches={"_ocr_crop_texts": ["23条新消息"]})
        out = [p for p in out if p]
        self.assertEqual(len(out), 1)
        self.assertEqual(int(out[0][0]), 18)
        xc, yc, w, h = map(float, out[0][1:])
        self.assertAlmostEqual((xc - w / 2) * 1126, 763, delta=2)
        self.assertAlmostEqual((yc - h / 2) * 2436, 309, delta=2)
        self.assertAlmostEqual((xc + w / 2) * 1126, 1125, delta=2)
        self.assertAlmostEqual((yc + h / 2) * 2436, 428, delta=2)
        # OCR 只读出 “10条亲” 之类片段也能按 “N条” 识别
        _, out2 = self._run(img, "nb_pill2", [], rules, names,
                            patches={"_ocr_crop_texts": ["10条亲"]})
        out2 = [p for p in out2 if p]
        self.assertEqual([int(p[0]) for p in out2], [18])

    def test_classify_miniprogram_card_from_footer_and_ocr(self):
        from PIL import ImageDraw
        names = {0: "bubble_text", 2: "bubble_image", 7: "card_share"}
        rules = {"classify_miniprogram_card": {
            "enabled": True,
            "from": ["bubble_text", "bubble_text_self", "bubble_image", "bubble_image_self"],
            "token_suffix": "小程序", "min_width": 400, "min_height": 250,
            "min_bottom_white_frac": 0.35, "min_colored_frac": 0.08, "to": "card_share"}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([190, 800, 900, 1600], fill=(255, 255, 255))
        d.rectangle([190, 800, 900, 1250], fill=(220, 80, 40))  # 彩色卡片内容
        _, out = self._run(img, "mp_card", [self._yline(0, 190, 800, 900, 1600)],
                           rules, names,
                           patches={"_ocr_crop_texts": ["赵云与阿斗", "S小程序"]})
        self.assertEqual([int(p[0]) for p in out], [7])

    def test_map_location_keyword_reclassifies_link_and_file_card(self):
        from PIL import Image
        names = {33: "direct_link", 35: "map_location", 37: "file_card", 43: "link_card"}
        rules = {"classify_type": {"enabled": True,
                                   "map_location": {"from": ["link_card", "link_card_self",
                                                             "file_card", "file_card_self"],
                                                    "keywords": ["高德地图", "腾讯地图"]}}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        _, out = self._run(img, "mapkw_link", [self._yline(43, 193, 1193, 909, 1595)],
                           rules, names, patches={"_ocr_crop_texts": ["龙胜篮球馆", "高德地图"]})
        self.assertEqual([int(p[0]) for p in out], [35])
        _, out2 = self._run(img, "mapkw_file", [self._yline(37, 209, 264, 923, 494)],
                            rules, names, patches={"_ocr_crop_texts": ["腾讯地图"]})
        self.assertEqual([int(p[0]) for p in out2], [35])

    def test_group_invite_card_x1_snapped(self):
        from PIL import Image
        names = {41: "group_invite_card"}
        rules = {"classes": {"group_invite_card": {"x1": 190}}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        _, out = self._run(img, "gi_x1", [self._yline(41, 162, 1230, 904, 1572)], rules, names)
        self.assertEqual(len(out), 1)
        xc, yc, w, h = map(float, out[0][1:])
        self.assertAlmostEqual((xc - w / 2) * 1126, 190, delta=1)

    def test_expand_to_white_bg_covers_white_bubble_edges(self):
        from PIL import ImageDraw
        names = {0: "bubble_text", 1: "bubble_text_self"}
        rules = {"expand_to_white_bg": {
            "enabled": True, "classes": ["bubble_text", "bubble_text_self"],
            "white_threshold": 250, "max_sat": 12,
            "row_white_frac": 0.35, "col_white_frac": 0.55,
            "y_min": 264, "y_max": 2141}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([201, 265, 981, 503], fill=(255, 255, 255))
        _, out = self._run(img, "wb", [self._yline(0, 190, 288, 977, 487)], rules, names)
        self.assertEqual(len(out), 1)
        xc, yc, w, h = map(float, out[0][1:])
        self.assertAlmostEqual((yc - h / 2) * 2436, 265, delta=2)
        self.assertAlmostEqual((yc + h / 2) * 2436, 503, delta=2)
        self.assertAlmostEqual((xc + w / 2) * 1126, 981, delta=2)

    def test_filter_system_overlap_drops_false_system_box(self):
        from PIL import Image
        names = {11: "system_notification", 12: "avatar_other", 18: "notification_banner"}
        rules = {"filter_system_overlap": {
            "enabled": True, "system_class": "system_notification",
            "overlap_classes": ["avatar_other", "notification_banner"],
            "min_overlap_of_smaller": 0.15}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        _, out = self._run(img, "sys_overlap", [
            self._yline(12, 36, 368, 162, 497),
            self._yline(11, 52, 352, 1073, 433)], rules, names)
        self.assertEqual([int(p[0]) for p in out], [12])

    def test_expand_system_notification_covers_left_text_pixels(self):
        from PIL import ImageDraw
        names = {11: "system_notification"}
        rules = {"expand_system_notification": {
            "enabled": True, "classes": ["system_notification"],
            "search_margin": 80, "pad_x": 8,
            "luma_min": 100, "luma_max": 225, "sat_max": 50}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([109, 288, 1012, 300], fill=(175, 175, 175))
        _, out = self._run(img, "sys_expand",
                           [self._yline(11, 116, 274, 1034, 423)], rules, names)
        xc, yc, w, h = map(float, out[0][1:])
        self.assertAlmostEqual((xc - w / 2) * 1126, 101, delta=2)

    def test_narrow_system_notification_becomes_timestamp_by_wide_ocr(self):
        from PIL import Image
        from unittest.mock import patch
        names = {11: "system_notification", 14: "timestamp"}
        rules = {"resolution": [1126, 2436], "classes": {},
                 "validate_narrow_system_timestamp": {
                     "enabled": True, "classes": ["system_notification"],
                     "max_height": 90, "max_width": 460,
                     "center_tolerance": 30, "target": "timestamp"}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        img.save(self.images / "narrow_sys.png")
        (self.labels / "narrow_sys.txt").write_text(
            self._yline(11, 420, 581, 706, 639) + "\n")
        calls = []
        def fake_ocr(im, box):
            calls.append([round(v) for v in box])
            return ["星其", "星期"] if len(calls) == 1 else ["星期日", "14:16"]
        base = {"resolution": [1126, 2436], "classes": {}, "bands": {}}
        base.update(rules)
        with patch.object(snap_boxes, "_ocr_crop_texts", side_effect=fake_ocr):
            snap_boxes.process_labels(self.images, self.labels, base, names, apply=True)
        out = [l.split() for l in (self.labels / "narrow_sys.txt").read_text().splitlines() if l.strip()]
        self.assertEqual([int(p[0]) for p in out], [14])
        self.assertGreaterEqual(len(calls), 2)

    def test_infer_short_timestamp_near_top_with_wide_ocr_fallback(self):
        from PIL import ImageDraw
        from unittest.mock import patch
        rules = {"resolution": [1126, 2436], "classes": {},
                 "infer_system_notification": {
                     "enabled": True, "center_x": 563, "center_tolerance": 12,
                     "y_min": 264, "y_max": 2165, "x_min": 60, "x_max": 1066,
                     "luma_min": 120, "luma_max": 215, "sat_max": 60,
                     "min_line_height": 25, "max_line_height": 75, "min_line_px": 150,
                     "max_dark_frac": 0.03, "bg_min": 226, "bg_max": 246,
                     "group_gap": 50, "pad_x": 8, "pad_y": 6}}
        names = {11: "system_notification", 14: "timestamp"}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        ImageDraw.Draw(img).rectangle([502, 268, 625, 306], fill=(170, 170, 170))
        img.save(self.images / "ts_top.png")
        (self.labels / "ts_top.txt").write_text("")
        calls = []
        def fake_ocr(im, box):
            calls.append([round(v) for v in box])
            return [] if len(calls) == 1 else ["16:33"]
        base = {"resolution": [1126, 2436], "classes": {}, "bands": {}}
        base.update(rules)
        with patch.object(snap_boxes, "_ocr_crop_texts", side_effect=fake_ocr):
            rep = snap_boxes.process_labels(self.images, self.labels, base, names, apply=True)
        out = [l.split() for l in (self.labels / "ts_top.txt").read_text().splitlines() if l.strip()]
        self.assertEqual([int(p[0]) for p in out], [14])
        self.assertGreaterEqual(len(calls), 2)

    def test_classify_clipped_green_bubble_as_text(self):
        from PIL import ImageDraw
        names = {2: "bubble_image", 20: "bubble_image_self",
                 0: "bubble_text", 1: "bubble_text_self"}
        rules = {"classify_clipped_bubble": {
            "enabled": True, "from": ["bubble_image", "bubble_image_self"],
            "y1_max": 266, "max_height": 90, "min_dark_frac": 0.004,
            "min_solid_frac": 0.45}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([431, 264, 959, 331], fill=(145, 230, 100))
        d.rectangle([480, 275, 900, 292], fill=(40, 40, 40))
        _, out = self._run(img, "clipbubble", [self._yline(20, 431, 264, 959, 331)],
                           rules, names)
        self.assertEqual([int(p[0]) for p in out], [1])

    def test_infer_system_notification_requires_gray_background(self):
        from PIL import ImageDraw
        base_rule = {
            "enabled": True, "center_x": 563, "center_tolerance": 12,
            "y_min": 290, "y_max": 2165, "x_min": 60, "x_max": 1066,
            "luma_min": 120, "luma_max": 215, "sat_max": 60,
            "min_line_height": 25, "max_line_height": 75, "min_line_px": 150,
            "max_dark_frac": 0.03, "bg_min": 226, "bg_max": 246,
            "group_gap": 50, "pad_x": 8, "pad_y": 6}
        names = {11: "system_notification"}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([330, 500, 796, 526], fill=(170, 170, 170))   # 灰行（命中旧逻辑）
        d.rectangle([330, 527, 796, 545], fill=(230, 170, 60))    # 彩色图片条
        # 不带门槛时能补出来
        _, out = self._run(img, "sys_colored_a", [], {
            "resolution": [1126, 2436], "classes": {},
            "infer_system_notification": dict(base_rule)}, names)
        self.assertEqual([int(p[0]) for p in out if p], [11])
        # 带背景/彩色门槛时跳过
        gated = dict(base_rule)
        gated.update({"min_bg_frac": 0.55, "max_colored_frac": 0.12})
        _, out2 = self._run(img, "sys_colored_b", [], {
            "resolution": [1126, 2436], "classes": {},
            "infer_system_notification": gated}, names)
        self.assertEqual([p for p in out2 if p], [])

    def test_truncated_system_notification_empty_ocr_dropped(self):
        from PIL import Image
        names = {11: "system_notification"}
        rules = {"content_boundary": {"enabled": True, "y_min": 264, "y_max": 2141},
                 "filter_truncated_timestamps": {
                     "enabled": True, "classes": ["timestamp", "system_notification"],
                     "min_height": 45, "boundary_tolerance": 3,
                     "system_keywords": ["撤回"]}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        _, out = self._run(img, "truncsys_empty",
                           [self._yline(11, 292, 2124, 765, 2141)], rules, names,
                           patches={"_ocr_crop_texts": []})
        self.assertEqual(out, [])


class RuleFixTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.images = root / "images"
        self.labels = root / "labels"
        self.images.mkdir()
        self.labels.mkdir()

    def _yline(self, cls, x1, y1, x2, y2, w=1126, h=2436):
        return f"{cls} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}"

    def _run(self, img, name, lines, rules, names, patch_ocr=None, apply=True):
        img.save(self.images / f"{name}.png")
        (self.labels / f"{name}.txt").write_text("\n".join(lines) + "\n")
        base = {"resolution": [1126, 2436], "classes": {}, "bands": {}}
        base.update(rules)
        if patch_ocr is not None:
            from unittest.mock import patch
            with patch.object(snap_boxes, "_ocr_crop_texts", return_value=patch_ocr):
                rep = snap_boxes.process_labels(self.images, self.labels, base, names, apply=apply)
        else:
            rep = snap_boxes.process_labels(self.images, self.labels, base, names, apply=apply)
        out = [l.split() for l in (self.labels / f"{name}.txt").read_text().splitlines()]
        return rep, out

    def test_filter_group_announcement_without_yellow_icon(self):
        from PIL import ImageDraw
        names = {19: "group_announcement"}
        rules = {"filter_group_announcement": {
            "enabled": True, "box": [17, 292, 1091, 432],
            "yellow_min_px": 300, "min_white_frac": 0.6}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        ImageDraw.Draw(img).rectangle([17, 292, 1091, 432], fill=(255, 255, 255))
        rep, out = self._run(img, "ga_bad",
                             [self._yline(19, 17, 292, 1091, 432)], rules, names)
        self.assertEqual([int(p[0]) for p in out], [])
        self.assertEqual(rep["boxes_dropped"], 1)
        # 有黄色喇叭图标时保留
        img2 = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img2)
        d.rectangle([17, 292, 1091, 432], fill=(255, 255, 255))
        d.rectangle([60, 330, 130, 400], fill=(255, 180, 0))
        rep2, out2 = self._run(img2, "ga_ok",
                               [self._yline(19, 17, 292, 1091, 432)], rules, names)
        self.assertEqual(len(out2), 1)
        self.assertEqual(int(out2[0][0]), 19)

    def test_classify_redpacket_replaces_overlapping_and_fixes_side(self):
        from PIL import ImageDraw
        names = {2: "bubble_image", 3: "bubble_video", 13: "name_label",
                 8: "redpacket", 26: "redpacket_self", 17: "avatar_self"}
        rules = {
            "classes": {"avatar_self": {"x1": 958, "x2": 1087, "height": 130}},
            "classify_redpacket": {
                "enabled": True, "orange_min_r": 200, "orange_min_g": 90,
                "orange_max_g": 205, "orange_max_b": 120, "min_orange_frac": 0.35,
                "min_width": 450, "min_height": 130, "min_area": 40000,
                "min_red_px": 500, "keywords": ["红包", "领取红包", "恭喜发财"],
                "replace_classes": ["bubble_video", "bubble_image_self", "name_label"],
                "replace_overlap": 0.5},
            "fix_card_sides": {"enabled": True, "classes": ["redpacket"], "min_y_overlap": 20},
        }
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([186, 537, 903, 795], fill=(250, 160, 70))   # 橙底红包卡片
        d.rectangle([240, 570, 330, 700], fill=(200, 40, 30))    # 红色信封图标
        d.rectangle([958, 540, 1087, 670], fill=(120, 170, 200)) # 自己的头像（右侧）
        lines = [self._yline(3, 186, 537, 903, 795),
                 self._yline(13, 198, 545, 900, 615),
                 self._yline(17, 958, 540, 1087, 670)]
        rep, out = self._run(img, "rp", lines, rules, names,
                             patch_ocr=["恭喜发财，大吉大利", "领取红包"])
        classes = [int(p[0]) for p in out]
        self.assertIn(26, classes)  # 右侧头像 → redpacket_self
        self.assertNotIn(3, classes)
        self.assertNotIn(13, classes)
        rp = [p for p in out if int(p[0]) == 26][0]
        xc, yc, w, h = map(float, rp[1:])
        self.assertAlmostEqual((xc - w / 2) * 1126, 186, delta=3)
        self.assertAlmostEqual((xc + w / 2) * 1126, 903, delta=3)

    def test_sticker_white_text_becomes_bubble_text(self):
        from PIL import ImageDraw
        names = {0: "bubble_text", 16: "sticker"}
        rules = {"classify_sticker_text": {
            "enabled": True, "from": ["sticker", "sticker_self"],
            "min_white_frac": 0.7, "max_colored_frac": 0.02,
            "min_dark_frac": 0.005, "max_dark_frac": 0.15}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([187, 354, 333, 485], fill=(255, 255, 255))
        d.rectangle([240, 400, 285, 440], fill=(20, 20, 20))
        rep, out = self._run(img, "txt", [self._yline(16, 187, 354, 333, 485)], rules, names)
        self.assertEqual([int(p[0]) for p in out], [0])
        # 彩色表情保持 sticker
        img2 = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d2 = ImageDraw.Draw(img2)
        d2.rectangle([187, 354, 333, 485], fill=(255, 255, 255))
        d2.rectangle([220, 380, 300, 460], fill=(240, 140, 30))
        rep2, out2 = self._run(img2, "emo", [self._yline(16, 187, 354, 333, 485)], rules, names)
        self.assertEqual([int(p[0]) for p in out2], [16])

    def test_validate_misclassified_rare_classes(self):
        from PIL import ImageDraw
        names = {0: "bubble_text", 1: "bubble_text_self", 9: "call_record",
                 10: "call_record_self", 3: "bubble_voice", 21: "bubble_voice_self",
                 33: "direct_link", 34: "direct_link_self",
                 39: "tencent_meeting_card", 40: "tencent_meeting_card_self"}
        rules = {"validate_classes": {
            "call_record": {"enabled": True, "from": ["call_record", "call_record_self"],
                            "keywords": ["通话", "时长", "取消", "拒绝"]},
            "voice": {"enabled": True, "from": ["bubble_voice", "bubble_voice_self"],
                      "min_cjk_chars": 2},
            "direct_link": {"enabled": True, "from": ["direct_link", "direct_link_self"],
                            "min_blue_px": 300},
            "tencent_meeting": {"enabled": True,
                                "from": ["tencent_meeting_card", "tencent_meeting_card_self"],
                                "keywords": ["腾讯会议", "meeting.tencent.com"]},
        }}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([190, 1000, 930, 1260], fill=(150, 220, 150))
        # 数字文本误判 call_record_self → bubble_text_self
        _, out = self._run(img, "cr_bad",
                           [self._yline(10, 190, 1000, 930, 1260)], rules, names,
                           patch_ocr=["3299559566031000166"])
        self.assertEqual([int(p[0]) for p in out], [1])
        # 有效通话记录保留
        _, out = self._run(img, "cr_ok",
                           [self._yline(10, 190, 1000, 930, 1260)], rules, names,
                           patch_ocr=["通话时长", "00:24"])
        self.assertEqual([int(p[0]) for p in out], [10])
        # 中文文字误判语音 → 文字气泡
        _, out = self._run(img, "voice_bad",
                           [self._yline(21, 190, 1000, 930, 1260)], rules, names,
                           patch_ocr=["再发", "谢谢"])
        self.assertEqual([int(p[0]) for p in out], [1])
        # 语音时长保留
        _, out = self._run(img, "voice_ok",
                           [self._yline(21, 190, 1000, 930, 1260)], rules, names,
                           patch_ocr=["20°"])
        self.assertEqual([int(p[0]) for p in out], [21])
        # 无蓝色链接像素的 direct_link_self → 文字气泡
        _, out = self._run(img, "dl_bad",
                           [self._yline(34, 190, 1000, 930, 1260)], rules, names)
        self.assertEqual([int(p[0]) for p in out], [1])
        # 有足够蓝色链接像素且 OCR 到 URL 的直链保留
        img_blue = img.copy(); ImageDraw.Draw(img_blue).rectangle([200, 1030, 900, 1100], fill=(90, 110, 170))
        _, out = self._run(img_blue, "dl_ok",
                           [self._yline(34, 190, 1000, 930, 1260)], rules, names,
                           patch_ocr=["https://example.com/path"])
        self.assertEqual([int(p[0]) for p in out], [34])
        # 蓝色像素足够但 OCR 只是数字（非链接）→ 文字气泡
        _, out = self._run(img_blue, "dl_digits",
                           [self._yline(34, 190, 1000, 930, 1260)], rules, names,
                           patch_ocr=["3299559566031000166"])
        self.assertEqual([int(p[0]) for p in out], [1])
        # 无腾讯会议关键词的长文本 → 文字气泡
        _, out = self._run(img, "tm_bad",
                           [self._yline(39, 190, 1000, 930, 1260)], rules, names,
                           patch_ocr=["一分钟快速学会吉他", "https://www.bilibili.com/video/BV1"])
        self.assertEqual([int(p[0]) for p in out], [0])
        _, out = self._run(img, "tm_ok",
                           [self._yline(39, 190, 1000, 930, 1260)], rules, names,
                           patch_ocr=["腾讯会议", "邀请你参加会议"])
        self.assertEqual([int(p[0]) for p in out], [39])

    def test_classify_card_meeting_requires_keyword(self):
        from PIL import ImageDraw
        names = {7: "card_share", 33: "direct_link", 0: "bubble_text",
                 39: "tencent_meeting_card"}
        rules = {"classify_card": {
            "enabled": True,
            "meeting": {"min_blue_px": 1000, "min_height": 500,
                        "to": "tencent_meeting_card",
                        "require_keywords": ["腾讯会议", "meeting.tencent.com"]},
            "link": {"template": str(ROOT / "layout_assets" / "link_icon_36.png"),
                     "min_ncc": 0.6, "region_left": 350, "region_bottom": 160},
            "file": {"templates": [str(ROOT / "layout_assets" / "file_icon_excel.png")],
                     "min_ncc": 0.55},
            "group_invite": {"templates": [str(ROOT / "layout_assets" / "group_invite_icon.png")],
                             "min_ncc": 0.55},
            "plain_text": {"max_colored_px": 100, "max_blue_px": 100,
                           "min_height": 400, "to": "bubble_text"}}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        ImageDraw.Draw(img).rectangle([190, 1357, 993, 2104], fill=(245, 245, 245))
        ImageDraw.Draw(img).rectangle([250, 1450, 920, 1500], fill=(90, 110, 170))
        line = [self._yline(7, 190, 1357, 993, 2104)]
        _, out = self._run(img, "tm_bad", line, rules, names,
                           patch_ocr=["一分钟学会吉他", "https://www.bilibili.com/video/BV1"])
        self.assertEqual([int(p[0]) for p in out], [33])
        _, out = self._run(img, "tm_ok", line, rules, names,
                           patch_ocr=["腾讯会议", "会议邀请"])
        self.assertEqual([int(p[0]) for p in out], [39])

    def test_classify_image_cards_file_and_link(self):
        from PIL import ImageDraw
        names = {2: "bubble_image", 20: "bubble_image_self",
                 37: "file_card", 38: "file_card_self",
                 44: "link_card_self", 43: "link_card"}
        rules = {
            "classify_card": {
                "enabled": False,
                "link": {"template": str(ROOT / "layout_assets" / "link_icon_36.png"),
                         "min_ncc": 0.6, "region_left": 350, "region_bottom": 160},
                "file": {"templates": [str(ROOT / "layout_assets" / "file_icon_excel.png"),
                                       str(ROOT / "layout_assets" / "file_icon_word.png")],
                         "min_ncc": 0.55},
                "group_invite": {"templates": [str(ROOT / "layout_assets" / "group_invite_icon.png")],
                                 "min_ncc": 0.55}},
            "classify_image_cards": {
                "enabled": True,
                "from": ["bubble_image", "bubble_image_self", "file_card", "file_card_self"]}}
        # xlsx 文件卡（模型标成 bubble_image）→ file_card
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([186, 1331, 904, 1601], fill=(255, 255, 255))
        tpl = Image.open(ROOT / "layout_assets" / "file_icon_excel.png").convert("RGB")
        img.paste(tpl, (740, 1360))
        _, out = self._run(img, "xlsx",
                           [self._yline(2, 186, 1331, 904, 1601)], rules, names)
        self.assertEqual([int(p[0]) for p in out], [37])
        # 文章链接卡被模型标成 file_card_self → link_card_self
        img2 = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d2 = ImageDraw.Draw(img2)
        d2.rectangle([213, 456, 923, 929], fill=(255, 255, 255))
        link = Image.open(ROOT / "layout_assets" / "link_icon_36.png").convert("RGB")
        img2.paste(link, (230, 860))
        _, out2 = self._run(img2, "link",
                            [self._yline(38, 213, 456, 923, 929)], rules, names)
        self.assertEqual([int(p[0]) for p in out2], [44])

    def test_screenshot_bubble_skips_top_clipped_small_bubble(self):
        from PIL import ImageDraw
        names = {0: "bubble_text", 2: "bubble_image"}
        rules = {"classify_screenshot_bubble": {
            "enabled": True, "from": ["bubble_text", "bubble_text_self"],
            "luma_threshold": 180, "min_components": 8,
            "max_glyph_height": 16, "expand_px": 30, "bg_tolerance": 12,
            "min_height": 90}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([190, 264, 646, 318], fill=(255, 255, 255))
        for col in range(12):
            x = 220 + col * 14
            d.rectangle([x, 264, x + 4, 269], fill=(60, 60, 60))  # 顶部被裁切，只剩 5px 高碎片
        _, out = self._run(img, "clipped_shot",
                           [self._yline(0, 190, 264, 646, 318)], rules, names)
        self.assertEqual([int(p[0]) for p in out], [0])

    def test_classify_card_group_invite_requires_keyword(self):
        from PIL import ImageDraw
        names = {7: "card_share", 25: "card_share_self", 42: "group_invite_card_self"}
        rules = {"classify_card": {
            "enabled": True,
            "group_invite": {
                "templates": [str(ROOT / "layout_assets" / "group_invite_icon.png")],
                "min_ncc": 0.5, "to": "group_invite_card",
                "require_keywords": ["邀请你加入群聊", "invited you to join",
                                     "Group Chat Invitation"]}}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([222, 1253, 930, 2102], fill=(255, 255, 255))
        tpl = Image.open(ROOT / "layout_assets" / "group_invite_icon.png").convert("RGB")
        img.paste(tpl, (700, 1800))
        line = [self._yline(25, 222, 1253, 930, 2102)]
        _, out = self._run(img, "gi_mp", line, rules, names,
                           patch_ocr=["多多买菜", "小程序"])
        self.assertEqual([int(p[0]) for p in out], [25])
        _, out2 = self._run(img, "gi_ok", line, rules, names,
                            patch_ocr=["邀请你加入群聊"])
        self.assertEqual([int(p[0]) for p in out2], [42])

    def test_map_location_link_card_requires_keyword(self):
        from PIL import ImageDraw
        names = {35: "map_location_self", 44: "link_card_self"}
        rules = {"classify_type": {"enabled": True,
            "map_location": {
                "from": ["link_card_self"], "keywords": ["高德地图", "腾讯地图"],
                "min_pin_px": 300, "pin_y_min": 264, "green_pin": False, "blue_pin": True,
                "blue_max_px": 6000, "blue_min_width": 20, "blue_max_width": 100,
                "blue_min_height": 30, "blue_max_height": 150,
                "blue_min_fill": 0.2, "blue_max_fill": 0.8, "blue_min_aspect": 1.15,
                "pin_requires_keyword": ["link_card", "link_card_self",
                                         "bubble_image", "bubble_image_self"]}}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([213, 774, 923, 1225], fill=(255, 255, 255))
        blue = (30, 100, 220)
        d.ellipse([300, 900, 350, 950], fill=blue)
        d.rectangle([320, 945, 330, 985], fill=blue)
        line = [self._yline(44, 213, 774, 923, 1225)]
        _, out = self._run(img, "map_link_no_kw", line, rules, names,
                           patch_ocr=["m.toutiao.com"])
        self.assertEqual([int(p[0]) for p in out], [44])
        _, out2 = self._run(img, "map_link_kw", line, rules, names,
                            patch_ocr=["腾讯地图"])
        self.assertEqual([int(p[0]) for p in out2], [35])

    def test_infer_system_notification_date_dot_and_clipped_top(self):
        from PIL import ImageDraw
        from unittest.mock import patch
        names = {11: "system_notification", 14: "timestamp"}
        rules = {"resolution": [1126, 2436], "classes": {}, "bands": {},
                 "infer_system_notification": {
                     "enabled": True, "center_x": 563, "center_tolerance": 12,
                     "y_min": 264, "y_max": 2165, "x_min": 60, "x_max": 1066,
                     "luma_min": 120, "luma_max": 215, "sat_max": 60,
                     "min_line_height": 25, "max_line_height": 75, "min_line_px": 150,
                     "max_dark_frac": 0.03, "bg_min": 226, "bg_max": 246,
                     "group_gap": 50, "pad_x": 8, "pad_y": 6}}
        # 日期里的时间分隔符被 OCR 读成点（08.08）仍应判时间戳
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        ImageDraw.Draw(img).rectangle([330, 1000, 796, 1040], fill=(170, 170, 170))
        img.save(self.images / "ts_dot.png")
        (self.labels / "ts_dot.txt").write_text("")
        with patch.object(snap_boxes, "_ocr_crop_texts",
                          return_value=["2025年11月14日08.08"]):
            snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        out = [l.split()[0] for l in (self.labels / "ts_dot.txt").read_text().splitlines()]
        self.assertEqual(out, ["14"])
        # 贴住顶部内容边界且 OCR 读不出的裁切灰字，不补成系统通知
        img2 = Image.new("RGB", (1126, 2436), (237, 237, 237))
        ImageDraw.Draw(img2).rectangle([430, 264, 700, 296], fill=(170, 170, 170))
        img2.save(self.images / "ts_clip.png")
        (self.labels / "ts_clip.txt").write_text("")
        with patch.object(snap_boxes, "_ocr_crop_texts", return_value=["生期—/20"]):
            snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        out2 = [l.split()[0] for l in (self.labels / "ts_clip.txt").read_text().splitlines()]
        self.assertEqual(out2, [])
        # 日期很长时放宽 OCR 窗口能读出完整时间
        img3 = Image.new("RGB", (1126, 2436), (237, 237, 237))
        ImageDraw.Draw(img3).rectangle([330, 1000, 796, 1040], fill=(170, 170, 170))
        img3.save(self.images / "ts_wide.png")
        (self.labels / "ts_wide.txt").write_text("")
        def fake_ocr(_img, box):
            return ["1", "5"] if (box[2] - box[0]) < 500 else ["2025年11月14日 08:08"]
        with patch.object(snap_boxes, "_ocr_crop_texts", side_effect=fake_ocr):
            snap_boxes.process_labels(self.images, self.labels, rules, names, apply=True)
        out3 = [l.split()[0] for l in (self.labels / "ts_wide.txt").read_text().splitlines()]
        self.assertEqual(out3, ["14"])

    def test_expand_system_notification_ignores_divider_and_clamps(self):
        from PIL import ImageDraw
        names = {11: "system_notification"}
        rules = {"expand_system_notification": {
            "enabled": True, "classes": ["system_notification"],
            "search_margin": 80, "pad_x": 8,
            "luma_min": 100, "luma_max": 225, "sat_max": 50}}
        img = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 456, 1126, 457], fill=(214, 214, 214))  # 全宽灰色分隔线
        _, out = self._run(img, "sys_line", [self._yline(11, 50, 456, 950, 600)], rules, names)
        self.assertEqual(len(out), 1)
        xc, w = float(out[0][1]), float(out[0][3])
        self.assertAlmostEqual((xc - w / 2) * 1126, 50.0, delta=1.0)
        self.assertAlmostEqual((xc + w / 2) * 1126, 950.0, delta=1.0)
        # 右侧附近有灰字时向右侧扩展，但不能越过屏幕右边界
        img2 = Image.new("RGB", (1126, 2436), (237, 237, 237))
        d2 = ImageDraw.Draw(img2)
        d2.rectangle([1100, 500, 1125, 560], fill=(160, 160, 160))
        _, out2 = self._run(img2, "sys_clamp", [self._yline(11, 900, 500, 1050, 560)], rules, names)
        self.assertEqual(len(out2), 1)
        xc2, w2 = float(out2[0][1]), float(out2[0][3])
        self.assertAlmostEqual((xc2 + w2 / 2) * 1126, 1126.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()
