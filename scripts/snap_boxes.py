#!/usr/bin/env python3
"""微信标注几何吸附（geometry snap）：按 layout_rules.yaml 吸附 YOLO 标签。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image
import yaml


def load_rules(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_class_names(dataset_yaml: Path) -> dict[int, str]:
    data = yaml.safe_load(Path(dataset_yaml).read_text(encoding="utf-8"))
    names = (data or {}).get("names") or {}
    return {int(k): str(v) for k, v in names.items()}


def _find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg"):
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def _parse_entries(lines, class_names, W, H, report):
    """把标签行解析为条目；畸形行保留原文。"""
    entries = []
    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            report["malformed_lines"] += 1
            entries.append({"raw": line, "malformed": True})
            continue
        try:
            cls_id = int(parts[0])
            xc, yc, w, h = (float(v) for v in parts[1:])
        except ValueError:
            report["malformed_lines"] += 1
            entries.append({"raw": line, "malformed": True})
            continue
        x1 = (xc - w / 2) * W
        y1 = (yc - h / 2) * H
        x2 = (xc + w / 2) * W
        y2 = (yc + h / 2) * H
        entries.append({
            "raw": line, "cls_id": cls_id, "name": class_names.get(cls_id),
            "box": [x1, y1, x2, y2],
        })
    return entries


def _y_overlap_ratio(a, b):
    overlap = min(a[3], b[3]) - max(a[1], b[1])
    if overlap <= 0:
        return 0.0
    min_h = min(a[3] - a[1], b[3] - b[1])
    return overlap / min_h if min_h > 0 else 0.0


def _text_right_edge(gray_img, y1, y2, x_min=190, x_max=1060):
    """按行带内文字像素求右边界（排除背景灰/白色气泡/头像区）。"""
    if gray_img is None:
        return None
    left = max(0, int(x_min))
    right = min(gray_img.width, int(x_max))
    top = max(0, int(y1))
    bottom = min(gray_img.height, int(y2))
    if right <= left or bottom <= top:
        return None
    crop = gray_img.crop((left, top, right, bottom)).point(lambda v: 255 if v < 210 else 0)
    bbox = crop.getbbox()
    if not bbox:
        return None
    return float(left + bbox[2])


def merge_row_boxes(entries, row_rules, image_name, report, gray_img=None) -> bool:
    """同行误检合并：如发送者昵称行被拆成多个 name_label / system_notification，合并为一个 name_label。"""
    if not row_rules:
        return False
    changed = False
    for rule in row_rules:
        target_name = rule.get("target")
        absorb_names = set(rule.get("absorb") or [])
        if not target_name or not absorb_names:
            continue
        min_ratio = float(rule.get("min_y_overlap", 0.5))
        member_names = absorb_names | {target_name}
        members = [e for e in entries if not e.get("malformed") and not e.get("merged")
                   and e.get("name") in member_names]
        clusters = []
        for entry in members:
            placed = False
            for cluster in clusters:
                if any(_y_overlap_ratio(entry["box"], other["box"]) >= min_ratio for other in cluster):
                    cluster.append(entry)
                    placed = True
                    break
            if not placed:
                clusters.append([entry])
        for cluster in clusters:
            if len(cluster) < 2:
                continue
            targets = [e for e in cluster if e.get("name") == target_name]
            if not targets:
                continue
            keeper = targets[0]
            boxes = [e["box"] for e in cluster]
            keeper["box"] = [
                min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes),
            ]
            if rule.get("fit_text_right"):
                right = _text_right_edge(gray_img, keeper["box"][1], keeper["box"][3])
                if right is not None and right > keeper["box"][2]:
                    keeper["box"][2] = right
            for entry in cluster:
                if entry is keeper:
                    continue
                ex1, ey1, ex2, ey2 = entry["box"]
                entry["merged"] = True
                report["boxes_merged"] += 1
                changed = True
                report["items"].append({
                    "image": image_name, "class": entry.get("name"),
                    "before": [ex1, ey1, ex2, ey2], "after": None,
                    "flag": False, "error": None, "band": None,
                    "dropped": True, "merged_into": target_name,
                })
    return changed


def infer_missing_name_labels(entries, rule, class_names, W, H, gray_img, image_name, report,
                               rgb_img=None) -> bool:
    """头像旁边有发送者名称文字但未检出 name_label 时，按文字像素自动补框。"""
    if not rule or not rule.get("enabled", True) or gray_img is None:
        return False
    name_id = next((cid for cid, nm in class_names.items() if nm == "name_label"), None)
    if name_id is None:
        return False
    avatars = [e for e in entries if not e.get("malformed") and not e.get("merged")
               and e.get("name") == "avatar_other"]
    name_labels = [e for e in entries if not e.get("malformed") and not e.get("merged")
                   and e.get("name") == "name_label"]
    msg_exclude = {"avatar_other", "avatar_self", "name_label", "timestamp", "title_bar",
                   "group_announcement", "notification_banner", "system_notification", "unread_badge",
                   "wecom_icon"}
    x1_default = float(rule.get("x1", 198))
    left = int(rule.get("x_min", 190))
    right = int(min(W, float(rule.get("x_max", 1060))))
    min_pixels = int(rule.get("min_text_pixels", 30))
    added = False
    for av in avatars:
        ax1, ay1, ax2, ay2 = av["box"]
        if any(nl["box"][3] >= ay1 - 40 and nl["box"][1] <= ay1 + 70 for nl in name_labels):
            continue
        msg_top = min(
            (e["box"][1] for e in entries
             if not e.get("malformed") and not e.get("merged")
             and e.get("name") not in msg_exclude
             and e["box"][0] < 400 and e["box"][3] > ay1 and e["box"][1] < ay1 + 120),
            default=None,
        )
        y0 = int(max(0, ay1 - 18))
        upper = ay1 + 50
        if msg_top is not None:
            upper = min(upper, msg_top - 2)
        y1 = int(min(H - 1, upper))
        if y1 <= y0 or right <= left:
            continue
        crop = gray_img.crop((left, y0, right, y1)).point(lambda v: 255 if v < 205 else 0)
        if rgb_img is not None:
            # 排除右侧绿色提醒胶囊等彩色文字像素，只保留昵称的灰/橙色文字
            try:
                import numpy as _np
                _rc = _np.asarray(rgb_img.crop((left, y0, right, y1))).astype(int)
                _m = _np.asarray(crop).copy()
                _gdom = ((_rc[:, :, 1] - _rc[:, :, 0] > 25)
                         & (_rc[:, :, 1] - _rc[:, :, 2] > 15))
                _bd = ((_rc[:, :, 2] - _rc[:, :, 0] > 25)
                       & (_rc[:, :, 2] - _rc[:, :, 1] > 10))
                _m[_gdom | _bd] = 0
                from PIL import Image as _Image
                crop = _Image.fromarray(_m)
            except Exception:
                pass
        bbox = crop.getbbox()
        if bbox is None:
            continue
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        if tw < 20 or th < 12 or crop.histogram()[255] < min_pixels:
            continue
        tx2 = left + bbox[2]
        ty1 = y0 + bbox[1]
        ty2 = y0 + bbox[3]
        box = [
            x1_default,
            max(0.0, ty1 - float(rule.get("pad_top", 10))),
            min(float(W), tx2 + float(rule.get("pad_right", 3))),
            min(float(H), ty2 + float(rule.get("pad_bottom", 13))),
        ]
        entry = {"cls_id": name_id, "name": "name_label", "box": box, "raw": "", "inferred": True}
        entries.append(entry)
        name_labels.append(entry)
        report["boxes_inferred"] = report.get("boxes_inferred", 0) + 1
        added = True
    return added


def _template_max(region, tpl):
    """模板匹配最大归一化相关值；区域过小返回 None。"""
    import numpy as np
    if region is None or region.size == 0:
        return None
    if region.shape[0] < tpl.shape[0] or region.shape[1] < tpl.shape[1]:
        return None
    try:
        import cv2
        res = cv2.matchTemplate(region.astype(np.float32), tpl.astype(np.float32),
                                cv2.TM_CCOEFF_NORMED)
        value = float(np.nanmax(res))
        return value if np.isfinite(value) else None
    except Exception:
        from numpy.lib.stride_tricks import sliding_window_view
        tz = tpl - tpl.mean()
        tn = float(np.sqrt((tz ** 2).sum()))
        if tn < 1e-6:
            return None
        win = sliding_window_view(region.astype(np.float32), tpl.shape)
        wz = win - win.mean(axis=(2, 3), keepdims=True)
        num = (wz * tz).sum(axis=(2, 3))
        den = np.sqrt((wz ** 2).sum(axis=(2, 3))) * tn
        ncc = np.where(den > 1e-6, num / np.where(den > 1e-6, den, 1.0), -1.0)
        return float(ncc.max())


def _box_overlap_area(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def infer_system_notifications(entries, rule, class_names, rgb_img, report, image_name="") -> bool:
    """按像素自动补检居中灰色系统提示；清除只含灰字的误标 bubble_text。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    sys_id = next((cid for cid, nm in class_names.items() if nm == "system_notification"), None)
    if sys_id is None:
        return False
    arr = np.asarray(rgb_img).astype(int)
    H, W = arr.shape[0], arr.shape[1]
    y0g = int(rule.get("y_min", 290)); y1g = int(rule.get("y_max", 2165))
    x0g = int(rule.get("x_min", 60)); x1g = int(rule.get("x_max", 1066))
    sub = arr[y0g:y1g, x0g:x1g]
    luma = sub.mean(axis=2)
    sat = sub.max(axis=2) - sub.min(axis=2)
    mask = ((luma >= float(rule.get("luma_min", 120))) & (luma <= float(rule.get("luma_max", 215)))
            & (sat <= float(rule.get("sat_max", 60))))
    rows = mask.sum(axis=1)
    ys = np.where(rows >= 2)[0]
    if len(ys) == 0:
        return False
    runs = []
    start = prev = ys[0]
    for y in ys[1:]:
        if y - prev > 4:
            runs.append((start, prev)); start = y
        prev = y
    runs.append((start, prev))
    center_x = float(rule.get("center_x", W / 2.0))
    center_tol = float(rule.get("center_tolerance", 12))
    min_h = int(rule.get("min_line_height", 25)); max_h = int(rule.get("max_line_height", 75))
    min_px = int(rule.get("min_line_px", 150))
    max_dark = float(rule.get("max_dark_frac", 0.03))
    bg_min = float(rule.get("bg_min", 226)); bg_max = float(rule.get("bg_max", 246))
    lines = []
    for a, b in runs:
        h = b - a + 1
        if h < min_h or h > max_h:
            continue
        lm = mask[a:b + 1]
        if int(lm.sum()) < min_px:
            continue
        xs = np.where(lm.any(axis=0))[0] + x0g
        x1, x2 = int(xs.min()), int(xs.max())
        if abs((x1 + x2) / 2.0 - center_x) > center_tol:
            continue
        yy1, yy2 = a + y0g, b + y0g
        reg = arr[yy1:yy2 + 1, x1:x2 + 1]
        if float((reg.mean(axis=2) < 100).mean()) > max_dark:
            continue
        rowband = arr[yy1:yy2 + 1, x0g:x1g]
        bright = rowband[rowband.mean(axis=2) > 215]
        bgmed = float(np.median(bright.mean(axis=1))) if len(bright) else 0.0
        if not (bg_min <= bgmed <= bg_max):
            continue
        lines.append((yy1, yy2, x1, x2))
    if not lines:
        return False
    gap = int(rule.get("group_gap", 50))
    blocks = []
    for ln in lines:
        if blocks and ln[0] - blocks[-1][-1][1] <= gap:
            blocks[-1].append(ln)
        else:
            blocks.append([ln])
    pad_x = float(rule.get("pad_x", 8)); pad_y = float(rule.get("pad_y", 6))
    existing_sys = [e for e in entries if not e.get("malformed") and not e.get("merged")
                    and e.get("name") == "system_notification"]
    existing_ts = [e for e in entries if not e.get("malformed") and not e.get("merged")
                   and e.get("name") == "timestamp"]
    added_blocks = []
    import re as _re
    ts_pattern = _re.compile(
        r"(?:\d{1,4}\s*年\s*)?\d{1,2}\s*月\s*\d{1,2}\s*日|"
        r"\d{1,2}\s*[:：.]\s*\d{1,4}(?!\d)|昨天|星期[一二三四五六日天]|上午|下午|晚上")
    ts_id = next((cid for cid, nm in class_names.items() if nm == "timestamp"), None)
    ts_added = False
    top_lim = float(rule.get("y_min", 290))
    clipped_margin = float(rule.get("skip_top_clipped_margin", 2))
    wide_half = float(rule.get("wide_half_width", 320))
    for block in blocks:
        x1 = min(l[2] for l in block); x2 = max(l[3] for l in block)
        y1 = block[0][0]; y2 = block[-1][1]
        top_clipped = y1 <= top_lim + clipped_margin
        # 居中灰字若是日期/时间，不能补成系统通知：已有 timestamp 保留，没有则补 timestamp
        probe = [float(max(0.0, x1 - 8)), float(max(0.0, y1 - 6)),
                 float(min(float(W), x2 + 8)), float(min(float(H), y2 + 6))]
        texts = _ocr_crop_texts(rgb_img, probe)
        joined = "".join(texts) if texts else ""
        if not (joined and ts_pattern.search(joined)):
            # 窄时间戳（如 15:44 / 16:33）贴合框 OCR 常读不出或只读出数字片段，放宽范围再试
            cjk = sum(1 for ch in joined if "\u4e00" <= ch <= "\u9fff")
            if not joined or cjk == 0:
                wide = [max(0.0, center_x - wide_half), max(0.0, y1 - 6.0),
                        min(float(W), center_x + wide_half), min(float(H), y2 + 40.0)]
                wtexts = _ocr_crop_texts(rgb_img, wide)
                wjoined = "".join(wtexts) if wtexts else ""
                if wjoined and ts_pattern.search(wjoined):
                    joined = wjoined
        if joined and ts_pattern.search(joined):
            overlapping = [t for t in existing_ts
                           if not t.get("merged")
                           and _box_overlap_area((x1, y1, x2, y2), t["box"]) > 0]
            # 已存在且居中的 timestamp：保留不动
            if any(abs((t["box"][0] + t["box"][2]) / 2.0 - center_x) <= center_tol
                   for t in overlapping):
                continue
            # 偏心的误标 timestamp 先移除，再补居中的 timestamp
            for t in overlapping:
                t["merged"] = True
                report["boxes_dropped"] += 1
                report["items"].append({
                    "image": image_name, "class": "timestamp",
                    "before": [float(v) for v in t["box"]], "after": None,
                    "flag": False, "error": None, "band": None,
                    "dropped": True, "reason": "replaced_by_timestamp",
                })
            if ts_id is not None:
                entries.append({"cls_id": ts_id, "name": "timestamp", "box": probe,
                                "raw": "", "inferred": True})
                report["boxes_inferred"] += 1
                ts_added = True
            continue
        if top_clipped:
            # 贴在顶部内容边界、OCR 又读不出的灰字多为被标题栏裁切的残片，不补系统提示
            continue
        if len(block) == 1:
            # 单行且与已被判定为“居中时间戳”的框重叠 → 跳过；偏心的误标 timestamp 不阻止系统提示
            if any(_box_overlap_area((x1, y1, x2, y2), t["box"]) > 0
                   and abs((t["box"][0] + t["box"][2]) / 2.0 - center_x) <= center_tol
                   for t in existing_ts):
                continue
        if any(_box_overlap_area((x1, y1, x2, y2), e["box"]) /
               max(1.0, _box_area((x1, y1, x2, y2))) >= 0.3 for e in existing_sys):
            continue
        skip_cls = set(rule.get("skip_overlap_classes") or [])
        if skip_cls:
            blk_box = [x1, y1, x2, y2]
            blk_area = max(1.0, _box_area(blk_box))
            skip = False
            for e in entries:
                if e.get("malformed") or e.get("merged") or e.get("inferred_system"):
                    continue
                if e.get("name") not in skip_cls:
                    continue
                inter = _box_overlap_area(blk_box, e["box"])
                if inter / min(blk_area, max(1.0, _box_area(e["box"]))) >= float(rule.get("skip_overlap_ratio", 0.15)):
                    skip = True
                    break
            if skip:
                continue
        box = [max(0.0, x1 - pad_x), max(0.0, y1 - pad_y),
               min(float(W), x2 + pad_x), min(float(H), y2 + pad_y)]
        if rule.get("min_bg_frac") is not None or rule.get("max_colored_frac") is not None:
            # 裁掉越界部分后统计候选框内背景/彩色占比
            bx1, by1 = max(0, int(round(box[0]))), max(0, int(round(box[1])))
            bx2, by2 = min(W, int(round(box[2]))), min(H, int(round(box[3])))
            reg = arr[by1:by2, bx1:bx2] if bx2 > bx1 and by2 > by1 else None
            if reg is None:
                continue
            sat = reg.max(axis=2) - reg.min(axis=2)
            lum = reg.mean(axis=2)
            bg_frac = float(((lum >= 225) & (sat <= 15)).mean())
            col_frac = float((sat > 40).mean())
            if rule.get("min_bg_frac") is not None and bg_frac < float(rule["min_bg_frac"]):
                continue
            if rule.get("max_colored_frac") is not None and col_frac > float(rule["max_colored_frac"]):
                continue
        entry = {"cls_id": sys_id, "name": "system_notification", "box": box,
                 "raw": "", "inferred_system": True}
        entries.append(entry)
        report["boxes_system_inferred"] += 1
        added_blocks.append((x1, y1, x2, y2))
        # 多行块若吞掉了误标 timestamp（片段），移除该 timestamp
        for t in existing_ts:
            if t.get("merged"):
                continue
            area = max(1.0, _box_area(t["box"]))
            if _box_overlap_area((x1, y1, x2, y2), t["box"]) / area >= 0.5:
                t["merged"] = True
                report["boxes_dropped"] += 1
                report["items"].append({
                    "image": image_name, "class": "timestamp",
                    "before": [float(v) for v in t["box"]], "after": None,
                    "flag": False, "error": None, "band": None,
                    "dropped": True, "reason": "replaced_by_system_notification",
                })
    # 清理只含居中灰字的误标 bubble_text / bubble_quote（例如 0015 的 [190,828,1071,1158]、
    # 0053 的「拍了拍」被误判为引用气泡）：这类框内没有白底气泡，属于系统通知
    for e in entries:
        if e.get("malformed") or e.get("merged") or e.get("inferred"):
            continue
        if e.get("name") not in ("bubble_text", "bubble_text_self", "bubble_quote",
                                 "bubble_quote_self", "name_label"):
            continue
        bx = e["box"]
        if not any(_box_overlap_area(bx, blk) > 0 for blk in added_blocks):
            continue
        ix1 = max(0, int(round(bx[0]))); iy1 = max(0, int(round(bx[1])))
        ix2 = min(W, int(round(bx[2]))); iy2 = min(H, int(round(bx[3])))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        region = arr[iy1:iy2, ix1:ix2]
        dark_frac = float((region.mean(axis=2) < 100).mean())
        if dark_frac <= 0.01:
            e["merged"] = True
            report["boxes_dropped"] += 1
            report["items"].append({
                "image": image_name, "class": e.get("name"),
                "before": [float(v) for v in bx], "after": None,
                "flag": False, "error": None, "band": None,
                "dropped": True, "reason": "replaced_by_system_notification",
            })
    return bool(added_blocks) or ts_added


def _reclassify_entry(entry, target, name_to_id, report) -> bool:
    new_id = name_to_id.get(target)
    if new_id is None:
        return False
    entry["cls_id"] = new_id
    entry["name"] = target
    entry["reclassified"] = True
    report["boxes_reclassified"] += 1
    return True


def filter_group_announcements(entries, rule, class_names, rgb_img, report, image_name="") -> bool:
    """群公告条必须有黄色喇叭与白底；没有图标的 group_announcement 误检直接丢弃。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    box = rule.get("box") or [17, 292, 1091, 432]
    bx1, by1, bx2, by2 = [int(round(float(v))) for v in box]
    bx1 = max(0, bx1); by1 = max(0, by1); bx2 = min(arr.shape[1], bx2); by2 = min(arr.shape[0], by2)
    if bx2 <= bx1 or by2 <= by1:
        return False
    reg = arr[by1:by2, bx1:bx2]
    r, g, b = reg[:, :, 0], reg[:, :, 1], reg[:, :, 2]
    yellow = int(((r > 200) & (g > 120) & (b < 80)).sum())
    white_frac = float((reg.min(axis=2) > 240).mean())
    if yellow >= int(rule.get("yellow_min_px", 300)) and white_frac >= float(rule.get("min_white_frac", 0.6)):
        return False
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged"):
            continue
        if entry.get("name") != "group_announcement":
            continue
        entry["merged"] = True
        report["boxes_dropped"] += 1
        report["items"].append({
            "image": image_name, "class": "group_announcement",
            "before": [float(v) for v in entry["box"]], "after": None,
            "flag": False, "error": None, "band": None,
            "dropped": True, "reason": "group_announcement_no_icon",
        })
        changed = True
    return changed


def classify_redpackets(entries, rule, class_names, rgb_img, report) -> bool:
    """橙底红包卡片识别：定位橙色连通区域，用 OCR 关键词/红色信封像素确认后补 redpacket。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
        import cv2
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    H, W = arr.shape[:2]
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    orange = ((r > int(rule.get("orange_min_r", 200)))
              & (g > int(rule.get("orange_min_g", 90)))
              & (g < int(rule.get("orange_max_g", 205)))
              & (b < int(rule.get("orange_max_b", 120)))).astype(np.uint8)
    # 只在内容区找橙色卡片，避开标题栏/输入栏
    orange[:264] = 0
    orange[2141:] = 0
    orange[:, :60] = 0
    orange[:, 1060:] = 0
    if int(orange.sum()) == 0:
        return False
    kernel = np.ones((9, 9), np.uint8)
    dilated = cv2.dilate(orange, kernel, iterations=1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dilated, 8)
    name_to_id = {v: k for k, v in class_names.items()}
    target = rule.get("to", "redpacket")
    if target not in name_to_id:
        return False
    replaceables = set(rule.get("replace_classes") or [])
    min_w = float(rule.get("min_width", 450)); min_h = float(rule.get("min_height", 130))
    min_area = float(rule.get("min_area", 40000))
    min_ofrac = float(rule.get("min_orange_frac", 0.35))
    min_red = int(rule.get("min_red_px", 500))
    keywords = [str(k).replace(" ", "") for k in (rule.get("keywords") or [])]
    replace_ov = float(rule.get("replace_overlap", 0.5))
    cards: list[tuple[int, int, int, int]] = []
    for i in range(1, n):
        x, y, w, h, _ = (int(v) for v in stats[i])
        if w < min_w or h < min_h or w * h < min_area:
            continue
        comp = (labels == i) & (orange > 0)
        ys, xs = np.where(comp)
        if len(xs) == 0:
            continue
        bx1, bx2 = int(xs.min()), int(xs.max()) + 1
        by1, by2 = int(ys.min()), int(ys.max()) + 1
        if (bx2 - bx1) < min_w or (by2 - by1) < min_h:
            continue
        sub_orange = orange[by1:by2, bx1:bx2]
        ofrac = float(sub_orange.mean())
        if ofrac < min_ofrac:
            continue
        red_px = int(((r[by1:by2, bx1:bx2] > 170) & (g[by1:by2, bx1:bx2] < 110)
                      & (b[by1:by2, bx1:bx2] < 100)).sum())
        texts = _ocr_crop_texts(rgb_img, [bx1, by1, bx2, by2]) or []
        joined = "".join(texts).replace(" ", "")
        has_keyword = any(k and k in joined for k in keywords)
        if not (has_keyword or red_px >= min_red):
            continue
        cards.append((bx1, by1, bx2, by2))
    if not cards:
        return False
    changed = False
    for card in cards:
        bobox = [float(card[0]), float(card[1]), float(card[2]), float(card[3])]
        if any(not e.get("merged") and e.get("name") in ("redpacket", "redpacket_self")
               and _overlap_ratio(e["box"], bobox) >= 0.6 for e in entries):
            continue
        for entry in entries:
            if entry.get("malformed") or entry.get("merged"):
                continue
            if entry.get("name") not in replaceables:
                continue
            area = max(1.0, _box_area(entry["box"]))
            if _box_overlap_area(entry["box"], bobox) / area >= replace_ov:
                entry["merged"] = True
                report["boxes_dropped"] += 1
                report["items"].append({
                    "image": "", "class": entry.get("name"),
                    "before": [float(v) for v in entry["box"]], "after": None,
                    "flag": False, "error": None, "band": None,
                    "dropped": True, "reason": "replaced_by_redpacket",
                })
                changed = True
        entries.append({
            "cls_id": name_to_id[target], "name": target, "box": bobox,
            "raw": "", "inferred": True,
        })
        report["boxes_inferred"] += 1
        changed = True
    return changed


def classify_call_record_bubbles(entries, rule, class_names, rgb_img, report) -> bool:
    """普通文字气泡里出现“已取消/通话时长…”等短通话记录 → call_record(_self)。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    from_names = set(rule.get("from") or [])
    keywords = [str(k) for k in (rule.get("keywords") or [])]
    min_h = float(rule.get("min_height", 110)); max_h = float(rule.get("max_height", 160))
    name_to_id = {v: k for k, v in class_names.items()}
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged"):
            continue
        name = entry.get("name")
        if name not in from_names:
            continue
        x1, y1, x2, y2 = entry["box"]
        h = y2 - y1
        if h < min_h or h > max_h:
            continue
        texts = _ocr_crop_texts(rgb_img, entry["box"])
        if not texts:
            continue
        joined = "".join(texts).replace(" ", "")
        if not any(k in joined for k in keywords):
            continue
        target = "call_record_self" if str(name).endswith("_self") else "call_record"
        if _reclassify_entry(entry, target, name_to_id, report):
            changed = True
    return changed


def validate_misclassified(entries, rule, class_names, rgb_img, report) -> bool:
    """回退模型直接误判的稀有类：通话记录/语音/直链/腾讯会议缺少对应视觉或 OCR 证据。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    name_to_id = {v: k for k, v in class_names.items()}
    changed = False

    def _target_for(name: str) -> str:
        return "bubble_text_self" if str(name).endswith("_self") else "bubble_text"

    def _apply(section, predicate):
        nonlocal changed
        if not section or not section.get("enabled", True):
            return
        from_names = set(section.get("from") or [])
        if not from_names:
            return
        for entry in entries:
            if entry.get("malformed") or entry.get("merged"):
                continue
            name = entry.get("name")
            if name not in from_names:
                continue
            if predicate(entry, section, name):
                if _reclassify_entry(entry, _target_for(name), name_to_id, report):
                    changed = True

    # 通话记录：必须有“通话时长/对方已取消/已拒绝”等 OCR 关键词
    call_cfg = rule.get("call_record") or {}
    call_kw = [str(k).replace(" ", "") for k in (call_cfg.get("keywords") or [])]

    def _bad_call(entry, section, name):
        texts = _ocr_crop_texts(rgb_img, entry["box"])
        if not texts:
            return False
        joined = "".join(texts).replace(" ", "")
        return not any(k and k in joined for k in call_kw)
    _apply(call_cfg, _bad_call)

    # 语音气泡：OCR 出成段中文文字说明其实是文字气泡
    voice_cfg = rule.get("voice") or {}
    min_cjk = int(voice_cfg.get("min_cjk_chars", 2))

    def _bad_voice(entry, section, name):
        texts = _ocr_crop_texts(rgb_img, entry["box"])
        if not texts:
            return False
        joined = "".join(texts)
        cjk = sum(1 for ch in joined if "\u4e00" <= ch <= "\u9fff")
        return cjk >= min_cjk
    _apply(voice_cfg, _bad_voice)

    # 直链：框内蓝色链接像素不足
    direct_cfg = rule.get("direct_link") or {}
    min_blue = int(direct_cfg.get("min_blue_px", 300))

    def _bad_direct(entry, section, name):
        import re
        x1, y1, x2, y2 = entry["box"]
        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(arr.shape[1], int(round(x2))), min(arr.shape[0], int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            return True
        sub = arr[iy1:iy2, ix1:ix2]
        rr, gg, bb = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
        blue = ((bb - rr > 25) & (bb - rr < 90) & (bb - gg > 12) & (bb - gg < 65)
                & (bb > 100) & (rr < 140))
        if int(blue.sum()) < min_blue:
            return True
        texts = _ocr_crop_texts(rgb_img, entry["box"])
        if not texts:
            return False
        joined = "".join(texts)
        if re.search(r"(?i)(https?://|www\.|[a-z0-9-]+\.(com|cn|net|org|io|me|top|tv|cc)\b)", joined):
            return False
        return True
    _apply(direct_cfg, _bad_direct)

    # 腾讯会议卡片：OCR 无“腾讯会议/meeting.tencent.com”关键词
    meeting_cfg = rule.get("tencent_meeting") or {}
    meeting_kw = [str(k).replace(" ", "") for k in (meeting_cfg.get("keywords") or [])]

    def _bad_meeting(entry, section, name):
        texts = _ocr_crop_texts(rgb_img, entry["box"])
        if not texts:
            return False
        joined = "".join(texts).replace(" ", "")
        return not any(k and k in joined for k in meeting_kw)
    _apply(meeting_cfg, _bad_meeting)
    return changed


def classify_sticker_texts(entries, rule, class_names, rgb_img, report) -> bool:
    """白色文字气泡被模型误判成 sticker：白底 + 深色文字像素 + 几乎无彩色 → bubble_text(_self)。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    from_names = set(rule.get("from") or [])
    name_to_id = {v: k for k, v in class_names.items()}
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged") or entry.get("reclassified"):
            continue
        name = entry.get("name")
        if name not in from_names:
            continue
        x1, y1, x2, y2 = entry["box"]
        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(arr.shape[1], int(round(x2))), min(arr.shape[0], int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        sub = arr[iy1:iy2, ix1:ix2]
        luma = sub.mean(axis=2)
        sat = sub.max(axis=2) - sub.min(axis=2)
        white_frac = float((sub.min(axis=2) > 225).mean())
        colored_frac = float((sat > 40).mean())
        dark_frac = float((luma < 120).mean())
        if white_frac < float(rule.get("min_white_frac", 0.7)):
            continue
        if colored_frac > float(rule.get("max_colored_frac", 0.02)):
            continue
        if not (float(rule.get("min_dark_frac", 0.005)) <= dark_frac <= float(rule.get("max_dark_frac", 0.15))):
            continue
        target = "bubble_text_self" if str(name).endswith("_self") else "bubble_text"
        if _reclassify_entry(entry, target, name_to_id, report):
            changed = True
    return changed


def classify_card_like_images(entries, rule, class_names, rgb_img, report, templates) -> bool:
    """bubble_image/file_card 等卡片外观按模板改判 link_card / file_card / group_invite_card。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    gray = np.asarray(rgb_img.convert("L")).astype(np.float32)
    name_to_id = {v: k for k, v in class_names.items()}
    from_names = set(rule.get("from") or [])
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged") or entry.get("reclassified"):
            continue
        name = entry.get("name")
        if name not in from_names:
            continue
        x1, y1, x2, y2 = entry["box"]
        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(arr.shape[1], int(round(x2))), min(arr.shape[0], int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        sub = arr[iy1:iy2, ix1:ix2]
        sg = gray[iy1:iy2, ix1:ix2]
        if rule.get("min_white_frac") is not None:
            sat = sub.max(axis=2) - sub.min(axis=2)
            luma = sub.mean(axis=2)
            wf = float(((luma >= float(rule.get("white_luma", 228)))
                        & (sat <= float(rule.get("white_max_sat", 20)))).mean())
            if wf < float(rule["min_white_frac"]):
                continue
        target = None
        # 链接卡片：左下角链接图标（优先于文件模板，文章卡片常被误判为 file_card）
        if templates.get("link"):
            rx1 = ix1 + 5; rx2 = min(ix2, ix1 + 350)
            ry1 = max(iy1, iy2 - 160); ry2 = iy2 - 5
            if rx2 > rx1 and ry2 > ry1:
                score = _template_max(gray[ry1:ry2, rx1:rx2], templates["link"][0])
                if score is not None and score >= 0.6:
                    target = "link_card"
        if target is None and templates.get("file"):
            best = max((v for v in (_template_max(sg, t) for t in templates["file"]) if v is not None),
                       default=None)
            if best is not None and best >= 0.55:
                target = "file_card"
        if target is None:
            continue
        target_name = target + ("_self" if str(name).endswith("_self") else "")
        if target_name == name:
            continue
        if _reclassify_entry(entry, target_name, name_to_id, report):
            changed = True
    return changed


def classify_miniprogram_cards(entries, rule, class_names, rgb_img, report) -> bool:
    """小程序分享卡片：底部白色页脚 + OCR “小程序” + 有彩色内容 → card_share(_self)。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    name_to_id = {v: k for k, v in class_names.items()}
    from_names = set(rule.get("from") or [])
    suffix = str(rule.get("token_suffix", "小程序"))
    min_w = float(rule.get("min_width", 400))
    min_h = float(rule.get("min_height", 250))
    min_bottom = float(rule.get("min_bottom_white_frac", 0.35))
    min_colored = float(rule.get("min_colored_frac", 0.08))
    target = str(rule.get("to", "card_share"))
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged"):
            continue
        name = entry.get("name")
        if name not in from_names:
            continue
        x1, y1, x2, y2 = entry["box"]
        if x2 - x1 < min_w or y2 - y1 < min_h:
            continue
        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(arr.shape[1], int(round(x2))), min(arr.shape[0], int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        texts = _ocr_crop_texts(rgb_img, entry["box"]) or []
        if not any(str(t).strip().rstrip("，,。.").endswith(suffix) for t in texts):
            continue
        sub = arr[iy1:iy2, ix1:ix2]
        h = sub.shape[0]
        bottom = sub[int(h * 0.8):]
        white = ((bottom.min(axis=2) >= 245)
                 & ((bottom.max(axis=2) - bottom.min(axis=2)) <= 15))
        if float(white.mean()) < min_bottom:
            continue
        sat = sub.max(axis=2) - sub.min(axis=2)
        if float((sat > 35).mean()) < min_colored:
            continue
        target_name = target + ("_self" if str(name).endswith("_self") else "")
        if target_name == name:
            continue
        if _reclassify_entry(entry, target_name, name_to_id, report):
            changed = True
    return changed


def classify_namecards(entries, rule, class_names, rgb_img, report) -> bool:
    """客服/个人名片卡片被误判成 sticker/bubble_image 时按 OCR 关键词改为 card_share(_self)。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    from_names = set(rule.get("from") or [])
    keywords = [str(k) for k in (rule.get("keywords") or [])]
    name_to_id = {v: k for k, v in class_names.items()}
    min_white = float(rule.get("min_white_frac", 0.5))
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged"):
            continue
        name = entry.get("name")
        if name not in from_names or name.startswith("card_share"):
            continue
        texts = _ocr_crop_texts(rgb_img, entry["box"])
        if not texts:
            continue
        joined = "".join(texts)
        if not any(k in joined for k in keywords):
            continue
        x1, y1, x2, y2 = entry["box"]
        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(arr.shape[1], int(round(x2))), min(arr.shape[0], int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        sub = arr[iy1:iy2, ix1:ix2]
        white_frac = float((sub.min(axis=2) > 225).mean())
        if white_frac < min_white:
            continue
        target = "card_share_self" if str(name).endswith("_self") else "card_share"
        if _reclassify_entry(entry, target, name_to_id, report):
            changed = True
    return changed


def _ocr_full_items(rgb_img):
    """全图 OCR，返回 [{"text", "box": [x1,y1,x2,y2]}]；引擎不可用失败返回 None。"""
    global _OCR_ENGINE
    try:
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        return None
    try:
        if _OCR_ENGINE is None:
            _OCR_ENGINE = RapidOCR()
        result, _ = _OCR_ENGINE(np.asarray(rgb_img))
        out = []
        for item in (result or []):
            pts = item[0]
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            out.append({"text": str(item[1]),
                        "box": [min(xs), min(ys), max(xs), max(ys)]})
        return out
    except Exception:
        return None


def infer_group_invite_cards(entries, rule, class_names, rgb_img, report) -> bool:
    """全图 OCR 到“邀请你加入群聊”后，按白色卡片像素框补 group_invite_card。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    name_to_id = {v: k for k, v in class_names.items()}
    target_id = name_to_id.get("group_invite_card")
    if target_id is None:
        return False
    items = _ocr_full_items(rgb_img)
    if not items:
        return False
    arr = np.asarray(rgb_img).astype(int)
    H, W = arr.shape[:2]
    keywords = [str(k) for k in (rule.get("keywords") or [])]
    white_th = int(rule.get("white_threshold", 245))
    y_min_b = int(rule.get("y_min", 264)); y_max_b = int(rule.get("y_max", 2141))
    x_min_b = int(rule.get("x_min", 150)); x_max_b = min(W, int(rule.get("x_max", 1000)))
    min_w = float(rule.get("min_width", 450)); min_h = float(rule.get("min_height", 140))
    row_min = int(rule.get("row_white_min", 150))
    existing = [e["box"] for e in entries
                if not e.get("malformed") and not e.get("merged")
                and e.get("name") in ("group_invite_card", "group_invite_card_self")]
    changed = False
    for item in items:
        if not any(k in item["text"] for k in keywords):
            continue
        tx1, ty1, tx2, ty2 = item["box"]
        cy = (ty1 + ty2) / 2.0
        cx = (tx1 + tx2) / 2.0
        if any(o[0] <= cx <= o[2] and o[1] <= cy <= o[3] for o in existing):
            continue
        y_lo = max(y_min_b, int(ty1 - 220))
        y_hi = min(y_max_b, int(ty1 + 360))
        if y_hi <= y_lo:
            continue
        sub = arr[y_lo:y_hi, x_min_b:x_max_b]
        white = (sub.min(axis=2) >= white_th)
        row_counts = white.sum(axis=1)
        rows = np.where(row_counts >= row_min)[0]
        if len(rows) == 0:
            continue
        runs = []
        start = prev = int(rows[0])
        for r in rows[1:]:
            r = int(r)
            if r - prev > 6:
                runs.append((start, prev)); start = r
            prev = r
        runs.append((start, prev))
        best = None
        for a, b in runs:
            gy1, gy2 = a + y_lo, b + y_lo
            dist = 0 if gy1 <= cy <= gy2 else min(abs(cy - gy1), abs(cy - gy2))
            if best is None or dist < best[0]:
                best = (dist, a, b)
        if best is None or best[0] > 80:
            continue
        _, a, b = best
        band = white[a:b + 1]
        cols = np.where(band.sum(axis=0) >= max(5, int(0.2 * (b - a + 1))))[0]
        if len(cols) == 0:
            continue
        bx1, bx2 = x_min_b + int(cols.min()), x_min_b + int(cols.max()) + 1
        by1, by2 = y_lo + a, y_lo + b + 1
        if (bx2 - bx1) < min_w or (by2 - by1) < min_h:
            continue
        box = [float(bx1), float(by1), float(bx2), float(by2)]
        if any(_overlap_ratio(box, o) >= 0.5 for o in existing):
            continue
        entries.append({
            "cls_id": target_id, "name": "group_invite_card", "box": box,
            "raw": "", "inferred": True,
        })
        existing.append(box)
        report["boxes_inferred"] += 1
        changed = True
    return changed


def filter_blank_avatars(entries, rule, class_names, rgb_img, report, image_name="",
                         class_rules=None) -> bool:
    """头像框内几乎全是聊天背景色（空白处误检）时丢弃；按吸附后的头像位置检查。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    H, W = arr.shape[:2]
    sample = arr[300:min(H, 2000), 0:min(16, W)]
    if sample.size == 0:
        sample = arr.reshape(-1, 3)
    bg = np.median(sample.reshape(-1, 3), axis=0)
    names = set(rule.get("classes") or ["avatar_other", "avatar_self"])
    tol = float(rule.get("bg_tolerance", 18))
    min_nonbg = float(rule.get("min_nonbg_frac", 0.05))
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged"):
            continue
        if entry.get("name") not in names:
            continue
        box = entry["box"]
        cr = (class_rules or {}).get(entry.get("name"))
        if cr:
            try:
                snapped, err = apply_rule(cr, tuple(box), W, H)
                if snapped is not None and err is None:
                    box = list(snapped)
            except Exception:
                pass
        x1, y1, x2, y2 = box
        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(W, int(round(x2))), min(H, int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        sub = arr[iy1:iy2, ix1:ix2]
        diff = np.abs(sub - bg.reshape(1, 1, 3)).max(axis=2)
        sat = sub.max(axis=2) - sub.min(axis=2)
        nonbg = float(((diff > tol) | (sat > 25)).mean())
        if nonbg >= min_nonbg:
            continue
        entry["merged"] = True
        report["boxes_dropped"] += 1
        report["items"].append({
            "image": image_name, "class": entry.get("name"),
            "before": [float(v) for v in entry["box"]], "after": None,
            "flag": False, "error": None, "band": None,
            "dropped": True, "reason": "blank_avatar",
        })
        changed = True
    return changed


def _recompute_out_line(rec, W, H):
    x1, y1, x2, y2 = rec["box"]
    rec["out_line"] = (f"{rec['cls_id']} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                       f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")


def expand_to_white_bg_records(records, rule, report, W, H, image_name="") -> bool:
    """把气泡/卡片框按白色背景区域向外补齐（逐边扫描连续白底，避免跨到相邻白元素）。"""
    if not rule or not rule.get("enabled", True):
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    # 需要原图像素，由 process_labels 注入到 rule["_rgb"]（见调用处）
    rgb = rule.get("_rgb")
    if rgb is None:
        return False
    arr = np.asarray(rgb).astype(int)
    white = ((arr.min(axis=2) >= int(rule.get("white_threshold", 250)))
             & ((arr.max(axis=2) - arr.min(axis=2)) <= int(rule.get("max_sat", 12))))
    classes = set(rule.get("classes") or [])
    row_th = float(rule.get("row_white_frac", 0.35))
    col_th = float(rule.get("col_white_frac", 0.55))
    y_min = int(rule.get("y_min", 264))
    y_max = int(rule.get("y_max", 2141))
    changed = False
    for rec in records:
        if rec.get("overlap_dropped") or rec.get("name") not in classes:
            continue
        x1, y1, x2, y2 = rec["box"]
        ix1 = max(0, int(round(x1))); iy1 = max(y_min, int(round(y1)))
        ix2 = min(W - 1, int(round(x2))); iy2 = min(y_max, int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        yy = iy1 - 1
        while yy >= y_min and white[yy, ix1:ix2 + 1].mean() >= row_th:
            yy -= 1
        ny1 = yy + 1
        yy = iy2 + 1
        while yy <= y_max and white[yy, ix1:ix2 + 1].mean() >= row_th:
            yy += 1
        ny2 = yy - 1
        xx = ix1 - 1
        while xx >= 0 and white[ny1:ny2 + 1, xx].mean() >= col_th:
            xx -= 1
        nx1 = xx + 1
        xx = ix2 + 1
        while xx < W and white[ny1:ny2 + 1, xx].mean() >= col_th:
            xx += 1
        nx2 = xx - 1
        nb = [float(nx1), float(ny1), float(nx2), float(ny2)]
        if all(abs(nb[i] - rec["box"][i]) <= 0.5 for i in range(4)):
            continue
        old = [float(v) for v in rec["box"]]
        rec["box"] = nb
        _recompute_out_line(rec, W, H)
        report["items"].append({
            "image": image_name, "class": rec.get("name"),
            "before": old, "after": nb, "flag": False, "error": None, "band": None,
        })
        changed = True
    return changed


def trim_name_label_overlaps_records(records, rule, report, W, H, image_name="") -> bool:
    """其它分类框与 name_label 相交时裁剪其它框，保证 name_label 不被其它分类重叠。"""
    if not rule or not rule.get("enabled", True):
        return False
    name_classes = set(rule.get("name_classes") or ["name_label"])
    exclude = set(rule.get("exclude_classes") or [])
    min_h = float(rule.get("min_height", 30))
    names = [r for r in records if r.get("name") in name_classes
             and not r.get("overlap_dropped")]
    changed = False
    for rec in records:
        if rec.get("name") in name_classes or rec.get("name") in exclude:
            continue
        if rec.get("overlap_dropped"):
            continue
        bx1, by1, bx2, by2 = rec["box"]
        for nm in names:
            nx1, ny1, nx2, ny2 = nm["box"]
            if min(bx2, nx2) - max(bx1, nx1) <= 0:
                continue
            if min(by2, ny2) - max(by1, ny1) <= 0:
                continue
            old = [bx1, by1, bx2, by2]
            if (by1 + by2) / 2.0 >= (ny1 + ny2) / 2.0:
                new_y1 = max(by1, ny2)
                new_y2 = by2
            else:
                new_y1 = by1
                new_y2 = min(by2, ny1)
            if new_y2 - new_y1 < min_h:
                continue
            bx1, by1, bx2, by2 = bx1, new_y1, bx2, new_y2
            rec["box"] = [bx1, by1, bx2, by2]
            _recompute_out_line(rec, W, H)
            report["items"].append({
                "image": image_name, "class": rec.get("name"),
                "before": [float(v) for v in old],
                "after": [float(bx1), float(by1), float(bx2), float(by2)],
                "flag": True, "error": None, "band": None,
            })
            changed = True
    return changed


def filter_truncated_timestamps(entries, rule, class_names, rgb_img, report,
                                boundary_rule, image_name="") -> bool:
    """边界处被截断、高度过小的时间戳丢弃；系统提示文本则改判 system_notification。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    import re as _re
    from_names = set(rule.get("classes") or ["timestamp", "system_notification"])
    min_h = float(rule.get("min_height", 45))
    tol = float(rule.get("boundary_tolerance", 3))
    sys_kw = [str(k) for k in (rule.get("system_keywords") or [])]
    ts_pattern = _re.compile(
        r"(?:\d{1,4}\s*年\s*)?\d{1,2}\s*月\s*\d{1,2}\s*日|"
        r"\d{1,2}\s*[:：]\s*\d{2}|昨天|星期[一二三四五六日天]|上午|下午|晚上")
    br = boundary_rule or {}
    top_b = float(br.get("y_min", 264)) if br.get("enabled", True) else 264.0
    bot_b = float(br.get("y_max", 2141)) if br.get("enabled", True) and br.get("y_max") is not None else 2141.0
    name_to_id = {v: k for k, v in class_names.items()}
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged"):
            continue
        name = entry.get("name")
        if name not in from_names:
            continue
        x1, y1, x2, y2 = entry["box"]
        # 截断框在吸附/裁切前可能跨过边界：按与内容边界相交后的有效高度判断
        cy1 = max(y1, top_b); cy2 = min(y2, bot_b)
        h = cy2 - cy1
        if h <= 0 or h >= min_h:
            continue
        at_top = y1 <= top_b + tol and y2 > top_b
        at_bottom = y2 >= bot_b - tol and y1 < bot_b
        if not (at_top or at_bottom):
            continue
        texts = _ocr_crop_texts(rgb_img, [x1, cy1, x2, cy2])
        joined = "".join(texts) if texts else ""
        if not joined:
            # 贴边截断的文字直接用贴合框 OCR 常读不出，向上/下扩展一点再试
            ih, iw = rgb_img.size[1], rgb_img.size[0]
            wide_box = [max(0.0, x1 - 20.0), max(0.0, y1 - 12.0),
                        min(float(iw), x2 + 20.0), min(float(ih), y2 + 40.0)]
            wide_texts = _ocr_crop_texts(rgb_img, wide_box)
            joined = "".join(wide_texts) if wide_texts else ""
        if name == "timestamp":
            if joined and any(k in joined for k in sys_kw):
                target = "system_notification"
                new_id = name_to_id.get(target)
                if new_id is not None:
                    entry["cls_id"] = new_id
                    entry["name"] = target
                    entry["reclassified"] = True
                    report["boxes_reclassified"] += 1
                    changed = True
                continue
            # class 已是 timestamp 且贴边截断、高度过小：即使 OCR 为空也直接丢弃
            entry["merged"] = True
            report["boxes_dropped"] += 1
            report["items"].append({
                "image": image_name, "class": name,
                "before": [float(v) for v in entry["box"]], "after": None,
                "flag": False, "error": None, "band": None,
                "dropped": True, "reason": "truncated_timestamp",
            })
            changed = True
            continue
        # 截断处 OCR 为空（典型如压在截断图片条上的假系统提示）或读成时间 → 丢弃
        if not joined or ts_pattern.search(joined):
            entry["merged"] = True
            report["boxes_dropped"] += 1
            report["items"].append({
                "image": image_name, "class": name,
                "before": [float(v) for v in entry["box"]], "after": None,
                "flag": False, "error": None, "band": None,
                "dropped": True, "reason": "truncated_timestamp",
            })
            changed = True
    return changed


def infer_notification_banners(entries, rule, class_names, rgb_img, report, boundary_rule) -> bool:
    """右侧贴边白色胶囊提醒（N条新消息 / 群公告 / @私聊）→ notification_banner。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    import re as _re
    banner_id = next((cid for cid, nm in class_names.items() if nm == "notification_banner"), None)
    if banner_id is None:
        return False
    arr = np.asarray(rgb_img).astype(int)
    H, W = arr.shape[:2]
    br = boundary_rule or {}
    top = float(br.get("y_min", 264)) if br.get("enabled", True) else 264.0
    y0 = int(max(0, top + float(rule.get("y_search_offset", 20))))
    y1 = int(min(H, top + float(rule.get("y_search", 240))))
    x0 = int(rule.get("x_min", 700))
    if y1 <= y0 or W <= x0:
        return False
    reg = arr[y0:y1, x0:W]
    green = ((reg[:, :, 1] - reg[:, :, 0] > 40) & (reg[:, :, 1] > 140)
             & (reg[:, :, 1] - reg[:, :, 2] > 10))
    ys, xs = np.where(green)
    if len(xs) < 20:
        return False
    gx1, gx2 = int(xs.min() + x0), int(xs.max() + x0)
    gy1, gy2 = int(ys.min() + y0), int(ys.max() + y0)
    if not (20 <= gy2 - gy1 <= 70) or (gx2 - gx1) < 40:
        return False
    bx1 = max(0, gx1 - int(rule.get("pad_left", 47)))
    by1 = int(round(top + float(rule.get("top_offset", 45))))
    by2 = min(H, by1 + int(rule.get("height", 119)))
    box = [float(bx1), float(by1), float(W - 1), float(by2)]
    for e in entries:
        if (not e.get("malformed")) and e.get("name") == "notification_banner":
            if _box_overlap_area(box, e["box"]) >= 0.5 * max(1.0, _box_area(box)):
                return False
    texts = _ocr_crop_texts(rgb_img, box)
    joined = "".join(texts) if texts else ""
    kws = [str(k) for k in (rule.get("keywords") or ["新消息", "群公告", "@"])]
    matched = any(k in joined for k in kws) or bool(_re.search(r"\d+\s*条", joined))
    if not matched:
        if joined:
            return False
        ix1, iy1, ix2, iy2 = [int(round(v)) for v in box]
        sub = arr[iy1:iy2, ix1:ix2]
        if sub.size == 0 or float((sub.min(axis=2) >= 250).mean()) < float(rule.get("min_white_frac", 0.6)):
            return False
    entries.append({"cls_id": banner_id, "name": "notification_banner", "box": box,
                    "raw": "", "inferred_banner": True})
    report["boxes_inferred"] = report.get("boxes_inferred", 0) + 1
    report["boxes_banner_inferred"] = report.get("boxes_banner_inferred", 0) + 1
    return True


def filter_system_overlap(entries, rule, report, image_name="") -> bool:
    """系统通知框压在头像/右侧提醒上时丢弃（误标整行）。"""
    if not rule or not rule.get("enabled", True):
        return False
    sys_name = str(rule.get("system_class", "system_notification"))
    others = set(rule.get("overlap_classes") or [])
    thr = float(rule.get("min_overlap_of_smaller", 0.15))
    changed = False
    for e in entries:
        if e.get("malformed") or e.get("merged") or e.get("name") != sys_name:
            continue
        sb = e["box"]; sa = max(1.0, _box_area(sb))
        for o in entries:
            if o is e or o.get("malformed") or o.get("merged") or o.get("name") not in others:
                continue
            ob = o["box"]; inter = _box_overlap_area(sb, ob)
            if inter <= 0:
                continue
            small = min(sa, max(1.0, _box_area(ob)))
            if inter / small >= thr:
                e["merged"] = True
                report["boxes_dropped"] += 1
                report["items"].append({
                    "image": image_name, "class": sys_name,
                    "before": [float(v) for v in sb], "after": None,
                    "flag": False, "error": None, "band": None,
                    "dropped": True, "reason": "system_overlap_" + str(o.get("name")),
                })
                changed = True
                break
    return changed


def reclassify_map_cards_records(records, rule, class_names, rgb_img, report, image_name="") -> bool:
    """模型漏检后补出的图片/卡片记录，若 OCR 含地图关键词则改判 map_location(_self)。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    map_cfg = rule.get("map_location") or {}
    keywords = [str(k).replace(" ", "") for k in (map_cfg.get("keywords") or [])]
    if not keywords:
        return False
    map_from = set(map_cfg.get("from") or [])
    name_to_id = {v: k for k, v in class_names.items()}
    changed = False
    for rec in records:
        if rec.get("overlap_dropped") or rec.get("name") not in map_from:
            continue
        texts = _ocr_crop_texts(rgb_img, rec["box"]) or []
        joined = "".join(texts).replace(" ", "")
        if not any(k in joined for k in keywords):
            continue
        target = "map_location" + ("_self" if str(rec["name"]).endswith("_self") else "")
        new_id = name_to_id.get(target)
        if new_id is None or target == rec["name"]:
            continue
        rec["name"] = target
        rec["cls_id"] = new_id
        _recompute_out_line(rec, rec.get("_W", 1126), rec.get("_H", 2436))
        report["boxes_reclassified"] = report.get("boxes_reclassified", 0) + 1
        changed = True
    return changed


def validate_narrow_system_timestamps(entries, rule, class_names, rgb_img, report) -> bool:
    """窄居中的 system_notification 若 OCR 读成日期/时间/星期，改回 timestamp。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    import re as _re
    from_names = set(rule.get("classes") or ["system_notification"])
    target = str(rule.get("target", "timestamp"))
    max_h = float(rule.get("max_height", 90)); max_w = float(rule.get("max_width", 460))
    tol = float(rule.get("center_tolerance", 30))
    pattern = _re.compile(
        r"(?:\d{1,4}\s*年\s*)?\d{1,2}\s*月\s*\d{1,2}\s*日|"
        r"\d{1,2}\s*[:：]\s*\d{2}|昨天|今天|星期[一二三四五六日天]|上午|下午|晚上")
    name_to_id = {v: k for k, v in class_names.items()}
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged"):
            continue
        if entry.get("name") not in from_names:
            continue
        x1, y1, x2, y2 = entry["box"]
        if (y2 - y1) > max_h or (x2 - x1) > max_w:
            continue
        if abs((x1 + x2) / 2.0 - 563.0) > tol:
            continue
        texts = _ocr_crop_texts(rgb_img, entry["box"])
        joined = "".join(texts) if texts else ""
        if not (joined and pattern.search(joined)):
            wide = [max(0.0, 563.0 - 180.0), max(0.0, y1 - 6.0),
                    min(1126.0, 563.0 + 180.0), min(2436.0, y2 + 40.0)]
            wtexts = _ocr_crop_texts(rgb_img, wide)
            wjoined = "".join(wtexts) if wtexts else ""
            if wjoined and pattern.search(wjoined):
                joined = wjoined
            else:
                continue
        if _reclassify_entry(entry, target, name_to_id, report):
            changed = True
    return changed


def expand_system_notification(entries, rule, rgb_img, report) -> bool:
    """系统通知框按框附近的灰色文字像素补齐左右边界。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    H, W = arr.shape[:2]
    classes = set(rule.get("classes") or ["system_notification"])
    margin = int(rule.get("search_margin", 80))
    pad = float(rule.get("pad_x", 8))
    lmin = float(rule.get("luma_min", 100)); lmax = float(rule.get("luma_max", 225))
    smax = float(rule.get("sat_max", 50))
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged") or entry.get("reclassified"):
            continue
        if entry.get("name") not in classes:
            continue
        x1, y1, x2, y2 = entry["box"]
        ix1 = max(0, int(round(x1)) - margin); ix2 = min(W, int(round(x2)) + margin)
        iy1 = max(0, int(round(y1))); iy2 = min(H, int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        reg = arr[iy1:iy2, ix1:ix2]
        lum = reg.mean(axis=2); sat = reg.max(axis=2) - reg.min(axis=2)
        mask = (lum >= lmin) & (lum <= lmax) & (sat <= smax)
        # 忽略整行灰线（分隔线/高亮线），否则会把系统通知框拉成整屏宽
        row_cov = mask.sum(axis=1)
        mask[row_cov > 0.9 * mask.shape[1]] = False
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        tx1 = max(0.0, ix1 + int(xs.min()) - pad)
        tx2 = min(float(W), ix1 + int(xs.max()) + pad)
        nx1 = min(x1, tx1); nx2 = max(x2, tx2)
        if nx1 >= x1 - 0.5 and nx2 <= x2 + 0.5:
            continue
        old = [float(v) for v in entry["box"]]
        entry["box"] = [float(nx1), float(y1), float(nx2), float(y2)]
        entry["reclassified"] = True
        report["items"].append({
            "image": "", "class": entry.get("name"), "before": old,
            "after": [float(v) for v in entry["box"]],
            "flag": True, "error": None, "band": None,
        })
        changed = True
    return changed


def validate_timestamp_texts(entries, rule, class_names, rgb_img, report) -> bool:
    """时间戳框的 OCR 必须是时间/日期/星期；读到其它文字时改判为 system_notification。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    import re as _re
    from_names = set(rule.get("classes") or ["timestamp"])
    target = str(rule.get("target", "system_notification"))
    pattern = _re.compile(rule.get("pattern") or (
        r"(?:\d{1,4}\s*年\s*)?\d{1,2}\s*月\s*\d{1,2}\s*日|"
        r"\d{1,2}\s*[:：]\s*\d{2}|昨天|今天|星期[一二三四五六日天]|上午|下午|晚上|刚刚"))
    keywords = [str(k) for k in (rule.get("system_keywords") or [])]
    name_to_id = {v: k for k, v in class_names.items()}
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged"):
            continue
        if entry.get("name") not in from_names:
            continue
        texts = _ocr_crop_texts(rgb_img, entry["box"])
        joined = "".join(texts) if texts else ""
        if not joined or pattern.search(joined):
            continue
        # 窄时间戳贴合框 OCR 可能读残（如“星其星期”），放宽到居中区域再试一次
        bx1, by1, bx2, by2 = entry["box"]
        if (by2 - by1) <= 90 and (bx2 - bx1) <= 460:
            wide_texts = _ocr_crop_texts(rgb_img, [
                max(0.0, 563.0 - 180.0), max(0.0, by1 - 6.0),
                min(1126.0, 563.0 + 180.0), min(2436.0, by2 + 40.0)])
            wjoined = "".join(wide_texts) if wide_texts else ""
            if wjoined and pattern.search(wjoined):
                continue
        # OCR 只读出数字片段（如 "9."、"35"、"星期 15"）时仍视为时间戳
        cjk = sum(1 for ch in joined if "\u4e00" <= ch <= "\u9fff")
        has_digit = any(ch.isdigit() for ch in joined)
        has_kw = any(k in joined for k in keywords)
        if not has_kw and (has_digit or cjk < 4):
            continue
        if _reclassify_entry(entry, target, name_to_id, report):
            changed = True
    return changed


def classify_clipped_bubbles(entries, rule, class_names, rgb_img, report) -> bool:
    """顶部被截断的纯色文字气泡被模型判成 bubble_image(_self) 时改回 bubble_text(_self)。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    from_names = set(rule.get("from") or ["bubble_image", "bubble_image_self"])
    y1_max = float(rule.get("y1_max", 266))
    max_h = float(rule.get("max_height", 90))
    min_dark = float(rule.get("min_dark_frac", 0.004))
    min_solid = float(rule.get("min_solid_frac", 0.45))
    name_to_id = {v: k for k, v in class_names.items()}
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged") or entry.get("reclassified"):
            continue
        name = entry.get("name")
        if name not in from_names:
            continue
        x1, y1, x2, y2 = entry["box"]
        if y1 > y1_max or not (15 <= y2 - y1 <= max_h):
            continue
        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(arr.shape[1], int(round(x2))), min(arr.shape[0], int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        reg = arr[iy1:iy2, ix1:ix2]
        luma = reg.mean(axis=2)
        dark_frac = float((luma < 110).mean())
        if dark_frac < min_dark:
            continue
        q = (reg // 16) * 16
        flat = q.reshape(-1, 3)
        _, counts = np.unique(flat, axis=0, return_counts=True)
        solid_frac = float(counts.max()) / float(len(flat))
        if solid_frac < min_solid:
            continue
        target = "bubble_text_self" if str(name).endswith("_self") else "bubble_text"
        if _reclassify_entry(entry, target, name_to_id, report):
            changed = True
    return changed


def filter_title_bars(entries, rule, report, image_name="") -> bool:
    """标题栏只允许出现在顶部标题区；底部其它位置的 title_bar 误检丢弃。"""
    if not rule or not rule.get("enabled", True):
        return False
    max_cy = float(rule.get("max_y_center", 300))
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged"):
            continue
        if entry.get("name") != "title_bar":
            continue
        x1, y1, x2, y2 = entry["box"]
        if (y1 + y2) / 2.0 <= max_cy:
            continue
        entry["merged"] = True
        report["boxes_dropped"] += 1
        report["items"].append({
            "image": image_name, "class": "title_bar",
            "before": [float(v) for v in entry["box"]], "after": None,
            "flag": False, "error": None, "band": None,
            "dropped": True, "reason": "title_bar_not_top",
        })
        changed = True
    return changed


def classify_clipped_timestamps(entries, rule, class_names, rgb_img, report) -> bool:
    """顶部被标题栏裁切的半截时间戳被误判为 bubble_image(_self) → timestamp。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    from_names = set(rule.get("from") or [])
    name_to_id = {v: k for k, v in class_names.items()}
    max_h = float(rule.get("max_height", 100))
    y1_max = float(rule.get("y1_max", 270))
    min_w = float(rule.get("min_width", 200)); max_w = float(rule.get("max_width", 450))
    cx0 = float(rule.get("center_x", 563)); tol = float(rule.get("center_tolerance", 40))
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged") or entry.get("reclassified"):
            continue
        name = entry.get("name")
        if name not in from_names:
            continue
        x1, y1, x2, y2 = entry["box"]
        top = max(y1, 264.0)
        h = y2 - top; w = x2 - x1
        if h <= 0 or h > max_h or y1 > y1_max:
            continue
        if w < min_w or w > max_w or abs((x1 + x2) / 2.0 - cx0) > tol:
            continue
        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(top)))
        ix2, iy2 = min(arr.shape[1], int(round(x2))), min(arr.shape[0], int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        sub = arr[iy1:iy2, ix1:ix2]
        luma = sub.mean(axis=2)
        sat = sub.max(axis=2) - sub.min(axis=2)
        if float((sat > 40).mean()) > float(rule.get("max_colored_frac", 0.02)):
            continue
        if float((luma < 120).mean()) > float(rule.get("max_dark120_frac", 0.01)):
            continue
        d210 = float((luma < 210).mean())
        if not (float(rule.get("min_dark210_frac", 0.01)) <= d210 <= float(rule.get("max_dark210_frac", 0.35))):
            continue
        if _reclassify_entry(entry, "timestamp", name_to_id, report):
            changed = True
    return changed


def classify_group_announcements(entries, rule, class_names, rgb_img, report) -> bool:
    """群公告条检测：固定条内有黄色喇叭图标且 bubble_text 与条区域重叠 → group_announcement。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    box = rule.get("box") or [17, 292, 1091, 432]
    bx1, by1, bx2, by2 = [int(round(float(v))) for v in box]
    bx1 = max(0, bx1); by1 = max(0, by1); bx2 = min(arr.shape[1], bx2); by2 = min(arr.shape[0], by2)
    if bx2 <= bx1 or by2 <= by1:
        return False
    reg = arr[by1:by2, bx1:bx2]
    r, g, b = reg[:, :, 0], reg[:, :, 1], reg[:, :, 2]
    yellow = int(((r > 200) & (g > 120) & (b < 80)).sum())
    if yellow < int(rule.get("yellow_min_px", 300)):
        return False
    white_frac = float((reg.min(axis=2) > 240).mean())
    if white_frac < float(rule.get("min_white_frac", 0.6)):
        return False
    name_to_id = {v: k for k, v in class_names.items()}
    target_id = name_to_id.get("group_announcement")
    if target_id is None:
        return False
    banner = [float(bx1), float(by1), float(bx2), float(by2)]
    from_names = set(rule.get("from") or [])
    min_ov = float(rule.get("min_overlap", 0.5))
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged") or entry.get("reclassified"):
            continue
        if entry.get("name") not in from_names:
            continue
        area = max(1.0, _box_area(entry["box"]))
        if _box_overlap_area(entry["box"], banner) / area >= min_ov:
            entry["cls_id"] = target_id
            entry["name"] = "group_announcement"
            entry["reclassified"] = True
            report["boxes_reclassified"] += 1
            changed = True
    return changed


def infer_wecom_icons(entries, rule, class_names, gray_img, W, H, report, image_name="", template=None) -> bool:
    """标题栏蓝色“企业微信”图标漏检补标：固定模板匹配。"""
    if not rule or not rule.get("enabled", True) or gray_img is None or template is None:
        return False
    try:
        import numpy as np
        import cv2
    except ImportError:
        return False
    name_to_id = {v: k for k, v in class_names.items()}
    target_id = name_to_id.get("wecom_icon")
    if target_id is None:
        return False
    if any((not e.get("malformed")) and (not e.get("merged"))
           and e.get("name") == "wecom_icon" for e in entries):
        return False
    arr = np.asarray(gray_img).astype(np.float32)
    x0 = int(rule.get("x_min", 250)); x1 = int(min(W, float(rule.get("x_max", 1060))))
    y0 = int(rule.get("y_min", 150)); y1 = int(min(H, float(rule.get("y_max", 245))))
    th, tw = template.shape[:2]
    if x1 - x0 < tw or y1 - y0 < th:
        return False
    res = cv2.matchTemplate(arr[y0:y1, x0:x1], template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < float(rule.get("min_ncc", 0.8)):
        return False
    bx = float(x0 + max_loc[0]); by = float(y0 + max_loc[1])
    entries.append({
        "cls_id": target_id, "name": "wecom_icon",
        "box": [bx, by, bx + tw, by + th],
        "raw": "", "inferred": True,
    })
    report["boxes_inferred"] = report.get("boxes_inferred", 0) + 1
    return True


def infer_group_announcements(entries, rule, class_names, rgb_img, report, image_name="") -> bool:
    """群公告条漏检补标：固定条区域白底 + 黄色喇叭图标且无 group_announcement 时补一个。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    name_to_id = {v: k for k, v in class_names.items()}
    target_id = name_to_id.get("group_announcement")
    if target_id is None:
        return False
    if any((not e.get("malformed")) and (not e.get("merged"))
           and e.get("name") == "group_announcement" for e in entries):
        return False
    arr = np.asarray(rgb_img).astype(int)
    box = rule.get("box") or [17, 292, 1091, 432]
    bx1, by1, bx2, by2 = [int(round(float(v))) for v in box]
    bx1 = max(0, bx1); by1 = max(0, by1)
    bx2 = min(arr.shape[1], bx2); by2 = min(arr.shape[0], by2)
    if bx2 <= bx1 or by2 <= by1:
        return False
    reg = arr[by1:by2, bx1:bx2]
    r, g, b = reg[:, :, 0], reg[:, :, 1], reg[:, :, 2]
    yellow = int(((r > 200) & (g > 120) & (b < 80)).sum())
    if yellow < int(rule.get("yellow_min_px", 300)):
        return False
    white_frac = float((reg.min(axis=2) > 240).mean())
    if white_frac < float(rule.get("min_white_frac", 0.6)):
        return False
    entries.append({
        "cls_id": target_id, "name": "group_announcement",
        "box": [float(bx1), float(by1), float(bx2), float(by2)],
        "raw": "", "inferred": True,
    })
    report["boxes_inferred"] = report.get("boxes_inferred", 0) + 1
    return True


def infer_image_bubbles(records, rule, class_names, rgb_img, W, H, boundary_rule, report, image_name="") -> list:
    """头像旁漏检图片消息补标：头像同侧没有消息框但有带彩色的非背景块 → 补 bubble_image(_self)。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return []
    try:
        import numpy as np
        import cv2
    except ImportError:
        return []
    name_to_id = {v: k for k, v in class_names.items()}
    ids = {n: name_to_id.get(n) for n in ("avatar_self", "avatar_other", "bubble_image", "bubble_image_self")}
    if any(v is None for v in ids.values()):
        return []
    tol = int(rule.get("bg_tolerance", 12))
    min_w = float(rule.get("min_width", 120))
    min_h = float(rule.get("min_height", 60))
    min_area = float(rule.get("min_area", 8000))
    min_fill = float(rule.get("min_fill", 0.35))
    min_colored = float(rule.get("min_colored_frac", 0.01))
    side_pad = float(rule.get("side_pad", 8))
    y_pad = float(rule.get("y_pad", 30))
    min_y_overlap = float(rule.get("min_y_overlap", 20))
    br = boundary_rule or {}
    y_min_bound = float(br.get("y_min", 0)) if br.get("enabled", True) else 0.0
    y_max_bound = float(br.get("y_max", H)) if (br.get("enabled", True) and br.get("y_max") is not None) else float(H)
    arr = np.asarray(rgb_img).astype(int)
    # 背景色：取左侧空白条带（内容区）的中位数，避免壁纸/标题栏干扰
    sample = arr[int(y_min_bound):int(y_max_bound), 0:min(16, W)]
    if sample.size == 0:
        sample = arr.reshape(-1, 3)
    bg = np.median(sample.reshape(-1, 3), axis=0)
    skip_names = {"title_bar", "name_label", "timestamp", "group_announcement",
                  "wecom_icon", "avatar_self", "avatar_other"}
    new_records = []
    for av_name, target_name, is_self in (("avatar_self", "bubble_image_self", True),
                                          ("avatar_other", "bubble_image", False)):
        for rec in [r for r in records if isinstance(r, dict) and r.get("name") == av_name]:
            ax1, ay1, ax2, ay2 = rec["box"]
            side_records = [
                r for r in records if isinstance(r, dict)
                and r.get("name") not in skip_names
                and min(ay2, r["box"][3]) - max(ay1, r["box"][1]) >= min_y_overlap
                and (((r["box"][0] + r["box"][2]) / 2.0 < (ax1 + ax2) / 2.0) if is_self
                     else ((r["box"][0] + r["box"][2]) / 2.0 > (ax1 + ax2) / 2.0))
            ]
            if side_records:
                continue
            if is_self:
                rx0 = 0.0
                rx1 = ax1 - side_pad
            else:
                rx0 = ax2 + side_pad
                rx1 = float(W)
            # 纵向范围：头顶留 y_pad，向下延伸到最近的已有框（图片气泡可比头像高得多），上限 600px
            down_limit = min(float(y_max_bound), ay2 + 600.0)
            for other in records:
                if not isinstance(other, dict) or other is rec:
                    continue
                if other.get("name") in skip_names:
                    continue
                oy1 = other["box"][1]
                if oy1 >= ay2 - 2.0:
                    down_limit = min(down_limit, oy1 - 4.0)
            ry0 = max(y_min_bound, ay1 - y_pad)
            ry1 = max(ay2, min(y_max_bound, down_limit))
            x0, x1 = max(0, int(round(rx0))), min(W, int(round(rx1)))
            y0, y1 = max(0, int(round(ry0))), min(H, int(round(ry1)))
            if x1 - x0 < min_w or y1 - y0 < min_h:
                continue
            reg = arr[y0:y1, x0:x1]
            diff = np.abs(reg - bg.reshape(1, 1, 3)).max(axis=2)
            mask = (diff > tol).astype(np.uint8)
            if int(mask.sum()) < min_area:
                continue
            # 轻微膨胀后取最大连通域，过滤零散噪点
            kernel = np.ones((5, 5), np.uint8)
            dilated = cv2.dilate(mask, kernel, iterations=1)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(dilated, 8)
            if n <= 1:
                continue
            best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            bx, by, bw, bh = (int(stats[best, i]) for i in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                                                            cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
            bx0, by0 = max(0, bx), max(0, by)
            bx1, by1 = min(x1 - x0, bx + bw), min(y1 - y0, by + bh)
            # 用原始 mask 收紧 bbox，去除膨胀带来的 1~2px 外扩
            sample_mask = mask[by0:by1, bx0:bx1]
            mxs = np.where(sample_mask.any(axis=0))[0]
            mys = np.where(sample_mask.any(axis=1))[0]
            if len(mxs) == 0 or len(mys) == 0:
                continue
            bx0, bx1 = bx0 + int(mxs.min()), bx0 + int(mxs.max()) + 1
            by0, by1 = by0 + int(mys.min()), by0 + int(mys.max()) + 1
            if bx1 - bx0 < min_w or by1 - by0 < min_h:
                continue
            sub_mask = mask[by0:by1, bx0:bx1]
            if float(sub_mask.mean()) < min_fill:
                continue
            sub = reg[by0:by1, bx0:bx1]
            chroma = sub.max(axis=2) - sub.min(axis=2)
            if float((chroma > 40).mean()) < min_colored:
                continue
            fx1, fy1 = float(x0 + bx0), float(y0 + by0)
            fx2, fy2 = float(x0 + bx1), float(y0 + by1)
            if (fx2 - fx1) * (fy2 - fy1) < min_area:
                continue
            nxc = (fx1 + fx2) / 2 / W
            nyc = (fy1 + fy2) / 2 / H
            nw = (fx2 - fx1) / W
            nh = (fy2 - fy1) / H
            new_records.append({
                "cls_id": ids[target_name], "name": target_name,
                "box": [fx1, fy1, fx2, fy2],
                "out_line": f"{ids[target_name]} {nxc:.6f} {nyc:.6f} {nw:.6f} {nh:.6f}",
                "inferred_image": True,
            })
            report["boxes_inferred"] = report.get("boxes_inferred", 0) + 1
    return new_records


def classify_notification_banners(entries, rule, class_names, rgb_img, report) -> bool:
    """右上角白色胶囊 + 绿色文字/双箭头 → notification_banner。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    H, W = arr.shape[0], arr.shape[1]
    name_to_id = {v: k for k, v in class_names.items()}
    target_id = name_to_id.get(rule.get("to", "notification_banner"))
    if target_id is None:
        return False
    from_names = set(rule.get("from") or [])
    y1_lo, y1_hi = [float(v) for v in (rule.get("y1_rel") or [0.095, 0.115])]
    y2_lo, y2_hi = [float(v) for v in (rule.get("y2_rel") or [0.145, 0.170])]
    h_lo, h_hi = [float(v) for v in (rule.get("height_rel") or [0.048, 0.060])]
    w_lo, w_hi = [float(v) for v in (rule.get("width_rel") or [0.19, 0.33])]
    x2_rel_min = float(rule.get("x2_rel_min", 0.985))
    min_aspect = float(rule.get("min_aspect", 2.0))
    max_aspect = float(rule.get("max_aspect", 3.3))
    min_white = float(rule.get("min_white_frac", 0.65))
    g_lo = float(rule.get("green_min_frac", 0.04))
    g_hi = float(rule.get("green_max_frac", 0.15))
    max_dark = float(rule.get("max_dark_frac", 0.02))
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged") or entry.get("reclassified"):
            continue
        name = entry.get("name")
        if name not in from_names:
            continue
        x1, y1, x2, y2 = entry["box"]
        bw = x2 - x1; bh = y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        if x2 / W < x2_rel_min:
            continue
        if not (y1_lo <= y1 / H <= y1_hi and y2_lo <= y2 / H <= y2_hi):
            continue
        if not (h_lo <= bh / H <= h_hi and w_lo <= bw / W <= w_hi):
            continue
        aspect = bw / bh
        if not (min_aspect <= aspect <= max_aspect):
            continue
        ix1 = max(0, int(round(x1))); iy1 = max(0, int(round(y1)))
        ix2 = min(W, int(round(x2))); iy2 = min(H, int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        sub = arr[iy1:iy2, ix1:ix2]
        r, g, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
        white_frac = float((sub.min(axis=2) > 240).mean())
        green_frac = float(((g > 130) & (g - r > 40) & (g - b > 20)).mean())
        dark_frac = float((sub.mean(axis=2) < 100).mean())
        if white_frac < min_white or not (g_lo <= green_frac <= g_hi) or dark_frac > max_dark:
            continue
        if name == rule.get("to", "notification_banner"):
            continue
        entry["cls_id"] = target_id
        entry["name"] = rule.get("to", "notification_banner")
        entry["reclassified"] = True
        report["boxes_reclassified"] += 1
        changed = True
    return changed


def classify_transfer_cards(entries, rule, class_names, rgb_img, report, templates=None) -> bool:
    """橙色卡片细分：有白色对勾圆环/“转账”字样 → transfer(_self)，否则保持 redpacket(_self)。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None or not templates:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    from_names = set(rule.get("from") or [])
    if not from_names:
        return False
    arr = np.asarray(rgb_img).astype(int)
    W, H = arr.shape[1], arr.shape[0]
    name_to_id = {v: k for k, v in class_names.items()}
    white_th = int(rule.get("white_threshold", 220))
    check_tpls = templates.get("check") or []
    label_tpls = templates.get("label") or []
    check_min = float(rule.get("check_min_ncc", 0.7))
    label_min = float(rule.get("label_min_ncc", 0.7))
    reg_w = int(rule.get("label_region_width", 220))
    reg_h = int(rule.get("label_region_height", 120))
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged") or entry.get("reclassified"):
            continue
        name = entry.get("name")
        if name not in from_names:
            continue
        x1, y1, x2, y2 = entry["box"]
        ix1 = max(0, int(round(x1))); iy1 = max(0, int(round(y1)))
        ix2 = min(W, int(round(x2))); iy2 = min(H, int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        reg = (arr[iy1:iy2, ix1:ix2].min(axis=2) > white_th).astype(np.float32)
        matched = False
        for tpl in check_tpls:
            score = _template_max(reg, tpl)
            if score is not None and score >= check_min:
                matched = True
                break
        if not matched and label_tpls:
            bl = reg[max(0, reg.shape[0] - reg_h):, :min(reg.shape[1], reg_w)]
            for tpl in label_tpls:
                score = _template_max(bl, tpl)
                if score is not None and score >= label_min:
                    matched = True
                    break
        if not matched:
            continue
        target = "transfer_self" if str(name).endswith("_self") else "transfer"
        new_id = name_to_id.get(target)
        if new_id is None:
            continue
        entry["cls_id"] = new_id
        entry["name"] = target
        entry["reclassified"] = True
        report["boxes_reclassified"] += 1
        changed = True
    return changed


def classify_voice_texts(entries, rule, class_names, rgb_img, report) -> bool:
    """语音气泡框内几乎无深色像素（无波形/时长）→ 实为短文字气泡，改回 bubble_text(_self)。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    from_names = set(rule.get("from") or [])
    name_to_id = {v: k for k, v in class_names.items()}
    dark_th = int(rule.get("dark_threshold", 140))
    max_px = int(rule.get("max_dark_px", 200))
    max_frac = float(rule.get("max_dark_frac", 0.005))
    min_h = int(rule.get("min_height", 100))
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged") or entry.get("reclassified"):
            continue
        name = entry.get("name")
        if name not in from_names:
            continue
        x1, y1, x2, y2 = entry["box"]
        ix1 = max(0, int(round(x1))); iy1 = max(0, int(round(y1)))
        ix2 = min(arr.shape[1], int(round(x2))); iy2 = min(arr.shape[0], int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1 or (iy2 - iy1) < min_h:
            continue
        sub = arr[iy1:iy2, ix1:ix2]
        luma = sub.mean(axis=2)
        sat = sub.max(axis=2) - sub.min(axis=2)
        dark = int(((luma < dark_th) & (sat < 60)).sum())
        frac = dark / float((ix2 - ix1) * (iy2 - iy1))
        if not (dark <= max_px and frac <= max_frac):
            continue
        target = "bubble_text_self" if str(name).endswith("_self") else "bubble_text"
        new_id = name_to_id.get(target)
        if new_id is None:
            continue
        entry["cls_id"] = new_id
        entry["name"] = target
        entry["reclassified"] = True
        report["boxes_reclassified"] += 1
        changed = True
    return changed


def classify_sticker_bubbles(entries, rule, class_names, rgb_img, report) -> bool:
    """bubble_text 框内几乎无深色文字（表情包/动图）→ 改判 sticker / sticker_self。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    W, H = arr.shape[1], arr.shape[0]
    name_to_id = {v: k for k, v in class_names.items()}
    from_names = set(rule.get("from") or [])
    max_dark = float(rule.get("max_dark_frac", 0.05))
    max_px = int(rule.get("max_text_px", 50))
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged") or entry.get("reclassified"):
            continue
        if entry.get("name") not in from_names:
            continue
        x1, y1, x2, y2 = entry["box"]
        ix1 = max(0, int(round(x1))); iy1 = max(0, int(round(y1)))
        ix2 = min(W, int(round(x2))); iy2 = min(H, int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        sub = arr[iy1:iy2, ix1:ix2]
        dark = (sub.mean(axis=2) < 100)
        if float(dark.mean()) > max_dark:
            continue
        r_ch, g_ch, b_ch = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
        sat = sub.max(axis=2) - sub.min(axis=2)
        colored_frac = float((sat > 40).mean())
        green_bg_frac = float(((g_ch > 190) & (g_ch - r_ch > 40) & (g_ch - b_ch > 60)).mean())
        if colored_frac < float(rule.get("min_colored_frac", 0.05)):
            continue
        if green_bg_frac > float(rule.get("max_green_bg_frac", 0.25)):
            continue
        target = "sticker_self" if str(entry.get("name")).endswith("_self") else "sticker"
        new_id = name_to_id.get(target)
        if new_id is None:
            continue
        entry["cls_id"] = new_id
        entry["name"] = target
        entry["reclassified"] = True
        report["boxes_reclassified"] += 1
        changed = True
    return changed


def classify_screenshot_bubbles(entries, rule, class_names, rgb_img, report) -> bool:
    """文字气泡里字号异常小（截图/表格）→ 改判 bubble_image / bubble_image_self，并按像素内容修正框。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
        import cv2
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    H, W = arr.shape[0], arr.shape[1]
    gray = np.asarray(rgb_img.convert("L")).astype(int)
    name_to_id = {v: k for k, v in class_names.items()}
    from_names = set(rule.get("from") or [])
    luma_th = int(rule.get("luma_threshold", 180))
    min_comp = int(rule.get("min_components", 8))
    min_height = float(rule.get("min_height", 90))
    max_gh = float(rule.get("max_glyph_height", 16))
    expand = int(rule.get("expand_px", 30))
    bg_tol = float(rule.get("bg_tolerance", 12))
    avatars_self = [e for e in entries if not e.get("malformed") and not e.get("merged")
                    and e.get("name") == "avatar_self"]
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged") or entry.get("reclassified"):
            continue
        name = entry.get("name")
        if name not in from_names:
            continue
        x1, y1, x2, y2 = entry["box"]
        ix1 = max(0, int(round(x1))); iy1 = max(0, int(round(y1)))
        ix2 = min(W, int(round(x2))); iy2 = min(H, int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1 or (iy2 - iy1) < min_height:
            continue
        sub_gray = gray[iy1:iy2, ix1:ix2]
        dark = (sub_gray < luma_th).astype(np.uint8)
        num, _lab, stats, _cent = cv2.connectedComponentsWithStats(dark, 8)
        heights = [int(stats[i, cv2.CC_STAT_HEIGHT]) for i in range(1, num)
                   if int(stats[i, cv2.CC_STAT_AREA]) >= 4]
        if len(heights) < min_comp or max(heights) > max_gh:
            continue
        # 判断是否自己发的：有 avatar_self 在纵向重叠
        is_self = str(name).endswith("_self") or any(
            min(y2, e["box"][3]) - max(y1, e["box"][1]) > 20 for e in avatars_self)
        target = "bubble_image_self" if is_self else "bubble_image"
        new_id = name_to_id.get(target)
        if new_id is None:
            continue
        # 用像素内容 bbox 修正被气泡规则拉偏的框（排除其它已有框区域）
        rx1 = max(0, ix1 - expand); ry1 = max(0, iy1 - expand)
        rx2 = min(W, ix2 + expand); ry2 = min(H, iy2 + expand)
        patch = arr[ry1:ry2, rx1:rx2]
        corner = arr[min(H - 1, iy1 + 6), min(W - 1, ix1 + 6)]
        bg_luma = float(corner.mean())
        luma = patch.mean(axis=2)
        sat = patch.max(axis=2) - patch.min(axis=2)
        mask = (np.abs(luma - bg_luma) > bg_tol) | (sat > 25)
        for other in entries:
            if other is entry or other.get("malformed") or other.get("merged"):
                continue
            ox1, oy1, ox2, oy2 = other["box"]
            ax1 = max(rx1, int(round(ox1))); ay1 = max(ry1, int(round(oy1)))
            ax2 = min(rx2, int(round(ox2))); ay2 = min(ry2, int(round(oy2)))
            if ax2 > ax1 and ay2 > ay1:
                mask[ay1 - ry1:ay2 - ry1, ax1 - rx1:ax2 - rx1] = False
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        new_box = [float(rx1 + xs.min()), float(ry1 + ys.min()),
                   float(rx1 + xs.max() + 1), float(ry1 + ys.max() + 1)]
        entry["cls_id"] = new_id
        entry["name"] = target
        entry["box"] = new_box
        entry["reclassified"] = True
        report["boxes_reclassified"] += 1
        changed = True
    return changed


def classify_videos(entries, rule, class_names, rgb_img, report, template) -> bool:
    """图片气泡中心匹配到白色播放按钮模板 → 改判 bubble_video / bubble_video_self。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None or template is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    white_th = int(rule.get("white_threshold", 225))
    min_ncc = float(rule.get("min_ncc", 0.7))
    from_names = set(rule.get("from") or [])
    name_to_id = {v: k for k, v in class_names.items()}
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged") or entry.get("reclassified"):
            continue
        name = entry.get("name")
        if name not in from_names:
            continue
        x1, y1, x2, y2 = entry["box"]
        ix1 = max(0, int(round(x1))); iy1 = max(0, int(round(y1)))
        ix2 = min(arr.shape[1], int(round(x2))); iy2 = min(arr.shape[0], int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        mask = (arr[iy1:iy2, ix1:ix2].min(axis=2) > white_th).astype(np.float32)
        score = _template_max(mask, template)
        has_play = score is not None and score >= min_ncc
        if not has_play:
            # 白底/明亮缩略图模板匹配分数会偏低，右下角时长（如 0:56）也可佐证视频；
            # 必须整框只 OCR 到一个短时长且框足够大，避免把截图/时间戳误判成视频
            pattern = rule.get("duration_regex")
            min_dur_h = int(rule.get("min_duration_height", 200))
            if pattern and (iy2 - iy1) >= min_dur_h:
                import re as _re
                texts = _ocr_crop_texts(rgb_img, entry["box"])
                if texts and len(texts) == 1 and _re.fullmatch(pattern, texts[0].replace(" ", "")):
                    has_play = True
        if not has_play:
            continue
        target = "bubble_video_self" if str(name).endswith("_self") else "bubble_video"
        new_id = name_to_id.get(target)
        if new_id is None:
            continue
        entry["cls_id"] = new_id
        entry["name"] = target
        entry["reclassified"] = True
        report["boxes_reclassified"] += 1
        changed = True
    if rule.get("validate_existing", True):
        # 校验模型直接预测的 bubble_video：无播放按钮且无时长 OCR 证据 → 回退成图片气泡
        import re as _re
        pattern = rule.get("duration_regex")
        min_dur_h = int(rule.get("min_duration_height", 200))
        for entry in entries:
            if entry.get("malformed") or entry.get("merged"):
                continue
            name = entry.get("name")
            if name not in ("bubble_video", "bubble_video_self"):
                continue
            x1, y1, x2, y2 = entry["box"]
            ix1 = max(0, int(round(x1))); iy1 = max(0, int(round(y1)))
            ix2 = min(arr.shape[1], int(round(x2))); iy2 = min(arr.shape[0], int(round(y2)))
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            if (iy2 - iy1) < min_dur_h:
                mask = (arr[iy1:iy2, ix1:ix2].min(axis=2) > white_th).astype(np.float32)
                score = _template_max(mask, template)
                has_evidence = score is not None and score >= min_ncc
                if not has_evidence and pattern:
                    texts = _ocr_crop_texts(rgb_img, entry["box"])
                    if texts and len(texts) == 1 and _re.fullmatch(pattern, texts[0].replace(" ", "")):
                        has_evidence = True
            else:
                mask = (arr[iy1:iy2, ix1:ix2].min(axis=2) > white_th).astype(np.float32)
                score = _template_max(mask, template)
                has_evidence = score is not None and score >= min_ncc
                if not has_evidence and pattern:
                    texts = _ocr_crop_texts(rgb_img, entry["box"])
                    if texts and len(texts) == 1 and _re.fullmatch(pattern, texts[0].replace(" ", "")):
                        has_evidence = True
            if has_evidence:
                continue
            target = "bubble_image_self" if str(name).endswith("_self") else "bubble_image"
            new_id = name_to_id.get(target)
            if new_id is None:
                continue
            entry["cls_id"] = new_id
            entry["name"] = target
            entry["reclassified"] = True
            report["boxes_reclassified"] += 1
            changed = True
    return changed


def classify_cards(entries, rule, class_names, rgb_img, report, templates) -> bool:
    """card_share/_self 细分：腾讯会议邀请 / 链接卡片 / 文件卡片 / 群聊邀请 / 长文本回退。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    arr = np.asarray(rgb_img).astype(int)
    gray = np.asarray(rgb_img.convert("L")).astype(np.float32)
    name_to_id = {v: k for k, v in class_names.items()}
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged") or entry.get("reclassified"):
            continue
        name = entry.get("name")
        if name not in ("card_share", "card_share_self"):
            continue
        x1, y1, x2, y2 = entry["box"]
        ix1 = max(0, int(round(x1))); iy1 = max(0, int(round(y1)))
        ix2 = min(arr.shape[1], int(round(x2))); iy2 = min(arr.shape[0], int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        sub = arr[iy1:iy2, ix1:ix2]
        sg = gray[iy1:iy2, ix1:ix2]
        r, g, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
        sat = sub.max(axis=2) - sub.min(axis=2)
        colored = int((sat > 35).sum())
        blue = ((b - r > 25) & (b - r < 90) & (b - g > 12) & (b - g < 65)
                & (b > 100) & (r < 140))
        blue_count = int(blue.sum())
        h = iy2 - iy1
        target = None
        meeting = rule.get("meeting") or {}
        if meeting and blue_count >= int(meeting.get("min_blue_px", 1000)) and h >= int(meeting.get("min_height", 500)):
            keywords = [str(k).replace(" ", "") for k in (meeting.get("require_keywords") or [])]
            if keywords:
                texts = _ocr_crop_texts(rgb_img, entry["box"]) or []
                joined = "".join(texts).replace(" ", "")
                if any(k and k in joined for k in keywords):
                    target = meeting.get("to", "tencent_meeting_card")
                else:
                    # 蓝色长文本误含 card_share：有 URL → direct_link，否则 bubble_text
                    joined_low = joined.lower()
                    target = "direct_link" if ("http" in joined_low or "://" in joined_low) else "bubble_text"
            else:
                target = meeting.get("to", "tencent_meeting_card")
        link = rule.get("link") or {}
        if target is None and link and templates.get("link"):
            left = int(link.get("region_left", 350))
            bottom = int(link.get("region_bottom", 160))
            rx1 = ix1 + 5; rx2 = min(ix2, ix1 + left)
            ry1 = max(iy1, iy2 - bottom); ry2 = iy2 - 5
            if rx2 > rx1 and ry2 > ry1:
                score = _template_max(gray[ry1:ry2, rx1:rx2], templates["link"][0])
                if score is not None and score >= float(link.get("min_ncc", 0.6)):
                    target = link.get("to", "link_card")
        file_cfg = rule.get("file") or {}
        if target is None and file_cfg and templates.get("file"):
            best = max((v for v in (_template_max(sg, t) for t in templates["file"]) if v is not None),
                       default=None)
            if best is not None and best >= float(file_cfg.get("min_ncc", 0.55)):
                target = file_cfg.get("to", "file_card")
        group = rule.get("group_invite") or {}
        if target is None and group and templates.get("group_invite"):
            best = max((v for v in (_template_max(sg, t) for t in templates["group_invite"]) if v is not None),
                       default=None)
            matched = best is not None and best >= float(group.get("min_ncc", 0.55))
            if matched:
                keywords = [str(k).replace(" ", "").lower()
                            for k in (group.get("require_keywords") or [])]
                if keywords:
                    texts = _ocr_crop_texts(rgb_img, entry["box"]) or []
                    joined = "".join(texts).replace(" ", "").lower()
                    matched = any(k and k in joined for k in keywords)
            if matched:
                target = group.get("to", "group_invite_card")
        plain = rule.get("plain_text") or {}
        if target is None and plain:
            if (colored <= int(plain.get("max_colored_px", 100))
                    and blue_count <= int(plain.get("max_blue_px", 100))
                    and h >= int(plain.get("min_height", 400))):
                target = plain.get("to", "bubble_text")
        if target is None:
            continue
        target_name = target + "_self" if str(name).endswith("_self") else target
        new_id = name_to_id.get(target_name)
        if new_id is None:
            continue
        entry["cls_id"] = new_id
        entry["name"] = target_name
        entry["reclassified"] = True
        report["boxes_reclassified"] += 1
        changed = True
    return changed


def fix_card_sides(entries, rule, class_names, report) -> bool:
    """卡片类左右归属按头像校正：左侧有 avatar_other / 右侧有 avatar_self 重叠时翻转 _self。"""
    if not rule or not rule.get("enabled", True):
        return False
    classes = set(rule.get("classes") or [])
    if not classes:
        return False
    min_ov = float(rule.get("min_y_overlap", 20))
    name_to_id = {v: k for k, v in class_names.items()}
    av_other = [e["box"] for e in entries
                if not e.get("malformed") and not e.get("merged") and e.get("name") == "avatar_other"]
    av_self = [e["box"] for e in entries
               if not e.get("malformed") and not e.get("merged") and e.get("name") == "avatar_self"]
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged"):
            continue
        name = entry.get("name") or ""
        base = name[:-5] if name.endswith("_self") else name
        if base not in classes:
            continue
        x1, y1, x2, y2 = entry["box"]

        def _ov(avatars):
            return any(min(y2, b[3]) - max(y1, b[1]) > min_ov for b in avatars)

        has_other, has_self = _ov(av_other), _ov(av_self)
        if has_other == has_self:
            continue
        is_self = name.endswith("_self")
        if has_self == is_self:
            continue
        target = base + ("_self" if has_self else "")
        new_id = name_to_id.get(target)
        if new_id is None:
            continue
        entry["cls_id"] = new_id
        entry["name"] = target
        entry["reclassified"] = True
        report["boxes_reclassified"] += 1
        changed = True
    return changed


def _clip_to_content_boundary(name, box, rule):
    """把越过标题栏分隔线/输入栏上边界的框裁到边界；title_bar 除外。"""
    if not rule or not rule.get("enabled", True):
        return box, False
    if name in set(rule.get("exclude") or []):
        return box, False
    y_min = rule.get("y_min")
    y_max = rule.get("y_max")
    x1, y1, x2, y2 = box
    changed = False
    if y_min is not None and y1 < float(y_min) < y2:
        y1 = float(y_min); changed = True
    if y_max is not None and y1 < float(y_max) < y2:
        y2 = float(y_max); changed = True
    return ([x1, y1, x2, y2], True) if changed else (box, False)


def apply_spam_filter(entries, rule, image_name, report, rgb_img=None) -> bool:
    """丢弃跨过标题栏的整屏幻觉框 & 包含时间戳/引用框的合成 bubble_text。"""
    if not rule:
        return False
    dropped = False
    ct = rule.get("cross_title") or {}
    if ct and ct.get("enabled", True):
        y_top = float(ct.get("y_top", 132)); y_bottom = float(ct.get("y_bottom", 264))
        min_x1 = float(ct.get("min_x1", 180)); max_w = float(ct.get("max_width", 850))
        max_white = float(ct.get("max_white_frac", 0.25))
        drop_contains = set(ct.get("drop_if_contains") or [])
        dedupe_overlap = float(ct.get("dedupe_overlap", 0.8))
        try:
            import numpy as np
            arr = np.asarray(rgb_img).astype(int) if rgb_img is not None else None
        except Exception:
            arr = None

        def _is_cross(box):
            return (box[1] < y_top and box[3] > y_bottom
                    and (box[0] < min_x1 or (box[2] - box[0]) > max_w))

        for entry in entries:
            if entry.get("malformed") or entry.get("merged"):
                continue
            x1, y1, x2, y2 = entry["box"]
            if not _is_cross(entry["box"]):
                continue
            white_frac = 0.0
            if arr is not None:
                ix1 = max(0, int(round(x1))); iy1 = max(0, int(round(y1)))
                ix2 = min(arr.shape[1], int(round(x2))); iy2 = min(arr.shape[0], int(round(y2)))
                if ix2 > ix1 and iy2 > iy1:
                    sub = arr[iy1:iy2, ix1:ix2]
                    white_frac = float((sub.min(axis=2) > 245).mean())
            reason = None
            if white_frac <= max_white:
                reason = "spam_cross_title"
            if reason is None and drop_contains:
                for other in entries:
                    if other is entry or other.get("malformed") or other.get("merged"):
                        continue
                    if other.get("name") not in drop_contains:
                        continue
                    inner_area = max(1.0, _box_area(other["box"]))
                    if _box_overlap_area(entry["box"], other["box"]) / inner_area >= 0.8:
                        reason = "spam_contains_title_icon"
                        break
            if reason is None and dedupe_overlap > 0:
                for other in entries:
                    if other is entry or other.get("malformed") or other.get("merged"):
                        continue
                    if other.get("name") != entry.get("name"):
                        continue
                    if _is_cross(other["box"]):
                        continue
                    if _overlap_ratio(entry["box"], other["box"]) >= dedupe_overlap:
                        reason = "spam_cross_duplicate"
                        break
            if reason is None:
                continue
            entry["merged"] = True
            report["boxes_spam_dropped"] += 1
            dropped = True
            report["items"].append({
                "image": image_name, "class": entry.get("name"),
                "before": [float(v) for v in entry["box"]], "after": None,
                "flag": False, "error": None, "band": None,
                "dropped": True, "reason": reason,
            })
    cb = rule.get("composite_bubble") or {}
    if cb and cb.get("enabled", True):
        from_names = set(cb.get("from") or [])
        contain_names = set(cb.get("contain_classes") or [])
        min_contain = float(cb.get("min_contain", 0.8))
        for entry in entries:
            if entry.get("malformed") or entry.get("merged") or entry.get("name") not in from_names:
                continue
            for other in entries:
                if other is entry or other.get("malformed") or other.get("merged"):
                    continue
                if other.get("name") not in contain_names:
                    continue
                inner_area = max(1.0, _box_area(other["box"]))
                if _box_overlap_area(entry["box"], other["box"]) / inner_area >= min_contain:
                    entry["merged"] = True
                    report["boxes_spam_dropped"] += 1
                    dropped = True
                    report["items"].append({
                        "image": image_name, "class": entry.get("name"),
                        "before": [float(v) for v in entry["box"]], "after": None,
                        "flag": False, "error": None, "band": None,
                        "dropped": True, "reason": "spam_composite_bubble",
                        "contains": other.get("name"),
                    })
                    break
    return dropped


_OCR_ENGINE = None


def _ocr_crop_texts(rgb_img, box):
    """对卡片区域做 OCR 返回文本列表；引擎不可用/失败返回 None。"""
    global _OCR_ENGINE
    try:
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        return None
    try:
        if _OCR_ENGINE is None:
            _OCR_ENGINE = RapidOCR()
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1 = max(0, x1); y1 = max(0, y1)
        crop = np.asarray(rgb_img.crop((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2))))
        result, _ = _OCR_ENGINE(crop)
        return [str(item[1]) for item in (result or [])]
    except Exception:
        return None


def _pin_shape_ok(mask, cfg, prefix="green"):
    """检查 pin 色块连通域的尺寸/填充率/长宽比（排除 Word 图标等大色块）。"""
    import numpy as np
    min_px = int(cfg.get(f"{prefix}_min_px", 300))
    min_w = int(cfg.get(f"{prefix}_min_width", 20))
    max_w = int(cfg.get(f"{prefix}_max_width", 100))
    min_h = int(cfg.get(f"{prefix}_min_height", 30))
    max_h = int(cfg.get(f"{prefix}_max_height", 150))
    min_fill = float(cfg.get(f"{prefix}_min_fill", 0.2))
    max_fill = float(cfg.get(f"{prefix}_max_fill", 0.8))
    min_aspect = float(cfg.get(f"{prefix}_min_aspect", 1.15))
    max_px = cfg.get(f"{prefix}_max_px")
    try:
        import cv2
        num, _lab, stats, _cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            ww = int(stats[i, cv2.CC_STAT_WIDTH]); hh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area < min_px or ww <= 0 or hh <= 0:
                continue
            if max_px is not None and area > int(max_px):
                continue
            fill = area / float(ww * hh); aspect = hh / float(ww)
            if (min_w <= ww <= max_w and min_h <= hh <= max_h
                    and min_fill <= fill <= max_fill and aspect >= min_aspect):
                return True
        return False
    except Exception:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return False
        area = len(xs)
        if area < min_px or (max_px is not None and area > int(max_px)):
            return False
        ww = int(xs.max() - xs.min() + 1); hh = int(ys.max() - ys.min() + 1)
        if ww <= 0 or hh <= 0:
            return False
        fill = area / float(ww * hh); aspect = hh / float(ww)
        return (min_w <= ww <= max_w and min_h <= hh <= max_h
                and min_fill <= fill <= max_fill and aspect >= min_aspect)


def classify_by_color(entries, rule, class_names, rgb_img, report) -> bool:
    """按气泡/卡片里的蓝色像素形态细分：分享口令 / 直接链接 / 地图位置。"""
    if not rule or not rule.get("enabled", True) or rgb_img is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    arr = np.asarray(rgb_img)
    name_to_id = {v: k for k, v in class_names.items()}
    share_cfg = rule.get("share_code") or {}
    direct_cfg = rule.get("direct_link") or {}
    map_cfg = rule.get("map_location") or {}
    share_from = set(share_cfg.get("from") or [])
    direct_from = set(direct_cfg.get("from") or [])
    map_from = set(map_cfg.get("from") or [])
    changed = False
    for entry in entries:
        if entry.get("malformed") or entry.get("merged"):
            continue
        name = entry.get("name")
        x1, y1, x2, y2 = entry["box"]
        ix1 = max(0, int(round(x1))); iy1 = max(0, int(round(y1)))
        ix2 = min(arr.shape[1], int(round(x2))); iy2 = min(arr.shape[0], int(round(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        sub = arr[iy1:iy2, ix1:ix2].astype(int)
        r, g, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
        target = None
        meeting_cfg = rule.get("meeting_from_bubble") or {}
        meeting_from = set(meeting_cfg.get("from") or [])
        if name in meeting_from:
            blue = ((b - r > 25) & (b - r < 90) & (b - g > 12) & (b - g < 65)
                    & (b > 100) & (r < 140))
            h0 = sub.shape[0]
            white_frac = float((sub.min(axis=2) > 248).mean())
            green_frac = float(((g - r > 20) & (g - b > 20)).mean())
            if (int(blue.sum()) >= int(meeting_cfg.get("min_blue_px", 8000))
                    and h0 >= int(meeting_cfg.get("min_height", 500))
                    and white_frac >= float(meeting_cfg.get("min_white_frac", 0.5))
                    and green_frac <= float(meeting_cfg.get("max_green_frac", 0.2))):
                keywords = meeting_cfg.get("require_keywords") or []
                ok = True
                if keywords:
                    texts = _ocr_crop_texts(rgb_img, entry["box"])
                    joined = "".join(texts).replace(" ", "") if texts is not None else ""
                    ok = any(str(k).replace(" ", "") in joined for k in keywords)
                if ok:
                    target = meeting_cfg.get("to", "tencent_meeting_card")
        if target is None and (name in share_from or name in direct_from):
            # 微信链接蓝（#576B95 风格）：低饱和、偏暗；emoji 眼泪/浅色截图蓝被排除
            blue = ((b - r > 25) & (b - r < 90) & (b - g > 12) & (b - g < 65)
                    & (b > 100) & (r < 140))
            if int(blue.sum()) >= int(min(share_cfg.get("min_blue_px", 300),
                                            direct_cfg.get("min_blue_px", 300))):
                h2, w2 = blue.shape
                rx = float(share_cfg.get("region_x", 0.55))
                ry = float(share_cfg.get("region_y", 0.55))
                br = np.zeros_like(blue)
                br[int(h2 * ry):, int(w2 * rx):] = blue[int(h2 * ry):, int(w2 * rx):]
                if name in share_from and int(br.sum()) >= int(share_cfg.get("min_region_px", 300)):
                    ys, xs = np.where(br)
                    bw = int(xs.max() - xs.min() + 1); bh = int(ys.max() - ys.min() + 1)
                    rgap = int(w2 - 1 - xs.max()); bgap = int(h2 - 1 - ys.max())
                    if (bw <= int(share_cfg.get("max_bbox_width", 200))
                            and int(share_cfg.get("min_bbox_height", 25)) <= bh <= int(share_cfg.get("max_bbox_height", 90))
                            and rgap <= int(share_cfg.get("max_right_gap", 140))
                            and bgap <= int(share_cfg.get("max_bottom_gap", 110))):
                        target = "share_code"
                if target is None and name in direct_from:
                    cols = np.where(blue)[1]
                    if len(cols) and int(cols.max() - cols.min() + 1) >= int(direct_cfg.get("min_bbox_width", 200)):
                        target = "direct_link"
        if target is None and name in map_from:
            kw_ok = False
            if map_cfg.get("keywords"):
                texts = _ocr_crop_texts(rgb_img, entry["box"])
                joined = "".join(texts).replace(" ", "") if texts else ""
                kw_ok = any(str(k).replace(" ", "") in joined for k in map_cfg["keywords"])
            # 只在内容区(y>=pin_y_min)找地图 pin，排除标题栏蓝色“企业微信”图标
            y_off = max(0, int(map_cfg.get("pin_y_min", 264)) - iy1)
            pin_ok = False
            if y_off < sub.shape[0]:
                pr, pg, pb = r[y_off:], g[y_off:], b[y_off:]
                pin = ((pb > 170) & (pb - pr > 80) & (pb - pg > 30)).astype(np.uint8)
                if int(pin.sum()) >= int(map_cfg.get("min_pin_px", 300)) and map_cfg.get("blue_pin", True):
                    pin_ok = _pin_shape_ok(pin, map_cfg, prefix="blue")
                if not pin_ok and map_cfg.get("green_pin", True):
                    gm = ((pg > 140) & (pg - pr > 50) & (pg - pb > 40)).astype(np.uint8)
                    if int(gm.sum()) >= int(map_cfg.get("green_min_px", 1500)):
                        pin_ok = _pin_shape_ok(gm, map_cfg, prefix="green")
            # 彩色缩略图/文章卡容易误触发 pin 形状，这类必须 OCR 命中地图关键词
            req_kw = map_cfg.get("pin_requires_keyword")
            if req_kw is None:
                req_kw = ["bubble_image", "bubble_image_self"]
            if name in set(req_kw) and not kw_ok:
                pin_ok = False
            if kw_ok:
                pin_ok = True
            if pin_ok:
                target = "map_location"
        if target is None:
            continue
        target_name = target + "_self" if str(name).endswith("_self") else target
        new_id = name_to_id.get(target_name)
        if new_id is None:
            continue
        entry["cls_id"] = new_id
        entry["name"] = target_name
        entry["reclassified"] = True
        report["boxes_reclassified"] += 1
        changed = True
    return changed


def _best_ncc(region, tpl_z, tpl_norm):
    """滑窗归一化互相关最大值；region 过小返回 None。"""
    import numpy as np
    from numpy.lib.stride_tricks import sliding_window_view
    if region.shape[0] <= tpl_z.shape[0] or region.shape[1] <= tpl_z.shape[1]:
        return None
    win = sliding_window_view(region, tpl_z.shape)
    wz = win - win.mean(axis=(2, 3), keepdims=True)
    num = (wz * tpl_z).sum(axis=(2, 3))
    den = np.sqrt((wz ** 2).sum(axis=(2, 3))) * tpl_norm
    ncc = np.where(den > 1e-6, num / np.where(den > 1e-6, den, 1.0), -1.0)
    return float(ncc.max())


def review_card_share_icons(records, rule, gray_img, image_name, report, tpl_z, tpl_norm):
    """检查 card_share 左下角是否有链接图标；没有的记入报告供人工判断是否细分分类。"""
    if not rule or not rule.get("enabled", True) or gray_img is None or tpl_z is None:
        return
    import numpy as np
    gray = np.asarray(gray_img).astype(float)
    min_ncc = float(rule.get("min_ncc", 0.6))
    left_span = int(rule.get("region_left", 350))
    bottom_span = int(rule.get("region_bottom", 160))
    for rec in records:
        if rec.get("overlap_dropped") or rec.get("name") not in ("card_share", "card_share_self"):
            continue
        report["card_share_checked"] += 1
        x1, y1, x2, y2 = rec["box"]
        rx1 = max(0, int(round(x1)) + 5)
        rx2 = min(gray.shape[1], int(round(x1)) + left_span)
        ry1 = max(0, int(round(y2)) - bottom_span)
        ry2 = min(gray.shape[0], int(round(y2)) - 5)
        region = gray[ry1:ry2, rx1:rx2] if rx2 > rx1 and ry2 > ry1 else np.zeros((0, 0))
        best = _best_ncc(region, tpl_z, tpl_norm)
        if best is not None and best >= min_ncc:
            continue
        report["card_share_without_icon"].append({
            "image": image_name, "class": rec["name"],
            "box": [round(float(v), 1) for v in rec["box"]],
            "ncc": round(best, 3) if best is not None else None,
        })


def _box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _overlap_ratio(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    smaller = min(_box_area(a), _box_area(b))
    return inter / smaller if smaller > 0 else 0.0


def resolve_overlaps(records, rule, image_name, report, W=None, H=None) -> bool:
    """分类不能叠加：重叠时保留外层/更具体框，丢弃内层/重复框。"""
    if not rule or len(records) < 2:
        return False
    min_overlap = float(rule.get("min_overlap", 0.8))
    generic = set(rule.get("generic_classes") or [])
    protected = set(rule.get("protected_classes") or [])
    changed = False

    def _drop(rec, idx):
        nonlocal changed
        rec["overlap_dropped"] = True
        changed = True
        report["boxes_overlap_dropped"] += 1
        report["items"].append({
            "image": image_name, "class": rec.get("name"),
            "before": [float(v) for v in rec["box"]], "after": None,
            "flag": False, "error": None, "band": None,
            "dropped": True, "reason": "overlap", "overlap_kept": idx,
        })

    # 0) 同名通用气泡框高度重叠（长气泡被拆成两个重叠框）→ 合并成并集
    merge_thr = float(rule.get("same_class_merge_overlap") or 0.0)
    if merge_thr > 0:
        for i, a in enumerate(records):
            if a.get("overlap_dropped") or a.get("name") not in generic:
                continue
            for b in records[i + 1:]:
                if b.get("overlap_dropped") or b.get("name") != a.get("name"):
                    continue
                if _overlap_ratio(a["box"], b["box"]) < merge_thr:
                    continue
                a["box"] = [min(a["box"][0], b["box"][0]), min(a["box"][1], b["box"][1]),
                            max(a["box"][2], b["box"][2]), max(a["box"][3], b["box"][3])]
                if W and H:
                    _recompute_out_line(a, W, H)
                _drop(b, a.get("name"))
                report["boxes_merged"] = report.get("boxes_merged", 0) + 1

    # 0b) bubble_image vs bubble_image_self 同位置重叠：按中心点在半屏左/右决定保留哪一侧
    if rule.get("self_pair_prefer_side"):
        cx = float(rule.get("center_x", 563))
        for i, a in enumerate(records):
            if a.get("overlap_dropped") or not a.get("name"):
                continue
            na = a.get("name")
            for b in records[i + 1:]:
                if b.get("overlap_dropped") or not b.get("name"):
                    continue
                nb = b.get("name")
                if na.endswith("_self") == nb.endswith("_self"):
                    continue
                base_a = na[:-5] if na.endswith("_self") else na
                base_b = nb[:-5] if nb.endswith("_self") else nb
                if base_a != base_b or _overlap_ratio(a["box"], b["box"]) < min_overlap:
                    continue
                center = (a["box"][0] + a["box"][2]) / 2.0
                want_self = center > cx
                a_self = na.endswith("_self")
                if want_self == a_self:
                    _drop(b, na)
                else:
                    _drop(a, nb)
                    break

    # 1) 通用类（bubble_text 等）与更具体类重叠时，丢弃通用类（即使是外层大框）
    for i, rec in enumerate(records):
        if rec.get("overlap_dropped") or rec.get("name") not in generic:
            continue
        for j, other in enumerate(records):
            if i == j or other.get("overlap_dropped") or other.get("name") in generic:
                continue
            if _overlap_ratio(rec["box"], other["box"]) >= min_overlap:
                expand_union = set(rule.get("expand_union_classes") or [])
                if other.get("name") in expand_union:
                    rb = rec["box"]; ob = other["box"]
                    other["box"] = [min(rb[0], ob[0]), min(rb[1], ob[1]),
                                    max(rb[2], ob[2]), max(rb[3], ob[3])]
                    if W and H:
                        _recompute_out_line(other, W, H)
                _drop(rec, other.get("name"))
                break

    # 2) 其余仍重叠的框：按面积从大到小保留（外层优先）
    remaining = [r for r in records if not r.get("overlap_dropped")]
    remaining.sort(key=lambda r: _box_area(r["box"]), reverse=True)
    kept = []
    for rec in remaining:
        winner = next((k for k in kept if _overlap_ratio(rec["box"], k["box"]) >= min_overlap), None)
        # 受保护类不被其它类吞掉；但同名重复框仍要合并去重
        if winner is not None and (rec.get("name") not in protected
                                   or rec.get("name") == winner.get("name")):
            _drop(rec, winner.get("name"))
            continue
        kept.append(rec)
    return changed


def process_labels(images_dir, labels_dir, rules, class_names, apply: bool = False) -> dict:
    """处理 labels 目录：按规则吸附，apply=False 时只统计不写文件。"""
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    resolution = tuple(rules.get("resolution") or ())
    rule_classes = rules.get("classes") or {}
    bands = rules.get("bands") or {}
    threshold = float(rules.get("flag_threshold_px", 12))
    report = {
        "images_scanned": 0,
        "images_skipped_resolution": 0,
        "images_missing_image": 0,
        "boxes_total": 0,
        "boxes_ruled": 0,
        "boxes_flagged": 0,
        "boxes_error": 0,
        "boxes_dropped": 0,
        "boxes_inferred": 0,
        "boxes_reclassified": 0,
        "boxes_spam_dropped": 0,
        "boxes_boundary_clipped": 0,
        "boxes_system_inferred": 0,
        "card_share_checked": 0,
        "card_share_without_icon": [],
        "boxes_overlap_dropped": 0,
        "boxes_merged": 0,
        "malformed_lines": 0,
        "items": [],
    }
    card_cls_rule = rules.get("classify_card") or {}
    image_cards_cfg = rules.get("classify_image_cards") or {}
    card_templates: dict = {}
    if ((card_cls_rule and card_cls_rule.get("enabled", True))
            or (image_cards_cfg and image_cards_cfg.get("enabled", True))):
        try:
            import numpy as np
            for section in ("link", "file", "group_invite"):
                cfg = card_cls_rule.get(section) or {}
                paths = []
                if cfg.get("template"):
                    paths.append(cfg["template"])
                paths.extend(cfg.get("templates") or [])
                arrs = []
                for rel in paths:
                    tp = Path(rel)
                    if not tp.is_absolute():
                        tp = Path(__file__).resolve().parents[1] / tp
                    try:
                        with Image.open(tp) as tim:
                            arrs.append(np.asarray(tim.convert("L")).astype(np.float32))
                    except Exception:
                        continue
                if arrs:
                    card_templates[section] = arrs
        except Exception:
            card_templates = {}
    video_rule = rules.get("classify_video") or {}
    video_template = None
    if video_rule and video_rule.get("enabled", True) and video_rule.get("template"):
        try:
            import numpy as np
            vp = Path(video_rule["template"])
            if not vp.is_absolute():
                vp = Path(__file__).resolve().parents[1] / vp
            with Image.open(vp) as vim:
                video_template = (np.asarray(vim.convert("L")) > 127).astype(np.float32)
        except Exception:
            video_template = None
    transfer_rule = rules.get("classify_transfer") or {}
    transfer_templates: dict = {}
    if transfer_rule and transfer_rule.get("enabled", True):
        try:
            import numpy as np
            for key, cfg_key in (("check", "check_templates"), ("label", "label_templates")):
                arrs = []
                for rel in transfer_rule.get(cfg_key) or []:
                    tp = Path(rel)
                    if not tp.is_absolute():
                        tp = Path(__file__).resolve().parents[1] / tp
                    try:
                        with Image.open(tp) as tim:
                            tarr = np.asarray(tim.convert("RGB")).astype(int)
                        arrs.append((tarr.min(axis=2) > int(transfer_rule.get("white_threshold", 220)))
                                    .astype(np.float32))
                    except Exception:
                        continue
                if arrs:
                    transfer_templates[key] = arrs
        except Exception:
            transfer_templates = {}
    wecom_rule = rules.get("infer_wecom_icon") or {}
    wecom_template = None
    if wecom_rule and wecom_rule.get("enabled", True) and wecom_rule.get("template"):
        try:
            import numpy as np
            wp = Path(wecom_rule["template"])
            if not wp.is_absolute():
                wp = Path(__file__).resolve().parents[1] / wp
            with Image.open(wp) as wim:
                wecom_template = np.asarray(wim.convert("L")).astype(np.float32)
        except Exception:
            wecom_template = None
    card_tpl_z = card_tpl_norm = None
    card_rule = rules.get("card_share_link_icon") or {}
    if card_rule and card_rule.get("enabled", True) and card_rule.get("template"):
        try:
            import numpy as np
            tpath = Path(card_rule["template"])
            if not tpath.is_absolute():
                tpath = Path(__file__).resolve().parents[1] / tpath
            with Image.open(tpath) as tim:
                tarr = np.asarray(tim.convert("L")).astype(float)
            card_tpl_z = tarr - tarr.mean()
            card_tpl_norm = float(np.sqrt((card_tpl_z ** 2).sum()))
        except Exception:
            card_tpl_z = card_tpl_norm = None
    for label_path in sorted(labels_dir.glob("*.txt")):
        img_path = _find_image(images_dir, label_path.stem)
        if img_path is None:
            report["images_missing_image"] += 1
            continue
        row_rules = rules.get("row_merge") or []
        infer_rule = rules.get("infer_name_label") or {}
        sys_overlap_rule = rules.get("filter_system_overlap") or {}
        narrow_sys_rule = rules.get("validate_narrow_system_timestamp") or {}
        expand_sys_rule = rules.get("expand_system_notification") or {}
        classify_rule = rules.get("classify_type") or {}
        card_cls_rule = rules.get("classify_card") or {}
        card_cls_enabled = bool(card_cls_rule) and bool(card_cls_rule.get("enabled", True))
        boundary_rule = rules.get("content_boundary") or {}
        transfer_rule_img = rules.get("classify_transfer") or {}
        sys_rule = rules.get("infer_system_notification") or {}
        sys_enabled = bool(sys_rule) and bool(sys_rule.get("enabled", True))
        transfer_rule_img = rules.get("classify_transfer") or {}
        ga_rule = rules.get("classify_group_announcement") or {}
        ga_infer_rule = rules.get("infer_group_announcement") or {}
        video_rule_img = rules.get("classify_video") or {}
        shot_rule = rules.get("classify_screenshot_bubble") or {}
        voice_text_rule = rules.get("classify_voice_text") or {}
        sticker_rule = rules.get("classify_sticker_bubble") or {}
        sticker_text_rule = rules.get("classify_sticker_text") or {}
        banner_rule = rules.get("classify_notification_banner") or {}
        img_infer_rule = rules.get("infer_image_bubble") or {}
        filter_ga_rule = rules.get("filter_group_announcement") or {}
        redpacket_rule = rules.get("classify_redpacket") or {}
        validate_cls_rule = rules.get("validate_classes") or {}
        image_cards_rule = rules.get("classify_image_cards") or {}
        namecard_rule = rules.get("classify_namecard") or {}
        invite_rule = rules.get("infer_group_invite_card") or {}
        clipped_ts_rule = rules.get("classify_clipped_timestamp") or {}
        avatar_filter_rule = rules.get("filter_avatar") or {}
        title_filter_rule = rules.get("filter_title_bar") or {}
        trunc_ts_rule = rules.get("filter_truncated_timestamps") or {}
        ts_text_rule = rules.get("validate_timestamp_text") or {}
        clipped_bubble_rule = rules.get("classify_clipped_bubble") or {}
        miniprogram_rule = rules.get("classify_miniprogram_card") or {}
        white_bg_rule = rules.get("expand_to_white_bg") or {}
        banner_infer_rule = rules.get("infer_notification_banner") or {}
        trim_name_rule = rules.get("trim_name_label_overlap") or {}
        call_bubble_rule = rules.get("classify_call_record_bubble") or {}
        extra_rgb = (bool(img_infer_rule) and bool(img_infer_rule.get("enabled", True))) or (
            bool(sticker_text_rule) and bool(sticker_text_rule.get("enabled", True))) or (
            bool(filter_ga_rule) and bool(filter_ga_rule.get("enabled", True))) or (
            bool(redpacket_rule) and bool(redpacket_rule.get("enabled", True))) or (
            bool(validate_cls_rule) and bool(validate_cls_rule.get("enabled", True))) or (
            bool(image_cards_rule) and bool(image_cards_rule.get("enabled", True))) or (
            bool(namecard_rule) and bool(namecard_rule.get("enabled", True))) or (
            bool(invite_rule) and bool(invite_rule.get("enabled", True))) or (
            bool(clipped_ts_rule) and bool(clipped_ts_rule.get("enabled", True))) or (
            bool(avatar_filter_rule) and bool(avatar_filter_rule.get("enabled", True))) or (
            bool(call_bubble_rule) and bool(call_bubble_rule.get("enabled", True))) or (
            bool(trunc_ts_rule) and bool(trunc_ts_rule.get("enabled", True))) or (
            bool(voice_text_rule) and bool(voice_text_rule.get("enabled", True))) or (
            bool(transfer_rule_img) and bool(transfer_rule_img.get("enabled", True))) or (
            bool(ga_infer_rule) and bool(ga_infer_rule.get("enabled", True))) or (
            bool(ga_rule) and bool(ga_rule.get("enabled", True))) or (
            bool(banner_rule) and bool(banner_rule.get("enabled", True))) or (
            bool(video_rule_img) and bool(video_rule_img.get("enabled", True))) or (
            bool(shot_rule) and bool(shot_rule.get("enabled", True))) or (
            bool(sticker_rule) and bool(sticker_rule.get("enabled", True))) or (
            (rules.get("validate_timestamp_text") or {}).get("enabled", bool(rules.get("validate_timestamp_text")))) or (
            (rules.get("classify_clipped_bubble") or {}).get("enabled", bool(rules.get("classify_clipped_bubble")))) or (
            (rules.get("infer_notification_banner") or {}).get("enabled", bool(rules.get("infer_notification_banner")))) or (
            (rules.get("classify_miniprogram_card") or {}).get("enabled", bool(rules.get("classify_miniprogram_card")))) or (
            (rules.get("expand_to_white_bg") or {}).get("enabled", bool(rules.get("expand_to_white_bg")))) or (
            (rules.get("validate_narrow_system_timestamp") or {}).get("enabled", bool(rules.get("validate_narrow_system_timestamp")))) or (
            (rules.get("expand_system_notification") or {}).get("enabled", bool(rules.get("expand_system_notification"))))
        card_rule = rules.get("card_share_link_icon") or {}
        card_enabled = bool(card_rule) and bool(card_rule.get("enabled", True))
        need_pixels = any(rule.get("fit_text_right") for rule in row_rules) or (
            bool(infer_rule) and bool(infer_rule.get("enabled", True))) or card_enabled or (
            bool(wecom_rule) and bool(wecom_rule.get("enabled", True)))
        spam_filter_cfg = rules.get("spam_filter") or {}
        need_rgb = (bool(classify_rule) and bool(classify_rule.get("enabled", True))) or card_cls_enabled or sys_enabled or extra_rgb or bool(spam_filter_cfg)
        with Image.open(img_path) as im:
            W, H = im.size
            gray_img = im.convert("L") if need_pixels else None
            rgb_img = im.convert("RGB") if need_rgb else None
        report["images_scanned"] += 1
        if resolution and (W, H) != resolution:
            report["images_skipped_resolution"] += 1
            continue
        lines = label_path.read_text(encoding="utf-8").splitlines()
        entries = _parse_entries(lines, class_names, W, H, report)
        wecom_inferred = infer_wecom_icons(
            entries, wecom_rule, class_names, gray_img, W, H, report, img_path.name,
            template=wecom_template)
        spam_rule = rules.get("spam_filter") or {}
        spammed = apply_spam_filter(entries, spam_rule, img_path.name, report, rgb_img=rgb_img) if spam_rule else False
        ga_filtered = filter_group_announcements(
            entries, filter_ga_rule, class_names, rgb_img, report, img_path.name)
        redpackets = classify_redpackets(
            entries, redpacket_rule, class_names, rgb_img, report)
        reclassified = classify_by_color(entries, classify_rule, class_names, rgb_img, report)
        reclassified = classify_cards(entries, card_cls_rule, class_names, rgb_img, report,
                                      card_templates) or reclassified
        reclassified = classify_card_like_images(
            entries, image_cards_rule, class_names, rgb_img, report, card_templates) or reclassified
        reclassified = classify_transfer_cards(
            entries, transfer_rule_img, class_names, rgb_img, report,
            templates=transfer_templates) or reclassified
        reclassified = classify_voice_texts(
            entries, voice_text_rule, class_names, rgb_img, report) or reclassified
        reclassified = classify_group_announcements(entries, ga_rule, class_names, rgb_img, report) or reclassified
        ga_inferred = infer_group_announcements(
            entries, ga_infer_rule, class_names, rgb_img, report, img_path.name)
        banner_rule = rules.get("classify_notification_banner") or {}
        reclassified = classify_notification_banners(entries, banner_rule, class_names, rgb_img, report) or reclassified
        reclassified = classify_sticker_bubbles(entries, sticker_rule, class_names, rgb_img, report) or reclassified
        reclassified = classify_sticker_texts(entries, sticker_text_rule, class_names, rgb_img, report) or reclassified
        reclassified = classify_namecards(entries, namecard_rule, class_names, rgb_img, report) or reclassified
        reclassified = classify_call_record_bubbles(entries, call_bubble_rule, class_names, rgb_img, report) or reclassified
        reclassified = classify_screenshot_bubbles(entries, shot_rule, class_names, rgb_img, report) or reclassified
        reclassified = classify_videos(entries, video_rule_img, class_names, rgb_img, report,
                                       video_template) or reclassified
        reclassified = classify_clipped_bubbles(
            entries, clipped_bubble_rule, class_names, rgb_img, report) or reclassified
        reclassified = classify_miniprogram_cards(
            entries, miniprogram_rule, class_names, rgb_img, report) or reclassified
        validated = validate_misclassified(
            entries, validate_cls_rule, class_names, rgb_img, report)
        clipped_ts = classify_clipped_timestamps(
            entries, clipped_ts_rule, class_names, rgb_img, report)
        invites = infer_group_invite_cards(
            entries, invite_rule, class_names, rgb_img, report)
        avatars_filtered = filter_blank_avatars(
            entries, avatar_filter_rule, class_names, rgb_img, report, img_path.name,
            class_rules=rule_classes)
        title_filtered = filter_title_bars(entries, title_filter_rule, report, img_path.name)
        sides_fixed = fix_card_sides(entries, rules.get("fix_card_sides") or {}, class_names, report)
        merged = merge_row_boxes(entries, row_rules, img_path.name, report, gray_img=gray_img)
        sys_overlap_dropped = filter_system_overlap(
            entries, sys_overlap_rule, report, img_path.name)
        inferred = infer_missing_name_labels(
            entries, infer_rule, class_names, W, H, gray_img, img_path.name, report,
            rgb_img=rgb_img)
        sys_inferred = infer_system_notifications(entries, sys_rule, class_names, rgb_img, report, img_path.name)
        narrow_sys_ts = validate_narrow_system_timestamps(
            entries, narrow_sys_rule, class_names, rgb_img, report)
        sys_expanded = False
        if expand_sys_rule and expand_sys_rule.get("enabled", True):
            sys_expanded = expand_system_notification(entries, expand_sys_rule, rgb_img, report)
        records = []  # str（原样保留的行）或 box record dict
        changed = (spammed or reclassified or merged or inferred or sys_inferred
                   or sys_overlap_dropped or narrow_sys_ts or sys_expanded
                   or ga_inferred or wecom_inferred or sides_fixed
                   or ga_filtered or validated or redpackets or clipped_ts or invites
                   or avatars_filtered or title_filtered)
        # 存在群公告条时，内容上边界下移到群公告条下方（标题栏分隔线随之下移）
        eff_boundary_rule = boundary_rule
        if (boundary_rule and boundary_rule.get("enabled", True)
                and boundary_rule.get("y_min_group_announcement") is not None
                and any((not e.get("malformed")) and (not e.get("merged"))
                        and e.get("name") == "group_announcement" for e in entries)):
            eff_boundary_rule = dict(boundary_rule)
            eff_boundary_rule["y_min"] = max(
                float(boundary_rule.get("y_min", 264)),
                float(boundary_rule["y_min_group_announcement"]))
            eff_boundary_rule["exclude"] = sorted(
                set(boundary_rule.get("exclude") or []) | {"group_announcement"})
        banner_inferred = infer_notification_banners(
            entries, banner_infer_rule, class_names, rgb_img, report, eff_boundary_rule)
        if banner_inferred:
            changed = True
        ts_text_validated = validate_timestamp_texts(
            entries, ts_text_rule, class_names, rgb_img, report)
        if ts_text_validated:
            changed = True
        trunc_ts = filter_truncated_timestamps(
            entries, trunc_ts_rule, class_names, rgb_img, report,
            eff_boundary_rule, img_path.name)
        if trunc_ts:
            changed = True
        for entry in entries:
            if entry.get("malformed"):
                records.append(entry["raw"])
                continue
            if entry.get("merged"):
                continue
            line = entry["raw"]
            cls_id = entry["cls_id"]
            name = entry["name"]
            x1, y1, x2, y2 = entry["box"]
            report["boxes_total"] += 1
            pre_band = check_band((x1, y1, x2, y2), bands)
            if pre_band is not None and name not in ("title_bar", "wecom_icon", "unread_badge"):
                report["boxes_dropped"] += 1
                report["items"].append({
                    "image": img_path.name, "class": name,
                    "before": [x1, y1, x2, y2], "after": None,
                    "flag": False, "error": None,
                    "band": pre_band, "dropped": True,
                })
                changed = True
                continue
            rule = rule_classes.get(name) if name is not None else None
            if rule and "max_center_offset" in rule:
                target_cx = float(rule.get("center_x", W / 2.0))
                offset = abs((x1 + x2) / 2.0 - target_cx)
                if offset > float(rule["max_center_offset"]):
                    report["boxes_dropped"] += 1
                    report["items"].append({
                        "image": img_path.name, "class": name,
                        "before": [x1, y1, x2, y2], "after": None,
                        "flag": False, "error": None, "band": None,
                        "dropped": True, "reason": "not_centered",
                        "center_offset": offset,
                    })
                    changed = True
                    continue
            clipped_box, clipped = _clip_to_content_boundary(name, [x1, y1, x2, y2], eff_boundary_rule)
            if clipped:
                x1, y1, x2, y2 = clipped_box
                entry["box"] = clipped_box
                report["boxes_boundary_clipped"] += 1
                changed = True
            if not rule:
                out_line = line
                if (clipped or entry.get("reclassified") or entry.get("inferred")
                        or entry.get("inferred_system") or entry.get("inferred_banner")):
                    nxc = (x1 + x2) / 2 / W
                    nyc = (y1 + y2) / 2 / H
                    nw = (x2 - x1) / W
                    nh = (y2 - y1) / H
                    out_line = f"{cls_id} {nxc:.6f} {nyc:.6f} {nw:.6f} {nh:.6f}"
                records.append({"cls_id": cls_id, "name": name, "box": [x1, y1, x2, y2],
                                "out_line": out_line})
                continue
            report["boxes_ruled"] += 1
            boundary_y = (float(eff_boundary_rule.get("y_min", 264))
                          if eff_boundary_rule and eff_boundary_rule.get("enabled", True) else None)
            boundary_bottom_y = (float(eff_boundary_rule.get("y_max", 2141))
                                 if eff_boundary_rule and eff_boundary_rule.get("enabled", True)
                                 and eff_boundary_rule.get("y_max") is not None else None)
            newbox, err = apply_rule(rule, (x1, y1, x2, y2), W, H,
                                     boundary_y=boundary_y, boundary_bottom_y=boundary_bottom_y)
            if err:
                report["boxes_error"] += 1
                report["items"].append({
                    "image": img_path.name, "class": name,
                    "before": [x1, y1, x2, y2], "after": None,
                    "flag": False, "error": err,
                    "band": check_band((x1, y1, x2, y2), bands),
                })
                changed = True
                continue
            nbx1, nby1, nbx2, nby2 = newbox
            clipped_box, clipped = _clip_to_content_boundary(name, [nbx1, nby1, nbx2, nby2], eff_boundary_rule)
            if clipped:
                nbx1, nby1, nbx2, nby2 = clipped_box
                entry["box"] = clipped_box
                report["boxes_boundary_clipped"] += 1
                changed = True
            delta = max(abs(nbx1 - x1), abs(nby1 - y1), abs(nbx2 - x2), abs(nby2 - y2))
            flag = delta > threshold
            if flag:
                report["boxes_flagged"] += 1
            band = check_band((nbx1, nby1, nbx2, nby2), bands)
            drop = band is not None and name not in ("title_bar", "wecom_icon", "unread_badge")
            report["items"].append({
                "image": img_path.name, "class": name,
                "before": [x1, y1, x2, y2], "after": [nbx1, nby1, nbx2, nby2],
                "flag": flag, "error": None,
                "band": band, "dropped": drop,
            })
            if drop:
                report["boxes_dropped"] += 1
                changed = True
                continue
            nxc = (nbx1 + nbx2) / 2 / W
            nyc = (nby1 + nby2) / 2 / H
            nw = (nbx2 - nbx1) / W
            nh = (nby2 - nby1) / H
            records.append({
                "cls_id": cls_id, "name": name, "box": [nbx1, nby1, nbx2, nby2],
                "out_line": f"{cls_id} {nxc:.6f} {nyc:.6f} {nw:.6f} {nh:.6f}",
            })
            changed = True
        box_records = [r for r in records if isinstance(r, dict)]
        img_inferred_records = infer_image_bubbles(
            box_records, img_infer_rule, class_names, rgb_img, W, H,
            eff_boundary_rule, report, img_path.name)
        if img_inferred_records:
            # 自动补出的 bubble_image 可能是文件卡片/文章链接卡片，再做一次模板细分
            classify_card_like_images(
                img_inferred_records, image_cards_rule, class_names, rgb_img,
                report, card_templates)
            for rec in img_inferred_records:
                rx1, ry1, rx2, ry2 = rec["box"]
                rec["out_line"] = (
                    f"{rec['cls_id']} {(rx1 + rx2) / 2 / W:.6f} {(ry1 + ry2) / 2 / H:.6f} "
                    f"{(rx2 - rx1) / W:.6f} {(ry2 - ry1) / H:.6f}")
            box_records.extend(img_inferred_records)
            records.extend(img_inferred_records)
            changed = True
        for rec in box_records:
            rec["_W"] = W; rec["_H"] = H
        if reclassify_map_cards_records(
                box_records, classify_rule, class_names, rgb_img, report, img_path.name):
            changed = True
        if white_bg_rule and white_bg_rule.get("enabled", True):
            wb_rule = dict(white_bg_rule); wb_rule["_rgb"] = rgb_img
            if expand_to_white_bg_records(box_records, wb_rule, report, W, H, img_path.name):
                changed = True
        if trim_name_label_overlaps_records(
                box_records, trim_name_rule, report, W, H, img_path.name):
            changed = True
        if resolve_overlaps(box_records, rules.get("overlap_resolve"), img_path.name, report,
                            W, H):
            changed = True
        review_card_share_icons(box_records, card_rule, gray_img, img_path.name, report,
                                card_tpl_z, card_tpl_norm)
        out_lines = []
        for rec in records:
            if isinstance(rec, str):
                out_lines.append(rec)
            elif not rec.get("overlap_dropped"):
                out_lines.append(rec["out_line"])
        if apply and changed:
            label_path.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    return report


def apply_rule(rule, box, img_w, img_h, boundary_y=None, boundary_bottom_y=None):
    """按规则吸附像素框 (x1,y1,x2,y2)；返回 (新框, None) 或 (None, 错误)。"""
    x1, y1, x2, y2 = box
    at_top_boundary = boundary_y is not None and y1 <= boundary_y + 1.0
    at_bottom_boundary = boundary_bottom_y is not None and y2 >= boundary_bottom_y - 1.0
    if "box" in rule:
        x1, y1, x2, y2 = (float(v) for v in rule["box"])
    else:
        if "x1" in rule:
            x1 = float(rule["x1"])
        if "x2" in rule:
            x2 = float(rule["x2"])
        if "width" in rule:
            w = float(rule["width"])
            if "x1" in rule:
                x2 = x1 + w
            elif "x2" in rule:
                x1 = x2 - w
            else:
                x2 = x1 + w
        if "height" in rule and not at_top_boundary and not at_bottom_boundary:
            cy = (y1 + y2) / 2.0
            y1 = cy - float(rule["height"]) / 2.0
            y2 = cy + float(rule["height"]) / 2.0
        if "height_ladder" in rule and not at_top_boundary and not at_bottom_boundary:
            cur = y2 - y1
            target = min(rule["height_ladder"], key=lambda v: abs(v - cur))
            max_delta = rule.get("max_height_delta")
            if max_delta is None or abs(float(target) - cur) <= float(max_delta):
                cy = (y1 + y2) / 2.0
                y1 = cy - float(target) / 2.0
                y2 = cy + float(target) / 2.0
        if "center_x" in rule:
            dx = float(rule["center_x"]) - (x1 + x2) / 2.0
            x1 += dx
            x2 += dx
    x1 = max(0.0, min(float(img_w), x1))
    x2 = max(0.0, min(float(img_w), x2))
    y1 = max(0.0, min(float(img_h), y1))
    y2 = max(0.0, min(float(img_h), y2))
    if x2 <= x1 or y2 <= y1:
        return None, "invalid box after snap"
    return (x1, y1, x2, y2), None


def check_band(box, bands):
    """检查框是否落在固定带内；返回 "status" / "top" / "input" / None。"""
    if not bands:
        return None
    status = bands.get("status") or {}
    if "y_max" in status:
        y_max = float(status["y_max"])
        if status.get("fully_above"):
            if box[3] <= y_max:
                return "status"
        elif box[1] < y_max:
            return "status"
    top = bands.get("top") or {}
    if "y_max" in top:
        y_max = float(top["y_max"])
        if top.get("fully_above"):
            # 只有整个框都在分隔线以上才丢弃（跨分隔线的首条消息保留）
            if box[3] <= y_max:
                return "top"
        elif box[1] < y_max:
            return "top"
    inp = bands.get("input") or {}
    if "y_min" in inp:
        y_min = float(inp["y_min"])
        if inp.get("fully_below"):
            if box[1] >= y_min:
                return "input"
        elif box[3] > y_min:
            return "input"
    return None


def build_summary(items):
    """按类汇总 items：{"class": {"n", "flagged"}}。"""
    summary = {}
    for item in items:
        cls = item.get("class")
        entry = summary.setdefault(cls, {"n": 0, "flagged": 0})
        entry["n"] += 1
        if item.get("flag"):
            entry["flagged"] += 1
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="微信标注几何吸附（geometry snap）")
    parser.add_argument("--images", required=True, help="图片目录")
    parser.add_argument("--labels", required=True, help="YOLO 标签目录")
    parser.add_argument("--rules", default="layout_rules.yaml", help="规则文件")
    parser.add_argument("--dataset-yaml", default="dataset/wechat.yaml", help="类别名 yaml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="写回标签（默认 dry-run）")
    mode.add_argument("--dry-run", action="store_true", help="只报告不写文件（默认行为）")
    parser.add_argument("--report", default=None, help="JSON 报告路径")
    args = parser.parse_args(argv)
    try:
        rules = load_rules(Path(args.rules))
        class_names = load_class_names(Path(args.dataset_yaml))
        report = process_labels(Path(args.images), Path(args.labels), rules, class_names, apply=args.apply)
        report["summary"] = build_summary(report["items"])
        print(
            f"[snap] images={report['images_scanned']} boxes={report['boxes_total']} "
            f"ruled={report['boxes_ruled']} flagged={report['boxes_flagged']} "
            f"dropped={report['boxes_dropped']} errors={report['boxes_error']}"
        )
        if args.report:
            Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"[snap] error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
