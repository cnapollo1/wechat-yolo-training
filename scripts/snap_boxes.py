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
        "boxes_merged": 0,
        "malformed_lines": 0,
        "items": [],
    }
    for label_path in sorted(labels_dir.glob("*.txt")):
        img_path = _find_image(images_dir, label_path.stem)
        if img_path is None:
            report["images_missing_image"] += 1
            continue
        row_rules = rules.get("row_merge") or []
        need_pixels = any(rule.get("fit_text_right") for rule in row_rules)
        with Image.open(img_path) as im:
            W, H = im.size
            gray_img = im.convert("L") if need_pixels else None
        report["images_scanned"] += 1
        if resolution and (W, H) != resolution:
            report["images_skipped_resolution"] += 1
            continue
        lines = label_path.read_text(encoding="utf-8").splitlines()
        entries = _parse_entries(lines, class_names, W, H, report)
        merged = merge_row_boxes(entries, row_rules, img_path.name, report, gray_img=gray_img)
        out_lines = []
        changed = merged
        for entry in entries:
            if entry.get("malformed"):
                out_lines.append(entry["raw"])
                continue
            if entry.get("merged"):
                continue
            line = entry["raw"]
            cls_id = entry["cls_id"]
            name = entry["name"]
            x1, y1, x2, y2 = entry["box"]
            report["boxes_total"] += 1
            pre_band = check_band((x1, y1, x2, y2), bands)
            if pre_band is not None and name != "title_bar":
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
            if not rule:
                out_lines.append(line)
                continue
            report["boxes_ruled"] += 1
            newbox, err = apply_rule(rule, (x1, y1, x2, y2), W, H)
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
            delta = max(abs(nbx1 - x1), abs(nby1 - y1), abs(nbx2 - x2), abs(nby2 - y2))
            flag = delta > threshold
            if flag:
                report["boxes_flagged"] += 1
            band = check_band((nbx1, nby1, nbx2, nby2), bands)
            drop = band is not None and name != "title_bar"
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
            out_lines.append(f"{cls_id} {nxc:.6f} {nyc:.6f} {nw:.6f} {nh:.6f}")
            changed = True
        if apply and changed:
            label_path.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    return report


def apply_rule(rule, box, img_w, img_h):
    """按规则吸附像素框 (x1,y1,x2,y2)；返回 (新框, None) 或 (None, 错误)。"""
    x1, y1, x2, y2 = box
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
        if "height" in rule:
            cy = (y1 + y2) / 2.0
            y1 = cy - float(rule["height"]) / 2.0
            y2 = cy + float(rule["height"]) / 2.0
        if "height_ladder" in rule:
            cur = y2 - y1
            target = min(rule["height_ladder"], key=lambda v: abs(v - cur))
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
    if "y_max" in status and box[1] < float(status["y_max"]):
        return "status"
    top = bands.get("top") or {}
    if "y_max" in top and box[1] < float(top["y_max"]):
        return "top"
    inp = bands.get("input") or {}
    if "y_min" in inp and box[3] > float(inp["y_min"]):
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
