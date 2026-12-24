#!/usr/bin/env python3
"""微信标注几何吸附（geometry snap）：按 layout_rules.yaml 吸附 YOLO 标签。"""

from __future__ import annotations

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


def process_labels(images_dir, labels_dir, rules, class_names, apply: bool = False) -> dict:
    """处理 labels 目录：按规则吸附，apply=False 时只统计不写文件。"""
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    resolution = tuple(rules.get("resolution") or ())
    rule_classes = rules.get("classes") or {}
    threshold = float(rules.get("flag_threshold_px", 12))
    report = {
        "images_scanned": 0,
        "images_skipped_resolution": 0,
        "images_missing_image": 0,
        "boxes_total": 0,
        "boxes_ruled": 0,
        "boxes_flagged": 0,
        "boxes_error": 0,
        "malformed_lines": 0,
        "items": [],
    }
    for label_path in sorted(labels_dir.glob("*.txt")):
        img_path = _find_image(images_dir, label_path.stem)
        if img_path is None:
            report["images_missing_image"] += 1
            continue
        with Image.open(img_path) as im:
            W, H = im.size
        report["images_scanned"] += 1
        if resolution and (W, H) != resolution:
            report["images_skipped_resolution"] += 1
            continue
        lines = label_path.read_text(encoding="utf-8").splitlines()
        out_lines = []
        changed = False
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                report["malformed_lines"] += 1
                out_lines.append(line)
                continue
            try:
                cls_id = int(parts[0])
                xc, yc, w, h = (float(v) for v in parts[1:])
            except ValueError:
                report["malformed_lines"] += 1
                out_lines.append(line)
                continue
            report["boxes_total"] += 1
            name = class_names.get(cls_id)
            rule = rule_classes.get(name) if name is not None else None
            if not rule:
                out_lines.append(line)
                continue
            report["boxes_ruled"] += 1
            x1 = (xc - w / 2) * W
            y1 = (yc - h / 2) * H
            x2 = (xc + w / 2) * W
            y2 = (yc + h / 2) * H
            newbox, err = apply_rule(rule, (x1, y1, x2, y2), W, H)
            if err:
                report["boxes_error"] += 1
                report["items"].append({
                    "image": img_path.name, "class": name,
                    "before": [x1, y1, x2, y2], "after": None,
                    "flag": False, "error": err,
                })
                changed = True
                continue
            nbx1, nby1, nbx2, nby2 = newbox
            delta = max(abs(nbx1 - x1), abs(nby1 - y1), abs(nbx2 - x2), abs(nby2 - y2))
            flag = delta > threshold
            if flag:
                report["boxes_flagged"] += 1
            report["items"].append({
                "image": img_path.name, "class": name,
                "before": [x1, y1, x2, y2], "after": [nbx1, nby1, nbx2, nby2],
                "flag": flag, "error": None,
            })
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
