#!/usr/bin/env python3
"""微信标注几何吸附（geometry snap）：按 layout_rules.yaml 吸附 YOLO 标签。"""

from __future__ import annotations

from pathlib import Path

import yaml


def load_rules(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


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
