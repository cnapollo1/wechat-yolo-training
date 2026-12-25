"""群聊 / 单聊判定：发送者昵称（name_label）+ 头像（去重后 ≥2 种）。"""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image

AVATAR_CLASSES = ("avatar_other", "avatar_self")


def _avatar_sig(im, box) -> str | None:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    crop = im.crop((max(0, x1), max(0, y1), min(im.width, x2), min(im.height, y2)))
    if crop.width <= 0 or crop.height <= 0:
        return None
    return hashlib.md5(crop.convert("L").resize((16, 16)).tobytes()).hexdigest()


def _infer_from_pixel_entries(entries, im: Image.Image,
                              class_names: dict[int, str]) -> str:
    """根据像素框条目 {"cls": id, "box": [x1,y1,x2,y2]} 判定群聊/单聊。"""
    name_label = 0
    avatar_sigs: set[str] = set()
    for entry in entries:
        cls_id = entry.get("cls")
        if cls_id is None:
            cls_id = entry.get("cls_id")
        box = entry.get("box") or entry.get("xyxy")
        if cls_id is None or box is None:
            continue
        name = class_names.get(int(cls_id))
        if name == "name_label":
            name_label += 1
        elif name in AVATAR_CLASSES:
            sig = _avatar_sig(im, box)
            if sig:
                avatar_sigs.add(sig)
    if name_label > 0 or len(avatar_sigs) >= 2:
        return "group"
    return "single"


def infer_chat_type_from_boxes(entries, image_path: Path,
                               class_names: dict[int, str]) -> str:
    """无标签场景：根据模型预测框（cls + 像素 box）判定群聊/单聊。"""
    with Image.open(image_path) as im:
        return _infer_from_pixel_entries(entries, im, class_names)


def infer_chat_type(label_path: Path, image_path: Path, class_names: dict[int, str]) -> str:
    """返回 "group" 或 "single"。

    特征：
    - 发送者昵称：有 name_label → 群聊
    - 头像：去重后的头像图案 ≥2 种 → 群聊
    """
    with Image.open(image_path) as im:
        W, H = im.size
        entries = []
        for line in Path(label_path).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                cls_id = int(parts[0])
                xc, yc, w, h = (float(v) for v in parts[1:])
            except ValueError:
                continue
            entries.append({
                "cls": cls_id,
                "box": [(xc - w / 2) * W, (yc - h / 2) * H,
                        (xc + w / 2) * W, (yc + h / 2) * H],
            })
        return _infer_from_pixel_entries(entries, im, class_names)
