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


def infer_chat_type(label_path: Path, image_path: Path, class_names: dict[int, str]) -> str:
    """返回 "group" 或 "single"。

    特征：
    - 发送者昵称：有 name_label → 群聊
    - 头像：去重后的头像图案 ≥2 种 → 群聊
    """
    name_label = 0
    avatar_sigs: set[str] = set()
    with Image.open(image_path) as im:
        W, H = im.size
        for line in Path(label_path).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                cls_id = int(parts[0])
                xc, yc, w, h = (float(v) for v in parts[1:])
            except ValueError:
                continue
            name = class_names.get(cls_id)
            if name == "name_label":
                name_label += 1
            elif name in AVATAR_CLASSES:
                sig = _avatar_sig(im, ((xc - w / 2) * W, (yc - h / 2) * H,
                                       (xc + w / 2) * W, (yc + h / 2) * H))
                if sig:
                    avatar_sigs.add(sig)
    if name_label > 0 or len(avatar_sigs) >= 2:
        return "group"
    return "single"
