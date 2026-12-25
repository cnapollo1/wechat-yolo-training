"""群聊 / 单聊判定：发送者昵称（name_label）+ 头像（去重后 ≥2 种）。"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

# 只用「对方头像」去重判断群聊：单聊里自己和对方的头像本来就不同，不能算两种发送者
AVATAR_CLASSES = ("avatar_other",)


AVATAR_DIFF_THRESHOLD = 20.0


def _avatar_vec(im, box) -> bytes | None:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    crop = im.crop((max(0, x1), max(0, y1), min(im.width, x2), min(im.height, y2)))
    if crop.width <= 0 or crop.height <= 0:
        return None
    return crop.convert("L").resize((16, 16)).tobytes()


def _avatar_dist(a: bytes, b: bytes) -> float:
    if len(a) != len(b) or not a:
        return 255.0
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def _infer_from_pixel_entries(entries, im: Image.Image,
                              class_names: dict[int, str]) -> str:
    """根据像素框条目 {"cls": id, "box": [x1,y1,x2,y2]} 判定群聊/单聊。"""
    name_label = 0
    avatar_reps: list[bytes] = []
    half_w = im.width / 2.0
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
            # 只看左侧对方头像：自己头像在右侧，模型偶发把 avatar_self 误判成 avatar_other
            if (float(box[0]) + float(box[2])) / 2.0 >= half_w:
                continue
            conf = float(entry.get("conf", 1.0))
            if conf < 0.5:
                continue
            bw, bh = float(box[2]) - float(box[0]), float(box[3]) - float(box[1])
            if bh <= 0 or not (0.85 <= bw / bh <= 1.15):
                continue
            vec = _avatar_vec(im, box)
            if vec and all(_avatar_dist(vec, rep) > AVATAR_DIFF_THRESHOLD for rep in avatar_reps):
                avatar_reps.append(vec)
    if name_label > 0 or len(avatar_reps) >= 2:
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
    - 对方头像：去重后的对方头像图案 ≥2 种 → 群聊（不含自己的头像）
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
