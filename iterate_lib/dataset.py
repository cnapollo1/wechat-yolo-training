"""dataset 文件工具（图片列表 / 哈希 / 序号）。"""

from __future__ import annotations

import hashlib
from pathlib import Path

IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def list_images(directory: Path) -> list[Path]:
    d = Path(directory)
    if not d.exists():
        return []
    return sorted(
        p for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def find_image(directory: Path, stem: str) -> Path | None:
    d = Path(directory)
    for ext in IMAGE_EXTS:
        p = d / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def md5_file(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def next_seq(train_images: Path) -> int:
    d = Path(train_images)
    nums: list[int] = []
    if d.exists():
        for p in d.iterdir():
            if not p.is_file():
                continue
            parts = p.stem.split("_")
            head = parts[0]
            if head.isdigit():
                nums.append(int(head))
            elif (len(parts) > 1 and len(head) == 3 and head[0] == "r"
                  and head[1:].isdigit() and parts[1].isdigit()):
                # 新命名：r<轮次>_<序号>_train_<原名>
                nums.append(int(parts[1]))
    return (max(nums) + 1) if nums else 1


def image_size(path: Path) -> tuple[int, int] | None:
    """读取图片尺寸；不是有效图片返回 None。"""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return tuple(im.size)
    except Exception:
        return None


def matches_data_rule(path: Path, data_cfg: dict | None) -> bool:
    """按 data 规则筛选图片；only_ios 时只保留 iPhone 截屏分辨率。"""
    if not data_cfg or not data_cfg.get("only_ios"):
        return True
    res = tuple(data_cfg.get("ios_resolution") or (1126, 2436))
    return image_size(path) == res


def list_images_for_config(directory: Path, data_cfg: dict | None) -> list[Path]:
    return [p for p in list_images(directory) if matches_data_rule(p, data_cfg)]
