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
            head = p.stem.split("_", 1)[0]
            if head.isdigit():
                nums.append(int(head))
    return (max(nums) + 1) if nums else 1
