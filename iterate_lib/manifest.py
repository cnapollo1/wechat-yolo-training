"""轮次清单（rounds/round-NN/manifest.json）读写。"""

from __future__ import annotations

import json
from pathlib import Path


def round_dir(root: Path, n: int) -> Path:
    return Path(root) / "rounds" / f"round-{n:02d}"


def _manifest_path(root: Path, n: int) -> Path:
    return round_dir(root, n) / "manifest.json"


def load_manifest(root: Path, n: int) -> dict | None:
    path = _manifest_path(root, n)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(root: Path, n: int, data: dict) -> Path:
    path = _manifest_path(root, n)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def next_round_number(root: Path) -> int:
    rounds = Path(root) / "rounds"
    nums: list[int] = []
    if rounds.exists():
        for d in rounds.iterdir():
            if d.is_dir() and d.name.startswith("round-"):
                try:
                    nums.append(int(d.name.split("-", 1)[1]))
                except ValueError:
                    continue
    return (max(nums) + 1) if nums else 1


def latest_round_number(root: Path) -> int | None:
    """最大的、已存在 manifest.json 的轮次号（无则 None）。"""
    rounds = Path(root) / "rounds"
    nums: list[int] = []
    if rounds.exists():
        for d in rounds.iterdir():
            if d.is_dir() and d.name.startswith("round-") and (d / "manifest.json").exists():
                try:
                    nums.append(int(d.name.split("-", 1)[1]))
                except ValueError:
                    continue
    return max(nums) if nums else None
