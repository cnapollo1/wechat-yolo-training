"""merge 子命令：校验、去重、入库到 dataset train。"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

from . import config, dataset, manifest

ROOT = config.ROOT


def validate_label_file(path: Path, nc: int, eps: float = 1e-4) -> tuple[bool, str]:
    """校验 YOLO label 文件；返回 (ok, reason)。eps 容忍 6 位小数舍入导致的贴边误差。"""
    if not path.exists():
        return False, "missing label"
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        parts = ln.split()
        if len(parts) != 5:
            return False, f"malformed line: {ln[:40]}"
        try:
            cls_id = int(parts[0])
            xc, yc, w, h = (float(v) for v in parts[1:])
        except ValueError:
            return False, "non-numeric line"
        if cls_id < 0 or cls_id >= nc:
            return False, f"class out of range: {cls_id}"
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
            return False, "center out of range"
        if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            return False, "size out of range"
        if (xc - w / 2 < -eps or xc + w / 2 > 1 + eps
                or yc - h / 2 < -eps or yc + h / 2 > 1 + eps):
            return False, "box out of bounds"
    return True, ""


def _existing_hashes(root: Path, cfg: dict) -> set[str]:
    hashes: set[str] = set()
    for key in ("train_images", "val_images"):
        d = root / cfg[key]
        if d.exists():
            for p in dataset.list_images(d):
                hashes.add(dataset.md5_file(p))
    return hashes


def merge_round(root: Path = ROOT, round_no: int | None = None) -> dict:
    root = Path(root)
    cfg = config.load_config(root)
    if round_no is None:
        round_no = manifest.latest_round_number(root)
        if round_no is None:
            raise ValueError("没有可用的 round manifest，请先 select")
    m = manifest.load_manifest(root, round_no)
    if m is None:
        raise ValueError(f"round {round_no} 没有 manifest")
    state = m.get("state")
    if state in ("merged", "trained"):
        return m
    if state != "prelabeled":
        raise ValueError(f"round {round_no} state={state}，需要 prelabeled 才能 merge")

    names = config.load_class_names(root / cfg["dataset_yaml"])
    nc = len(names)
    pending = manifest.round_dir(root, round_no) / "pending"
    images = dataset.list_images(pending / "images")
    labels_dir = pending / "labels"

    existing = _existing_hashes(root, cfg)
    train_img_dir = root / cfg["train_images"]
    train_lbl_dir = root / cfg["train_labels"]
    train_img_dir.mkdir(parents=True, exist_ok=True)
    train_lbl_dir.mkdir(parents=True, exist_ok=True)

    seq = dataset.next_seq(train_img_dir)
    added: list[str] = []
    skipped_duplicate = 0
    rejected: list[dict] = []

    for img in images:
        label_path = labels_dir / f"{img.stem}.txt"
        ok, reason = validate_label_file(label_path, nc)
        if not ok:
            rejected.append({"name": img.name, "reason": reason})
            continue
        digest = dataset.md5_file(img)
        if digest in existing:
            skipped_duplicate += 1
            continue
        new_stem = f"r{round_no:02d}_{seq:05d}_train_{img.stem}"
        shutil.copy2(img, train_img_dir / f"{new_stem}{img.suffix.lower()}")
        shutil.copy2(label_path, train_lbl_dir / f"{new_stem}.txt")
        existing.add(digest)
        added.append(f"{new_stem}{img.suffix.lower()}")
        seq += 1

    m["merge"] = {
        "added": len(added),
        "skipped_duplicate": skipped_duplicate,
        "rejected": rejected,
        "files": added,
        "next_seq": seq,
        "at": datetime.now().isoformat(timespec="seconds"),
    }
    m["state"] = "merged"
    manifest.save_manifest(root, round_no, m)
    rdir = manifest.round_dir(root, round_no)
    (rdir / "merge_rejected.json").write_text(
        json.dumps(rejected, ensure_ascii=False, indent=2), encoding="utf-8")
    return m
