"""select 子命令：硬图选择（打分 → 取 top-N → 复制到 pending）。"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

from . import config, dataset, manifest

ROOT = config.ROOT


def _state_path(root: Path) -> Path:
    return Path(root) / "pool" / "state.json"


def load_state(root: Path) -> dict:
    path = _state_path(root)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("processed", [])
        data.setdefault("rejected", [])
        return data
    return {"processed": [], "rejected": []}


def save_state(root: Path, state: dict) -> None:
    path = _state_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _default_scorer(root: Path, cfg: dict):
    """延迟加载真实模型 / OCR 的评分器（需 Task 4 的 scoring.score_image）。"""
    cache = {"model": None, "ocr": None}

    def _score(image_path: Path):
        from .scoring import score_image

        if cache["model"] is None:
            from ultralytics import YOLO
            from rapidocr_onnxruntime import RapidOCR

            weights = Path(root) / cfg["current_model"]
            if not weights.exists():
                raise FileNotFoundError(f"模型权重不存在: {weights}")
            cache["model"] = YOLO(str(weights))
            cache["ocr"] = RapidOCR()
        return score_image(image_path, cache["model"], cache["ocr"], cfg["select"])

    return _score


def select_round(root: Path = ROOT, round_no: int | None = None,
                 batch_size: int | None = None, rare: bool = False,
                 scorer=None) -> dict:
    """选本轮硬图并复制到 rounds/round-NN/pending/images。"""
    root = Path(root)
    cfg = config.load_config(root)
    if round_no is None:
        round_no = manifest.next_round_number(root)

    existing = manifest.load_manifest(root, round_no)
    if existing is not None:
        return existing

    pool_dir = root / cfg["pool_raw"]
    images = dataset.list_images(pool_dir)
    state = load_state(root)
    skip = set(state.get("processed", [])) | set(state.get("rejected", []))

    if scorer is None:
        scorer = _default_scorer(root, cfg)

    candidates = []
    for img in images:
        digest = dataset.md5_file(img)
        if digest in skip:
            continue
        signals, score = scorer(img)
        candidates.append({
            "src": str(img), "score": float(score), "signals": signals, "_hash": digest,
        })

    if rare:
        candidates.sort(key=lambda c: (c["signals"].get("rare_hits", 0), c["score"]), reverse=True)
    else:
        candidates.sort(key=lambda c: c["score"], reverse=True)

    n = int(batch_size if batch_size is not None else cfg["select"]["batch_size"])
    selected = candidates[:n]

    pending_images = manifest.round_dir(root, round_no) / "pending" / "images"
    pending_images.mkdir(parents=True, exist_ok=True)
    for c in selected:
        shutil.copy2(c["src"], pending_images / Path(c["src"]).name)

    m = {
        "round": round_no,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "state": "selected",
        "base_model": cfg["current_model"],
        "select": {
            "batch_size": n,
            "pool_size": len(images),
            "selected": [
                {"src": c["src"], "score": c["score"], "signals": c["signals"]}
                for c in selected
            ],
        },
    }
    manifest.save_manifest(root, round_no, m)
    for c in selected:
        state["processed"].append(c["_hash"])
    save_state(root, state)
    return m
