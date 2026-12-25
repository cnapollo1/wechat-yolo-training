"""select 子命令：硬图选择（打分 → 取 top-N → 复制到 pending）。"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

from . import config, dataset, manifest, pool_index

ROOT = config.ROOT
BOUNDARY_LAYOUT_KEYS = pool_index.BOUNDARY_LAYOUT_KEYS


def bucket_for_tags(tags: dict | None, rare_classes) -> str:
    """给候选分配唯一分层桶：rare > boundary > single/group > other。"""
    tags = tags or {}
    scenes = set(tags.get("scenes") or [])
    if scenes & set(rare_classes or []):
        return "rare"
    layout = tags.get("layout") or {}
    if any(layout.get(k) for k in BOUNDARY_LAYOUT_KEYS):
        return "boundary"
    chat_type = tags.get("chat_type")
    if chat_type in ("single", "group"):
        return chat_type
    return "other"


def allocate_slots(batch_size: int, quotas: dict) -> dict[str, int]:
    """最大余数法把 batch_size 按配额分成整数槽位；配额会被归一化。"""
    if batch_size <= 0:
        return {}
    clean = {str(b): max(0.0, float(q)) for b, q in (quotas or {}).items()}
    total = sum(clean.values())
    if total <= 0:
        return {b: 0 for b in clean}
    raw = {b: q / total * batch_size for b, q in clean.items()}
    slots = {b: int(raw[b]) for b in raw}
    remain = batch_size - sum(slots.values())
    order = sorted(clean.keys(), key=lambda b: (-(raw[b] - slots[b]), list(clean).index(b)))
    for b in order:
        if remain <= 0:
            break
        slots[b] += 1
        remain -= 1
    return slots


def select_stratified(candidates: list[dict], batch_size: int, strat_cfg: dict,
                      rare: bool = False) -> list[dict]:
    """按配置的分层配额选图；桶内按分数降序，配额不足用剩余候选按分数补齐。"""
    def sort_key(c):
        if rare:
            return (c["signals"].get("rare_hits", 0), c["score"])
        return (c["score"],)

    ordered = sorted(candidates, key=sort_key, reverse=True)
    if not strat_cfg or not strat_cfg.get("enabled", True):
        return ordered[:batch_size]
    rare_classes = strat_cfg.get("rare_classes") or []
    quotas = strat_cfg.get("quotas") or {}
    for c in ordered:
        c["bucket"] = bucket_for_tags(c.get("tags"), rare_classes)
    slots = allocate_slots(batch_size, quotas)
    chosen: list[dict] = []
    seen: set[int] = set()
    for b in quotas:
        n = slots.get(b, 0)
        if n <= 0:
            continue
        for c in ordered:
            if n <= 0:
                break
            if id(c) in seen or c.get("bucket") != b:
                continue
            chosen.append(c)
            seen.add(id(c))
            n -= 1
    if len(chosen) < batch_size:
        for c in ordered:
            if len(chosen) >= batch_size:
                break
            if id(c) not in seen:
                chosen.append(c)
                seen.add(id(c))
    return chosen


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

    strat_cfg = (cfg.get("select") or {}).get("stratify") or {}
    strat_enabled = bool(strat_cfg.get("enabled", False))
    pool_tags = pool_index.load_index(root, cfg) if strat_enabled else {}
    candidates = []
    for img in images:
        digest = dataset.md5_file(img)
        if digest in skip:
            continue
        signals, score = scorer(img)
        index_entry = pool_tags.get(img.name) or {}
        tags = index_entry.get("tags") if isinstance(index_entry, dict) else None
        candidates.append({
            "src": str(img), "score": float(score), "signals": signals, "_hash": digest,
            "tags": tags or {},
        })

    n = int(batch_size if batch_size is not None else cfg["select"]["batch_size"])
    if strat_enabled:
        for c in candidates:
            c["bucket"] = bucket_for_tags(c.get("tags"), strat_cfg.get("rare_classes") or [])
        selected = select_stratified(candidates, n, strat_cfg, rare=rare)
    else:
        if rare:
            candidates.sort(key=lambda c: (c["signals"].get("rare_hits", 0), c["score"]), reverse=True)
        else:
            candidates.sort(key=lambda c: c["score"], reverse=True)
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
            "stratify": {
                "enabled": strat_enabled,
                "quotas": strat_cfg.get("quotas") if strat_enabled else None,
                "bucket_counts": {
                    b: sum(1 for c in selected if c.get("bucket") == b)
                    for b in sorted({c.get("bucket") for c in selected if c.get("bucket")})
                } if strat_enabled else {},
            },
            "selected": [
                {"src": c["src"], "score": c["score"], "signals": c["signals"],
                 **({"bucket": c["bucket"]} if c.get("bucket") else {})}
                for c in selected
            ],
        },
    }
    manifest.save_manifest(root, round_no, m)
    for c in selected:
        state["processed"].append(c["_hash"])
    save_state(root, state)
    return m
