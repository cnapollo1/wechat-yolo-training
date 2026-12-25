"""迭代训练工具配置读取（iterate.yaml + dataset yaml 类别名）。"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

DEFAULTS = {
    "dataset_yaml": "dataset/wechat.yaml",
    "train_images": "dataset/images/train",
    "train_labels": "dataset/labels/train",
    "val_images": "dataset/images/val",
    "val_labels": "dataset/labels/val",
    "pool_raw": "pool/raw",
    "pool_index": "pool/index.json",
    "rounds_dir": "rounds",
    "current_model": "runs/detect/runs/train/wechat-yolo-v12-29imgs/weights/best.pt",
    "data": {"only_ios": False, "ios_resolution": [1126, 2436]},
    "select": {
        "batch_size": 30,
        "conf": 0.25,
        "low_conf_hi": 0.5,
        "ocr_anchor": True,
        "ocr_min_conf": 0.5,
        "dedupe": True,
        "stratify": {
            "enabled": False,
            "quotas": {"rare": 0.25, "single": 0.3, "group": 0.3, "boundary": 0.15},
            "rare_classes": [],
        },
    },
    "prelabel": {"high_conf": 0.7, "low_conf_floor": 0.25, "snap": True},
    "train": {
        "base_model": "auto",
        "epochs": 40,
        "imgsz": 896,
        "batch": 8,
        "device": "mps",
        "replay": 30,
        "lr0": 0.0005,
        "patience": 20,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(root: Path = ROOT, path: Path | None = None) -> dict:
    """读取 iterate.yaml 并与 DEFAULTS 深合并（不存在则全用默认）。"""
    cfg_path = Path(path) if path else Path(root) / "iterate.yaml"
    data = {}
    if cfg_path.exists():
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return _deep_merge(DEFAULTS, data)


def load_class_names(dataset_yaml: Path) -> dict[int, str]:
    data = yaml.safe_load(Path(dataset_yaml).read_text(encoding="utf-8")) or {}
    names = data.get("names") or {}
    if isinstance(names, list):
        return {i: str(v) for i, v in enumerate(names)}
    return {int(k): str(v) for k, v in names.items()}
