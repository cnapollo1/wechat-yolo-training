"""train 子命令：增量微调 + 回放 + 回退判定。"""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path

import yaml

from . import config, dataset, manifest

ROOT = config.ROOT


def load_cfg(root: Path) -> dict:
    return config.load_config(root)


def build_round_train_list(root: Path, cfg: dict, m: dict, replay_count: int = 30) -> list[Path]:
    """本轮新图（merge.files）+ 从 dataset train 其它图抽样回放；按 data 规则过滤（默认仅 iPhone）。"""
    train_dir = Path(root) / cfg["train_images"]
    data_cfg = cfg.get("data") or {}
    new_names = list((m.get("merge") or {}).get("files") or [])
    new_paths = [train_dir / name for name in new_names]
    new_paths = [p for p in new_paths if p.exists() and dataset.matches_data_rule(p, data_cfg)]
    new_set = {p.name for p in new_paths}
    others = [p for p in dataset.list_images_for_config(train_dir, data_cfg) if p.name not in new_set]
    rng = random.Random(42)
    replay = rng.sample(others, min(int(replay_count), len(others))) if replay_count else []
    return new_paths + replay


def _current_path(root: Path) -> Path:
    return Path(root) / "rounds" / "current.json"


def _load_current(root: Path) -> dict | None:
    path = _current_path(root)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _save_current(root: Path, cur: dict) -> None:
    path = _current_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")


def _default_trainer(root: Path, round_no: int):
    def _train(weights, data_yaml, args):
        from ultralytics import YOLO

        model = YOLO(str(weights))
        name = f"wechat-yolo-r{round_no:02d}"
        project = Path(root) / "runs" / "train"
        model.train(
            data=str(data_yaml),
            epochs=int(args["epochs"]),
            imgsz=int(args["imgsz"]),
            batch=int(args["batch"]),
            device=str(args["device"]),
            lr0=float(args["lr0"]),
            patience=int(args["patience"]),
            close_mosaic=10,
            fliplr=0.0,
            project=str(project),
            name=name,
            exist_ok=True,
        )
        metrics = model.val(
            data=str(data_yaml), imgsz=int(args["imgsz"]), device=str(args["device"]))
        best = project / name / "weights" / "best.pt"
        return {
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map),
            "weights": str(best),
        }

    return _train


def train_round(root: Path = ROOT, round_no: int | None = None,
                epochs: int | None = None, imgsz: int | None = None,
                accept: bool = False, trainer=None) -> dict:
    root = Path(root)
    cfg = config.load_config(root)
    if round_no is None:
        round_no = manifest.latest_round_number(root)
        if round_no is None:
            raise ValueError("没有可用的 round manifest，请先 select")
    m = manifest.load_manifest(root, round_no)
    if m is None:
        raise ValueError(f"round {round_no} 没有 manifest")
    if m.get("state") == "trained":
        return m
    if m.get("state") != "merged":
        raise ValueError(f"round {round_no} state={m.get('state')}，需要 merged 才能 train")

    cur = _load_current(root)
    if cur and cur.get("current_model"):
        weights = Path(cur["current_model"])
        if not weights.is_absolute():
            weights = root / weights
    else:
        weights = root / cfg["current_model"]
    if not weights.exists():
        raise FileNotFoundError(f"起点权重不存在: {weights}")

    tcfg = cfg["train"]
    ep = int(epochs if epochs is not None else tcfg["epochs"])
    sz = int(imgsz if imgsz is not None else tcfg["imgsz"])

    data_cfg = cfg.get("data") or {}
    files = build_round_train_list(root, cfg, m, replay_count=int(tcfg.get("replay", 30)))
    if not files:
        raise ValueError("没有符合 data 规则（only_ios）的训练图片")
    rdir = manifest.round_dir(root, round_no)
    rdir.mkdir(parents=True, exist_ok=True)
    train_list = rdir / "train_list.txt"
    train_list.write_text("\n".join(str(p) for p in files) + "\n", encoding="utf-8")

    val_imgs = dataset.list_images_for_config(Path(root) / cfg["val_images"], data_cfg)
    if data_cfg.get("only_ios") and not val_imgs:
        raise ValueError("only_ios 规则下没有 iPhone 验证图片（1126×2436），请准备 iPhone val 集或关闭 only_ios")
    val_list = rdir / "val_list.txt"
    val_list.write_text("\n".join(str(p) for p in val_imgs) + ("\n" if val_imgs else ""), encoding="utf-8")

    names = config.load_class_names(root / cfg["dataset_yaml"])
    data_yaml = rdir / "wechat-round.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": str(train_list),
                "val": str(val_list),
                "nc": len(names),
                "names": {int(k): v for k, v in names.items()},
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    args = {
        "epochs": ep,
        "imgsz": sz,
        "batch": int(tcfg.get("batch", 8)),
        "device": str(tcfg.get("device", "mps")),
        "lr0": float(tcfg.get("lr0", 0.0005)),
        "patience": int(tcfg.get("patience", 20)),
    }
    if trainer is None:
        trainer = _default_trainer(root, round_no)
    result = trainer(weights, data_yaml, args)

    eval_map50 = float(result.get("mAP50", 0.0))
    eval_map = float(result.get("mAP50_95", 0.0))
    new_weights = str(result.get("weights", ""))
    prev = cur.get("mAP50") if cur else None

    rollback = False
    if accept or prev is None or eval_map50 >= float(prev) - 0.01:
        _save_current(root, {
            "current_model": new_weights,
            "mAP50": eval_map50,
            "round": round_no,
            "at": datetime.now().isoformat(timespec="seconds"),
        })
    else:
        rollback = True

    out_dir = str(Path(new_weights).parent.parent) if new_weights else ""
    m["train"] = {
        "out_dir": out_dir,
        "epochs": ep,
        "imgsz": sz,
        "eval": {"mAP50": eval_map50, "mAP50_95": eval_map},
        "weights": new_weights,
        "rollback_suggested": rollback,
        "at": datetime.now().isoformat(timespec="seconds"),
    }
    m["state"] = "trained"
    manifest.save_manifest(root, round_no, m)
    return m
