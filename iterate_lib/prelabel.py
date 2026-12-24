"""prelabel 子命令：预标（当前模型 → YOLO txt）+ 几何吸附。"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image

from . import config, dataset, manifest

ROOT = config.ROOT


def _default_predictor(root: Path, cfg: dict, conf: float):
    weights = Path(root) / cfg["current_model"]
    if not weights.exists():
        raise FileNotFoundError(f"模型权重不存在: {weights}")
    from ultralytics import YOLO

    model = YOLO(str(weights))

    def _predict(image_path: Path):
        result = model.predict(str(image_path), conf=conf, verbose=False)[0]
        out = []
        for box in result.boxes:
            out.append({
                "cls": int(box.cls[0]),
                "conf": float(box.conf[0]),
                "xyxy": [float(v) for v in box.xyxy[0].tolist()],
            })
        return out

    return _predict


def prelabel_round(root: Path = ROOT, round_no: int | None = None,
                   conf: float | None = None, predictor=None,
                   snap: bool | None = None) -> dict:
    root = Path(root)
    cfg = config.load_config(root)
    if round_no is None:
        round_no = manifest.latest_round_number(root)
        if round_no is None:
            raise ValueError("没有可用的 round manifest，请先 select")
    m = manifest.load_manifest(root, round_no)
    if m is None:
        raise ValueError(f"round {round_no} 没有 manifest，请先 select")
    if m.get("state") != "selected":
        raise ValueError(f"round {round_no} state={m.get('state')}，需要 selected 才能 prelabel")

    pending = manifest.round_dir(root, round_no) / "pending"
    images = dataset.list_images(pending / "images")
    labels_dir = pending / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    conf_val = float(conf if conf is not None else cfg["select"]["conf"])
    high_conf = float(cfg["prelabel"]["high_conf"])
    if predictor is None:
        predictor = _default_predictor(root, cfg, conf_val)

    low_conf_boxes = 0
    for img in images:
        with Image.open(img) as im:
            width, height = im.size
        preds = predictor(img)
        lines = []
        for d in preds:
            x1, y1, x2, y2 = d["xyxy"]
            xc = (x1 + x2) / 2.0 / width
            yc = (y1 + y2) / 2.0 / height
            w = (x2 - x1) / width
            h = (y2 - y1) / height
            lines.append(f"{int(d['cls'])} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
            if float(d.get("conf", 1.0)) < high_conf:
                low_conf_boxes += 1
        (labels_dir / f"{img.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    names = config.load_class_names(root / cfg["dataset_yaml"])
    classes = [names[i] for i in sorted(names)]
    (labels_dir / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

    if snap is None:
        snap = bool(cfg["prelabel"].get("snap", True))
    if snap:
        script = ROOT / "scripts" / "snap_boxes.py"
        rules = ROOT / "layout_rules.yaml"
        if script.exists() and rules.exists():
            proc = subprocess.run(
                [sys.executable, str(script),
                 "--images", str(pending / "images"),
                 "--labels", str(labels_dir),
                 "--rules", str(rules),
                 "--dataset-yaml", str(root / cfg["dataset_yaml"]),
                 "--apply"],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"snap_boxes 失败: {proc.stderr.strip()[:300]}")

    m["prelabel"] = {
        "model": cfg["current_model"],
        "high_conf": high_conf,
        "conf": conf_val,
        "done": len(images),
        "low_conf_boxes": low_conf_boxes,
        "snap": bool(snap),
        "at": datetime.now().isoformat(timespec="seconds"),
    }
    m["state"] = "prelabeled"
    manifest.save_manifest(root, round_no, m)
    return m
