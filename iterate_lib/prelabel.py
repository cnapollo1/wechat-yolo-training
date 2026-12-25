"""prelabel 子命令：预标（当前模型 → YOLO txt）+ 几何吸附。"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image
import yaml

from . import config, dataset, manifest

ROOT = config.ROOT


def find_title_box(image_path: Path) -> tuple[int, int, int, int] | None:
    """从截图像素中找标题文字 bbox（y 145–258，x 110–1000，避开箭头/更多图标/企业微信图标）。"""
    import numpy as np

    with Image.open(image_path) as im:
        a = np.asarray(im.convert("RGB")).astype(int)
    if a.shape[0] < 258 or a.shape[1] < 1000:
        return None
    band = a[145:258, 110:1000]
    gray = band.mean(axis=2)
    sat = band.max(axis=2) - band.min(axis=2)
    neutral = (gray < 120) & (sat <= 40)  # 灰黑文字（排除蓝色企业微信图标等彩色像素）
    cols = np.where(neutral.any(axis=0))[0]
    if len(cols) == 0:
        return None
    x_min, x_max = int(cols.min()), int(cols.max())
    # 文字内部的彩色 emoji 保留；文字右侧的彩色图标（企业微信图标）排除
    x_idx = np.arange(band.shape[1])[None, :]
    mask = (gray < 140) & (neutral | ((x_idx >= x_min) & (x_idx <= x_max)))
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return (110 + int(cols.min()), 145 + int(rows.min()),
            110 + int(cols.max()), 145 + int(rows.max()))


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

    names = config.load_class_names(root / cfg["dataset_yaml"])
    title_id = next((cid for cid, nm in names.items() if nm == "title_bar"), None)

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
        if title_id is not None:
            tbox = find_title_box(img)
            if tbox:
                tx1, ty1, tx2, ty2 = tbox
                lines.append(
                    f"{title_id} {(tx1 + tx2) / 2 / width:.6f} {(ty1 + ty2) / 2 / height:.6f} "
                    f"{(tx2 - tx1) / width:.6f} {(ty2 - ty1) / height:.6f}")
        (labels_dir / f"{img.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    classes = [names[i] for i in sorted(names)]
    (labels_dir / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

    if snap is None:
        snap = bool(cfg["prelabel"].get("snap", True))
    if snap:
        script = ROOT / "scripts" / "snap_boxes.py"
        rules = ROOT / "layout_rules.yaml"
        if script.exists() and rules.exists():
            snap_report_path = pending / "snap_report.json"
            proc = subprocess.run(
                [sys.executable, str(script),
                 "--images", str(pending / "images"),
                 "--labels", str(labels_dir),
                 "--rules", str(rules),
                 "--dataset-yaml", str(root / cfg["dataset_yaml"]),
                 "--apply",
                 "--report", str(snap_report_path)],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"snap_boxes 失败: {proc.stderr.strip()[:300]}")

    from . import chattype, pool_index

    chat_types: dict[str, str] = {}
    scene_tags: dict[str, dict] = {}
    for img in images:
        lf = labels_dir / f"{img.stem}.txt"
        if not lf.exists():
            continue
        tags = pool_index.tags_from_label_file(lf, img, names)
        chat_types[img.stem] = tags["chat_type"]
        scene_tags[img.stem] = tags
    (pending / "chat_types.json").write_text(
        json.dumps(chat_types, ensure_ascii=False, indent=2), encoding="utf-8")
    (pending / "scene_tags.json").write_text(
        json.dumps(scene_tags, ensure_ascii=False, indent=2), encoding="utf-8")

    snap_report: dict = {}
    snap_report_path = pending / "snap_report.json"
    if snap_report_path.exists():
        try:
            snap_report = json.loads(snap_report_path.read_text(encoding="utf-8"))
        except Exception:
            snap_report = {}
    card_without_icon = snap_report.get("card_share_without_icon") or []
    card_review = {
        "checked": int(snap_report.get("card_share_checked", 0)),
        "without_link_icon": card_without_icon,
    }
    (pending / "card_share_review.json").write_text(
        json.dumps(card_review, ensure_ascii=False, indent=2), encoding="utf-8")

    m["prelabel"] = {
        "model": cfg["current_model"],
        "high_conf": high_conf,
        "conf": conf_val,
        "done": len(images),
        "low_conf_boxes": low_conf_boxes,
        "snap": bool(snap),
        "chat_types": {
            "group": sum(1 for v in chat_types.values() if v == "group"),
            "single": sum(1 for v in chat_types.values() if v == "single"),
        },
        "scene_tags": {"file": "pending/scene_tags.json", "images": len(scene_tags)},
        "card_share_review": {
            "checked": card_review["checked"],
            "without_link_icon": len(card_without_icon),
            "file": "pending/card_share_review.json",
        },
        "at": datetime.now().isoformat(timespec="seconds"),
    }
    m["state"] = "prelabeled"
    manifest.save_manifest(root, round_no, m)
    return m
