"""池场景索引：采集 sidecar + 模型/OCR 自动预打标，生成 pool/index.json。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from PIL import Image

from iterate_lib import chattype, config, dataset

ROOT = config.ROOT
DEFAULT_INDEX_PATH = "pool/index.json"
TAG_VERSION = 4
DEFAULT_OCR_TAGS = {
    "红包": "redpacket",
    "转账": "transfer",
    "位置": "map_location",
    "腾讯会议": "tencent_meeting_card",
    "meeting.tencent.com": "tencent_meeting_card",
    "群公告": "group_announcement",
    "文件": "file_card",
    "名片": "card_share",
}
BOUNDARY_LAYOUT_KEYS = ("top_announcement", "notification_banner", "top_cropped", "long_text")
SELF_MARKERS = ("avatar_self",)
SYSTEM_ONLY_SCENES = {
    "title_bar", "timestamp", "name_label", "wecom_icon", "group_announcement",
    "system_notification", "notification_banner", "unread_badge",
}
MESSAGE_PREFIXES = ("bubble_", "card_", "file_card", "link_card", "direct_link",
                    "tencent_meeting", "group_invite", "share_code", "redpacket",
                    "transfer", "map_location", "call_record", "sticker")


def derive_tags(scenes, ocr_text: str = "", chat_type: str = "single",
                long_text: bool = False, top_cropped: bool = False) -> dict:
    """由场景集合 + OCR 文本 + 会话类型派生结构化标签。"""
    scene_set = {str(s) for s in (scenes or []) if s}
    text = str(ocr_text or "")
    for keyword, tag in DEFAULT_OCR_TAGS.items():
        if keyword in text:
            scene_set.add(tag)
    has_self = any(s.endswith("_self") or s in SELF_MARKERS for s in scene_set)
    has_other = any((not s.endswith("_self") and s not in SELF_MARKERS
                     and s not in SYSTEM_ONLY_SCENES) for s in scene_set)
    layout = {
        "top_announcement": "group_announcement" in scene_set,
        "notification_banner": "notification_banner" in scene_set,
        "has_self": has_self,
        "has_other": has_other,
        "long_text": bool(long_text),
        "top_cropped": bool(top_cropped),
    }
    return {
        "chat_type": "group" if chat_type == "group" else "single",
        "scenes": sorted(scene_set),
        "layout": layout,
    }


def _box_of(entry: dict):
    box = entry.get("box") or entry.get("xyxy")
    if not box or len(box) != 4:
        return None
    try:
        return [float(v) for v in box]
    except (TypeError, ValueError):
        return None


def layout_hints_from_boxes(boxes, class_names: dict[int, str]) -> tuple[bool, bool]:
    """由像素框计算长文本与顶部裁切提示。boxes: [{"cls": id, "box": [x1,y1,x2,y2]}]."""
    long_text = False
    top_cropped = False
    for entry in boxes or []:
        box = _box_of(entry)
        if box is None:
            continue
        name = class_names.get(int(entry.get("cls", entry.get("cls_id", -1))))
        if not name:
            continue
        h = box[3] - box[1]
        if name in ("bubble_text", "bubble_text_self") and h >= 400:
            long_text = True
        if name.startswith(MESSAGE_PREFIXES) and h >= 30 and box[1] <= 270:
            top_cropped = True
    return long_text, top_cropped


def tags_from_label_file(label_path: Path, image_path: Path,
                         class_names: dict[int, str]) -> dict:
    """按已有 YOLO 标签 + 图片像素派生标签（prelabel 后使用）。"""
    with Image.open(image_path) as im:
        W, H = im.size
    entries = []
    scenes = set()
    for line in Path(label_path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            cls_id = int(parts[0])
            xc, yc, w, h = (float(v) for v in parts[1:])
        except ValueError:
            continue
        name = class_names.get(cls_id)
        if name:
            scenes.add(name)
        entries.append({"cls": cls_id, "box": [
            (xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H]})
    chat_type = chattype.infer_chat_type(label_path, image_path, class_names)
    long_text, top_cropped = layout_hints_from_boxes(entries, class_names)
    return derive_tags(scenes, "", chat_type, long_text=long_text, top_cropped=top_cropped)


def _reads_sidecar(image_path: Path) -> dict | None:
    sidecar = image_path.with_suffix(".json")
    if not sidecar.exists():
        return None
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    keys = ("chat_id", "chat_title", "chat_type_guess", "screen_index", "captured_at")
    return {k: data.get(k) for k in keys if data.get(k) is not None}


def _normalize_ocr_items(items) -> list[str]:
    out = []
    for it in items or []:
        if isinstance(it, str):
            out.append(it)
        elif isinstance(it, dict):
            if it.get("text") is not None:
                out.append(str(it.get("text")))
        elif isinstance(it, (list, tuple)) and len(it) >= 2:
            out.append(str(it[1]))
    return out


def tag_image(image_path: Path, class_names: dict[int, str], predictor, ocr=None,
              conf: float = 0.25) -> dict:
    """对单张图片运行预测 + OCR（可选）并派生标签。"""
    raw_preds = predictor(image_path) or []
    entries = []
    scenes = set()
    for d in raw_preds:
        cls_id = int(d.get("cls", -1))
        score = float(d.get("conf", 1.0))
        if score < conf:
            continue
        box = _box_of(d)
        if box is None:
            continue
        entries.append({"cls": cls_id, "box": box, "conf": score})
        name = class_names.get(cls_id)
        if name:
            scenes.add(name)
    chat_type = chattype.infer_chat_type_from_boxes(entries, image_path, class_names)
    texts = []
    if ocr is not None:
        try:
            texts = _normalize_ocr_items(ocr(image_path) or [])
        except Exception:
            texts = []
    long_text, top_cropped = layout_hints_from_boxes(entries, class_names)
    return derive_tags(scenes, " ".join(texts), chat_type,
                       long_text=long_text, top_cropped=top_cropped)


def index_path(root: Path, cfg: dict | None = None) -> Path:
    cfg = cfg or {}
    rel = cfg.get("pool_index") or DEFAULT_INDEX_PATH
    p = Path(rel)
    return p if p.is_absolute() else Path(root) / p


def load_index(root: Path, cfg: dict | None = None) -> dict[str, dict]:
    path = index_path(root, cfg)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    images = data.get("images") if isinstance(data, dict) else None
    return images if isinstance(images, dict) else {}


def save_index(root: Path, images: dict, cfg: dict | None = None, meta: dict | None = None) -> Path:
    path = index_path(root, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1,
               "generated_at": datetime.now().isoformat(timespec="seconds"),
               "images": images}
    if meta:
        payload.update(meta)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _default_taggers(root: Path, cfg: dict):
    weights = Path(root) / cfg["current_model"]
    if not weights.exists():
        raise FileNotFoundError(f"模型权重不存在: {weights}")
    from ultralytics import YOLO
    from rapidocr_onnxruntime import RapidOCR

    model = YOLO(str(weights))
    runner = RapidOCR()
    conf = float((cfg.get("select") or {}).get("conf", 0.25))

    def _predict(image_path: Path):
        result = model.predict(str(image_path), conf=conf, verbose=False)[0]
        return [{"cls": int(b.cls[0]), "conf": float(b.conf[0]),
                 "box": [float(v) for v in b.xyxy[0].tolist()]}
                for b in result.boxes]

    def _ocr(image_path: Path):
        res, _ = runner(str(image_path))
        return [str(it[1]) for it in (res or [])]

    return _predict, _ocr, conf


def summarize_index(images: dict[str, dict], rare_classes=None) -> dict:
    chat_types: dict[str, int] = {}
    scene_counts: dict[str, int] = {}
    layout_counts: dict[str, int] = {}
    for entry in images.values():
        tags = ((entry or {}).get("tags") or {})
        ct = tags.get("chat_type", "single")
        chat_types[ct] = chat_types.get(ct, 0) + 1
        for s in tags.get("scenes") or []:
            scene_counts[s] = scene_counts.get(s, 0) + 1
        for k, v in (tags.get("layout") or {}).items():
            if v:
                layout_counts[k] = layout_counts.get(k, 0) + 1
    rare = [r for r in (rare_classes or []) if r]
    rare_hits = {r: scene_counts[r] for r in rare if scene_counts.get(r)}
    return {
        "images": len(images),
        "chat_types": chat_types,
        "scenes": dict(sorted(scene_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "layout": layout_counts,
        "rare_hits": rare_hits,
        "rare_absent": [r for r in rare if not scene_counts.get(r)],
    }


def tag_pool(root: Path = ROOT, cfg: dict | None = None, predictor=None, ocr=None,
             force: bool = False, max_images: int | None = None) -> dict:
    """扫描 pool_raw 并增量生成池场景索引。"""
    root = Path(root)
    cfg = cfg or config.load_config(root)
    data_cfg = cfg.get("data") or {}
    images = dataset.list_images_for_config(Path(root) / cfg["pool_raw"], data_cfg)
    if max_images is not None:
        images = images[:max_images]
    names = config.load_class_names(root / cfg["dataset_yaml"])
    existing = load_index(root, cfg)
    conf = float((cfg.get("select") or {}).get("conf", 0.25))
    model_str = str(cfg.get("current_model", ""))
    if predictor is None or ocr is None:
        _pred, _ocr, default_conf = _default_taggers(root, cfg)
        predictor = predictor or _pred
        ocr = ocr or _ocr
        conf = default_conf
    updated = skipped = 0
    now = datetime.now().isoformat(timespec="seconds")
    new_images: dict[str, dict] = dict(existing)
    for img in images:
        stat = img.stat()
        old = new_images.get(img.name)
        if (not force and old
                and old.get("mtime_ns") == stat.st_mtime_ns
                and old.get("size") == stat.st_size
                and old.get("model") == model_str
                and old.get("tag_version") == TAG_VERSION):
            skipped += 1
            continue
        tags = tag_image(img, names, predictor, ocr=ocr, conf=conf)
        new_images[img.name] = {
            "mtime_ns": stat.st_mtime_ns,
            "size": stat.st_size,
            "model": model_str,
            "tag_version": TAG_VERSION,
            "tagged_at": now,
            "tags": tags,
            "collector": _reads_sidecar(img),
        }
        updated += 1
    save_index(root, new_images, cfg, meta={"model": model_str})
    rare_classes = ((cfg.get("select") or {}).get("stratify") or {}).get("rare_classes") or []
    summary = summarize_index(new_images, rare_classes)
    summary.update({"updated": updated, "skipped": skipped,
                    "index": str(index_path(root, cfg).relative_to(root))})
    return summary
