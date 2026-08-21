#!/usr/bin/env python3
"""
自动标注文本类标签（name_label / timestamp / system_notification）。

流水线：YOLO detect → 白色遮盖 → PP-OCRv6 OCR → 分类 → YOLO 标签写入

用法:
    python scripts/auto_label_text.py
    python scripts/auto_label_text.py --dry-run
    python scripts/auto_label_text.py --image-dir dataset/images/train --label-dir dataset/labels/train
"""

import argparse
import re
import sys
import tempfile
from pathlib import Path

import cv2
from rapidocr_onnxruntime import RapidOCR
from ultralytics import YOLO

# ── 类别常量 ──────────────────────────────────────────────
CLASS_TIMESTAMP = 14
CLASS_SYSTEM_NOTIFICATION = 11
CLASS_NAME_LABEL = 13
CLASS_AVATAR_OTHER = 12
CLASS_AVATAR_SELF = 17

# ── 分类规则 ──────────────────────────────────────────────
TIMESTAMP_PATTERNS = [
    re.compile(r"\d{1,2}月\d{1,2}日\s*\d{2}:\d{2}"),
    re.compile(r"\d{1,2}:\d{2}"),
]

NOTIFICATION_KEYWORDS = [
    "已添加", "已撤回", "拍了拍", "现在可以开始",
    "你已不是", "邀请你", "加入了群聊", "被移出群聊",
    "以上是打招呼的内容",
]


# ── 模型加载 ──────────────────────────────────────────────
def load_yolo(model_path: str, conf: float) -> YOLO:
    """加载 YOLO v7 模型。"""
    return YOLO(model_path)


def load_ocr(det_model: str, rec_model: str) -> RapidOCR:
    """加载 PP-OCRv6 medium（det + rec ONNX）。"""
    return RapidOCR(det_model_path=det_model, rec_model_path=rec_model)


# ── YOLO 检测 + 白色遮盖 ────────────────────────────────
def detect_and_mask(
    img_path: Path, yolo: YOLO, conf: float
) -> tuple[Path, list[dict], list[dict]]:
    """
    YOLO 检测 → 背景色遮盖副本 → (遮盖图路径, 所有框, avatar框)。
    原图不受损。遮盖色自动采样图片右侧背景区域。
    """
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {img_path}")

    results = yolo(img, conf=conf, verbose=False)[0]

    boxes = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        xyxy = tuple(map(int, box.xyxy[0].tolist()))
        box_conf = float(box.conf[0])
        boxes.append({"xyxy": xyxy, "class_id": cls_id, "conf": box_conf})

    # 采样背景色（右侧区域通常是聊天背景）
    h, w = img.shape[:2]
    bg_region = img[int(h * 0.4):int(h * 0.6), int(w * 0.7):int(w * 0.95)]
    bg_color = bg_region.mean(axis=(0, 1)).astype(int).tolist()

    # 用背景色遮盖副本
    masked = img.copy()
    for b in boxes:
        x1, y1, x2, y2 = b["xyxy"]
        masked[y1:y2, x1:x2] = bg_color

    masked_path = Path(tempfile.gettempdir()) / f"masked_{img_path.stem}.png"
    cv2.imwrite(str(masked_path), masked)

    avatar_boxes = [
        b for b in boxes if b["class_id"] in (CLASS_AVATAR_OTHER, CLASS_AVATAR_SELF)
    ]
    return masked_path, boxes, avatar_boxes


# ── OCR ──────────────────────────────────────────────────
def run_ocr(ocr_engine: RapidOCR, masked_path: Path) -> list[dict]:
    """对遮盖图运行 PP-OCRv6，返回 [{"box": 四角点, "text": str, "score": float}]。"""
    result, _ = ocr_engine(str(masked_path))
    if not result:
        return []
    return [
        {"box": box, "text": text, "score": float(score)}
        for box, text, score in result
    ]


def ocr_avatar_crops(
    ocr_engine: RapidOCR,
    masked_img: "cv2.Mat",
    avatar_boxes: list[dict],
    detected_names: list[dict],
    img_w: int,
    img_h: int,
) -> list[dict]:
    """
    对没有检测到名字的 avatar 右侧区域单独裁剪 OCR 补漏。
    name 高度约为 avatar 的 0.48 倍，裁剪范围取 0.6 倍留余量。
    返回新增的 name_label 列表。
    """
    NAME_RATIO = 0.85  # 裁剪高度 = avatar 高度 × 0.85
    CROP_WIDTH = 300  # avatar 右侧裁剪宽度（最大16汉字≈288px）
    MARGIN_TOP = 12  # 顶部余量

    new_names = []
    for av in avatar_boxes:
        ax1, ay1, ax2, ay2 = av["xyxy"]
        avatar_h = ay2 - ay1
        avatar_cy = (ay1 + ay2) / 2

        # 检查是否已有 name_label 在此 avatar 附近
        has_name = False
        for dn in detected_names:
            box = dn["box"]
            dx = max(p[0] for p in box)
            dy = (min(p[1] for p in box) + max(p[1] for p in box)) / 2
            if dx > ax2 and abs(dy - avatar_cy) < avatar_h * 0.8:
                has_name = True
                break

        if has_name:
            continue

        # 裁剪 avatar 右侧区域
        crop_x1 = max(0, ax2)
        crop_x2 = min(ax2 + CROP_WIDTH, img_w)
        crop_y1 = max(0, ay1 - MARGIN_TOP)
        crop_y2 = min(int(ay1 + avatar_h * NAME_RATIO + MARGIN_TOP), img_h)

        if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
            continue

        crop = masked_img[crop_y1:crop_y2, crop_x1:crop_x2]
        result, _ = ocr_engine(crop)

        # 宽裁剪失败时回退到窄裁剪（避免气泡文字干扰）
        if not result and CROP_WIDTH > 200:
            narrow_x2 = min(ax2 + 200, img_w)
            narrow_crop = masked_img[crop_y1:crop_y2, crop_x1:narrow_x2]
            result, _ = ocr_engine(narrow_crop)

        if not result:
            continue

        for box, text, score in result:
            # 裁剪坐标转回原图坐标
            orig_box = [[p[0] + crop_x1, p[1] + crop_y1] for p in box]
            item = {"box": orig_box, "text": text, "score": float(score)}
            cls = classify_ocr_item(item, avatar_boxes, img_w, img_h)
            if cls == CLASS_NAME_LABEL:
                new_names.append(item)

    return new_names


# ── 文本分类 ──────────────────────────────────────────────
def classify_ocr_item(
    item: dict, avatar_boxes: list[dict], img_w: int, img_h: int
) -> int | None:
    """
    对单个 OCR 结果分类：
    1. timestamp (14) — 正则 + 框高 < 45px
    2. system_notification (11) — 关键词 + 水平居中
    3. name_label (13) — OCR 框中心在 avatar 右侧且 y 重叠
    返回 class_id 或 None。
    """
    box = item["box"]
    text = item["text"]

    x_coords = [p[0] for p in box]
    y_coords = [p[1] for p in box]
    cx = (min(x_coords) + max(x_coords)) / 2
    cy = (min(y_coords) + max(y_coords)) / 2
    h = max(y_coords) - min(y_coords)

    # 1. timestamp
    for pat in TIMESTAMP_PATTERNS:
        if pat.search(text) and h < 55:
            return CLASS_TIMESTAMP

    # 2. system_notification
    if any(kw in text for kw in NOTIFICATION_KEYWORDS):
        if 0.3 * img_w <= cx <= 0.7 * img_w:
            return CLASS_SYSTEM_NOTIFICATION

    # 3. name_label
    for avatar in avatar_boxes:
        ax1, ay1, ax2, ay2 = avatar["xyxy"]
        avatar_cy = (ay1 + ay2) / 2
        avatar_h = ay2 - ay1
        if cx > ax2 and abs(cy - avatar_cy) < avatar_h * 0.8:
            return CLASS_NAME_LABEL

    return None


# ── 坐标转换 + 去重 + 追加 ──────────────────────────────
def ocr_to_yolo(item: dict, class_id: int, img_w: int, img_h: int) -> str:
    """OCR 四角点 → YOLO 归一化格式: "class_id cx cy w h"。"""
    box = item["box"]
    x_coords = [p[0] for p in box]
    y_coords = [p[1] for p in box]
    cx = ((min(x_coords) + max(x_coords)) / 2) / img_w
    cy = ((min(y_coords) + max(y_coords)) / 2) / img_h
    w = (max(x_coords) - min(x_coords)) / img_w
    h = (max(y_coords) - min(y_coords)) / img_h
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def is_duplicate(new_line: str, existing_lines: list[str], threshold: float = 0.01) -> bool:
    """判断 new_line 是否与 existing_lines 中某行重复（同 class_id + 中心距离 < threshold）。"""
    parts = new_line.strip().split()
    if len(parts) != 5:
        return False
    new_cls = int(parts[0])
    new_cx, new_cy = float(parts[1]), float(parts[2])

    for line in existing_lines:
        ep = line.strip().split()
        if len(ep) != 5:
            continue
        if int(ep[0]) != new_cls:
            continue
        ex_cx, ex_cy = float(ep[1]), float(ep[2])
        dist = ((new_cx - ex_cx) ** 2 + (new_cy - ex_cy) ** 2) ** 0.5
        if dist < threshold:
            return True
    return False


def append_labels(label_path: Path, new_lines: list[str]) -> int:
    """将 new_lines 追加到 label_path，跳过重复框。返回实际追加行数。"""
    existing_lines: list[str] = []
    if label_path.exists():
        existing_lines = label_path.read_text().splitlines()

    added = 0
    with open(label_path, "a") as f:
        for line in new_lines:
            if not is_duplicate(line, existing_lines):
                f.write(line + "\n")
                existing_lines.append(line)
                added += 1
    return added


# ── 单图处理流水线 ────────────────────────────────────────
def process_image(
    img_path: Path,
    label_dir: Path,
    yolo: YOLO,
    ocr_engine: RapidOCR,
    conf: float,
    dry_run: bool,
) -> dict:
    """处理单张图片，返回统计 dict。"""
    img = cv2.imread(str(img_path))
    if img is None:
        return {"image": img_path.name, "error": "read_failed"}
    img_h, img_w = img.shape[:2]

    masked_path, yolo_boxes, avatar_boxes = detect_and_mask(img_path, yolo, conf)
    masked_img = cv2.imread(str(masked_path))
    ocr_items = run_ocr(ocr_engine, masked_path)

    new_lines: list[str] = []
    detected_names: list[dict] = []
    stats = {"timestamp": 0, "system_notification": 0, "name_label": 0}
    for item in ocr_items:
        cls = classify_ocr_item(item, avatar_boxes, img_w, img_h)
        if cls is not None:
            line = ocr_to_yolo(item, cls, img_w, img_h)
            new_lines.append(line)
            if cls == CLASS_TIMESTAMP:
                stats["timestamp"] += 1
            elif cls == CLASS_SYSTEM_NOTIFICATION:
                stats["system_notification"] += 1
            elif cls == CLASS_NAME_LABEL:
                stats["name_label"] += 1
                detected_names.append(item)

    # avatar 右侧裁剪补漏：对没有检测到名字的 avatar 单独 OCR
    extra_names = ocr_avatar_crops(
        ocr_engine, masked_img, avatar_boxes, detected_names, img_w, img_h
    )
    for item in extra_names:
        line = ocr_to_yolo(item, CLASS_NAME_LABEL, img_w, img_h)
        new_lines.append(line)
        stats["name_label"] += 1

    appended = 0
    if not dry_run and new_lines:
        label_path = label_dir / f"{img_path.stem}.txt"
        appended = append_labels(label_path, new_lines)

    return {
        "image": img_path.name,
        "detected": len(yolo_boxes),
        "ocr": len(ocr_items),
        "timestamp": stats["timestamp"],
        "system_notification": stats["system_notification"],
        "name_label": stats["name_label"],
        "appended": appended,
    }


# ── CLI 入口 ──────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="自动标注文本类标签")
    p.add_argument("--model", default="best.pt", help="YOLO 模型路径")
    p.add_argument(
        "--det-model",
        default="/Users/mac/projects/MHXY/PaddleOCRModels/content/models/PP-OCRv6_det_medium.onnx",
        help="OCR 检测模型路径",
    )
    p.add_argument(
        "--rec-model",
        default="/Users/mac/projects/MHXY/PaddleOCRModels/content/models/PP-OCRv6_rec_medium.onnx",
        help="OCR 识别模型路径",
    )
    p.add_argument("--conf", type=float, default=0.3, help="YOLO 置信度阈值")
    p.add_argument("--image-dir", default="dataset/images/train", help="图片目录")
    p.add_argument("--label-dir", default="dataset/labels/train", help="标签目录")
    p.add_argument("--dry-run", action="store_true", help="仅检测+OCR+分类，不写入标签")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    image_dir = Path(args.image_dir)
    label_dir = Path(args.label_dir)

    if not image_dir.is_dir():
        print(f"错误: 图片目录不存在 {image_dir}", file=sys.stderr)
        sys.exit(1)

    if not args.dry_run:
        label_dir.mkdir(parents=True, exist_ok=True)

    print("加载 YOLO 模型...")
    yolo = load_yolo(args.model, args.conf)

    print("加载 OCR 引擎...")
    ocr_engine = load_ocr(args.det_model, args.rec_model)

    images = sorted(image_dir.glob("*.png"))
    print(f"找到 {len(images)} 张图片{'（dry-run 模式）' if args.dry_run else ''}")

    totals = {
        "timestamp": 0, "system_notification": 0, "name_label": 0,
        "appended": 0, "errors": 0,
    }

    for i, img_path in enumerate(images, 1):
        stats = process_image(
            img_path, label_dir, yolo, ocr_engine, args.conf, args.dry_run
        )
        if "error" in stats:
            totals["errors"] += 1
            print(f"  [{i}/{len(images)}] {stats['image']}: {stats['error']}")
            continue
        for k in ("timestamp", "system_notification", "name_label", "appended"):
            totals[k] += stats[k]
        if i % 10 == 0 or i == len(images):
            print(f"  [{i}/{len(images)}] 进度...")

    print(f"\n完成。共处理 {len(images)} 张图片。")
    print(f"  timestamp:          {totals['timestamp']}")
    print(f"  system_notification: {totals['system_notification']}")
    print(f"  name_label:         {totals['name_label']}")
    print(f"  追加标签行数:       {totals['appended']}")
    if totals["errors"]:
        print(f"  错误:               {totals['errors']}")

    if args.dry_run:
        print("（dry-run 模式，未写入任何标签文件）")


if __name__ == "__main__":
    main()
