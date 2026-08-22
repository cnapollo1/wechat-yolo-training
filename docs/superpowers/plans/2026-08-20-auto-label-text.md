---
change: auto-label-text
design-doc: docs/superpowers/specs/2026-08-20-auto-label-text-design.md
base-ref: 07568d40ffae247129df282a4f2b28744218839b
archived-with: 2026-08-22-auto-label-text
---

# Auto Label Text Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Build `scripts/auto_label_text.py` to auto-annotate `name_label(13)`, `timestamp(14)`, and `system_notification(11)` labels for WeChat training screenshots using YOLO detection + PP-OCRv6 OCR.

**Architecture:** A single-file CLI script. Pipeline: load YOLO v7 model + PP-OCRv6 RapidOCR model; for each image, run YOLO detection, create white-masked copy of detection boxes, run OCR on masked image, classify OCR results into three label categories via regex/keyword/position rules, convert OCR box coords to YOLO-normalized format, deduplicate against existing labels, and append to `.txt` file.

**Tech Stack:** Python 3.11+, ultralytics (YOLO v7), rapidocr-onnxruntime (PP-OCRv6 medium), opencv-python, numpy, argparse (stdlib)

## Global Constraints

- Script path: `scripts/auto_label_text.py` (new file, single file, ~150-200 lines)
- YOLO model default: `best.pt` (project root), conf threshold: 0.3
- OCR models: det at `/Users/mac/projects/MHXY/PaddleOCRModels/content/models/PP-OCRv6_det_medium.onnx`, rec at `/Users/mac/projects/MHXY/PaddleOCRModels/content/models/PP-OCRv6_rec_medium.onnx`
- Label class IDs: `name_label=13`, `timestamp=14`, `system_notification=11`, `avatar_other=12`, `avatar_self=17`
- Image dir default: `dataset/images/train/`, label dir default: `dataset/labels/train/`
- Dedup rule: same class_id + center distance < 0.01 (normalized) = duplicate
- No external dependencies beyond the ultralytics + rapidocr packages already in the project
- White mask: copy original image, fill each YOLO detection box (xyxy) with `[255,255,255]`, write to `/tmp/masked_<stem>.png` for OCR; original image untouched

archived-with: 2026-08-22-auto-label-text
---

## Task 1: Script skeleton with argparse + model loading

**Files:**
- Create: `scripts/auto_label_text.py`

**Interfaces:**
- Produces: `YOLODetector` class wrapping ultralytics YOLO, `OCREngine` class wrapping RapidOCR
- CLI args: `--model`, `--det-model`, `--rec-model`, `--conf`, `--image-dir`, `--label-dir`, `--dry-run`

- [x] **Step 1: Create the script skeleton with argparse and both model loaders**

```python
#!/usr/bin/env python3
"""
自动标注文本类标签（name_label / timestamp / system_notification）。

流水线：YOLO detect → 白色遮盖 → PP-OCRv6 OCR → 分类 → YOLO 标签写入

用法:
    python scripts/auto_label_text.py
    python scripts/auto_label_text.py --image-dir dataset/images/train --label-dir dataset/labels/train
    python scripts/auto_label_text.py --dry-run
"""

import argparse
import re
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from rapidocr_onnxruntime import RapidOCR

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


def load_yolo(model_path: str, conf: float) -> YOLO:
    """加载 YOLO v7 模型，返回可调用的检测器。"""
    model = YOLO(model_path)
    return model


def load_ocr(det_model: str, rec_model: str) -> RapidOCR:
    """加载 PP-OCRv6 medium（det + rec ONNX）。"""
    engine = RapidOCR(det_model_path=det_model, rec_model_path=rec_model)
    return engine


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="自动标注文本类标签")
    p.add_argument("--model", default="best.pt", help="YOLO 模型路径")
    p.add_argument("--det-model",
                    default="/Users/mac/projects/MHXY/PaddleOCRModels/content/models/PP-OCRv6_det_medium.onnx",
                    help="OCR 检测模型路径")
    p.add_argument("--rec-model",
                    default="/Users/mac/projects/MHXY/PaddleOCRModels/content/models/PP-OCRv6_rec_medium.onnx",
                    help="OCR 识别模型路径")
    p.add_argument("--conf", type=float, default=0.3, help="YOLO 置信度阈值")
    p.add_argument("--image-dir", default="dataset/images/train", help="图片目录")
    p.add_argument("--label-dir", default="dataset/labels/train", help="标签目录")
    p.add_argument("--dry-run", action="store_true", help="仅检测+OCR+分类，不写入标签文件")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    image_dir = Path(args.image_dir)
    label_dir = Path(args.label_dir)

    if not image_dir.is_dir():
        print(f"错误: 图片目录不存在 {image_dir}", file=sys.stderr)
        sys.exit(1)

    print("加载 YOLO 模型...")
    yolo = load_yolo(args.model, args.conf)

    print("加载 OCR 引擎...")
    ocr = load_ocr(args.det_model, args.rec_model)

    images = sorted(image_dir.glob("*.png"))
    print(f"找到 {len(images)} 张图片")

    for img_path in images:
        process_image(img_path, label_dir, yolo, ocr, args.conf, args.dry_run)

    print("完成。")


if __name__ == "__main__":
    main()
```

Note: `process_image` is called but not yet defined -- that is fine; the script will fail on import until Task 2 adds it. Steps below verify this.

- [x] **Step 2: Verify script parses args and fails at process_image (expected)**

Run: `cd /Users/mac/projects/wechat-yolo-training && python scripts/auto_label_text.py --help`
Expected: prints argparse help, no error.

Run: `cd /Users/mac/projects/wechat-yolo-training && python scripts/auto_label_text.py 2>&1 | head -3`
Expected: `NameError: name 'process_image' is not defined` -- confirms skeleton loads.

- [x] **Step 3: Commit**

```bash
cd /Users/mac/projects/wechat-yolo-training
git add scripts/auto_label_text.py
git commit -m "feat(auto-label): add script skeleton with argparse and model loading"
```

archived-with: 2026-08-22-auto-label-text
---

## Task 2: YOLO detection + white masking + avatar extraction

**Files:**
- Modify: `scripts/auto_label_text.py` (add `detect_and_mask` function)

**Interfaces:**
- Consumes: `YOLO` model from Task 1
- Produces: `detect_and_mask(img_path: Path, yolo: YOLO, conf: float) -> tuple[Path, list[dict], list[dict]]`
  - Returns `(masked_path, yolo_boxes, avatar_boxes)`
  - `yolo_boxes`: list of dicts `{xyxy: (x1,y1,x2,y2), class_id: int, conf: float}`
  - `avatar_boxes`: subset where class_id in {12, 17}

- [x] **Step 1: Implement detect_and_mask after the NOTIFICATION_KEYWORDS list**

Insert the following function after the `NOTIFICATION_KEYWORDS` constant (before `load_yolo`):

```python
def detect_and_mask(img_path: Path, yolo: YOLO, conf: float) -> tuple[Path, list[dict], list[dict]]:
    """
    对图片跑 YOLO 检测，生成白色遮盖副本，返回 (遮盖图路径, 所有检测框, avatar框)。
    遮盖图写入 /tmp/masked_<stem>.png。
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

    # 生成白色遮盖副本（原图不受损）
    masked = img.copy()
    for b in boxes:
        x1, y1, x2, y2 = b["xyxy"]
        masked[y1:y2, x1:x2] = [255, 255, 255]

    masked_path = Path(tempfile.gettempdir()) / f"masked_{img_path.stem}.png"
    cv2.imwrite(str(masked_path), masked)

    # 提取 avatar 框
    avatar_boxes = [b for b in boxes if b["class_id"] in (CLASS_AVATAR_OTHER, CLASS_AVATAR_SELF)]

    return masked_path, boxes, avatar_boxes
```

- [x] **Step 2: Verify detect_and_mask works on the test image**

Run:
```bash
cd /Users/mac/projects/wechat-yolo-training && python -c "
from pathlib import Path
from scripts.auto_label_text import detect_and_mask, load_yolo

yolo = load_yolo('best.pt', 0.3)
img = Path('dataset/images/train/train_978x2176_1080x2400_Screenshot_20260714_191216_001.png')
masked_path, boxes, avatars = detect_and_mask(img, yolo, 0.3)
print(f'检测框数: {len(boxes)}')
print(f'avatar 框数: {len(avatars)}')
print(f'遮盖图: {masked_path}, 存在: {masked_path.exists()}')
"
```
Expected: `检测框数: N` (N > 0), `avatar 框数: M` (M >= 1 for this image), `遮盖图: /tmp/masked_train_...png, 存在: True`

- [x] **Step 3: Commit**

```bash
cd /Users/mac/projects/wechat-yolo-training
git add scripts/auto_label_text.py
git commit -m "feat(auto-label): add YOLO detection + white masking + avatar extraction"
```

archived-with: 2026-08-22-auto-label-text
---

## Task 3: OCR on masked image

**Files:**
- Modify: `scripts/auto_label_text.py` (add `run_ocr` function)

**Interfaces:**
- Consumes: `RapidOCR` engine from Task 1, `masked_path` from Task 2
- Produces: `run_ocr(ocr: RapidOCR, masked_path: Path) -> list[dict]`
  - Each dict: `{"box": [[x,y],[x,y],[x,y],[x,y]], "text": str, "score": float}`

- [x] **Step 1: Implement run_ocr after detect_and_mask**

```python
def run_ocr(ocr: RapidOCR, masked_path: Path) -> list[dict]:
    """
    对遮盖图运行 PP-OCRv6，返回 [{"box": 四角点, "text": 文字, "score": 置信度}]。
    RapidOCR 返回格式: (result, elapse)，result 为 [[box, text, score], ...] 或 None。
    """
    result, _ = ocr(str(masked_path))
    if not result:
        return []
    ocr_items = []
    for box, text, score in result:
        ocr_items.append({"box": box, "text": text, "score": float(score)})
    return ocr_items
```

- [x] **Step 2: Verify OCR runs on the masked test image**

Run:
```bash
cd /Users/mac/projects/wechat-yolo-training && python -c "
from pathlib import Path
from scripts.auto_label_text import detect_and_mask, run_ocr, load_yolo, load_ocr

yolo = load_yolo('best.pt', 0.3)
ocr = load_ocr(
    '/Users/mac/projects/MHXY/PaddleOCRModels/content/models/PP-OCRv6_det_medium.onnx',
    '/Users/mac/projects/MHXY/PaddleOCRModels/content/models/PP-OCRv6_rec_medium.onnx'
)
img = Path('dataset/images/train/train_978x2176_1080x2400_Screenshot_20260714_191216_001.png')
masked_path, _, _ = detect_and_mask(img, yolo, 0.3)
ocr_items = run_ocr(ocr, masked_path)
print(f'OCR 结果数: {len(ocr_items)}')
for item in ocr_items[:5]:
    print(f'  {item[\"text\"]} (score={item[\"score\"]:.2f})')
"
```
Expected: `OCR 结果数: K` (K > 0), followed by a few recognized text lines.

- [x] **Step 3: Commit**

```bash
cd /Users/mac/projects/wechat-yolo-training
git add scripts/auto_label_text.py
git commit -m "feat(auto-label): add PP-OCRv6 OCR on masked images"
```

archived-with: 2026-08-22-auto-label-text
---

## Task 4: Text classification (timestamp / notification / name_label)

**Files:**
- Modify: `scripts/auto_label_text.py` (add `classify_ocr_item` function)

**Interfaces:**
- Consumes: OCR items from Task 3, avatar_boxes from Task 2, img_width/img_height from image
- Produces: `classify_ocr_item(item: dict, avatar_boxes: list[dict], img_w: int, img_h: int) -> int | None`
  - Returns class_id (11/13/14) or None if unclassified

- [x] **Step 1: Implement classify_ocr_item**

```python
def classify_ocr_item(item: dict, avatar_boxes: list[dict], img_w: int, img_h: int) -> int | None:
    """
    对单个 OCR 结果分类：
    1. timestamp (14) — 正则匹配 + 框高 < 45px
    2. system_notification (11) — 关键词 + 水平居中
    3. name_label (13) — OCR 框中心在某个 avatar 右侧且 y 重叠
    返回 class_id 或 None（不匹配任何规则）。
    """
    box = item["box"]
    text = item["text"]

    # OCR 四角点的包围盒
    x_coords = [p[0] for p in box]
    y_coords = [p[1] for p in box]
    cx = (min(x_coords) + max(x_coords)) / 2
    cy = (min(y_coords) + max(y_coords)) / 2
    w = max(x_coords) - min(x_coords)
    h = max(y_coords) - min(y_coords)

    # ── 1. timestamp ──
    for pat in TIMESTAMP_PATTERNS:
        if pat.search(text) and h < 45:
            return CLASS_TIMESTAMP

    # ── 2. system_notification ──
    if any(kw in text for kw in NOTIFICATION_KEYWORDS):
        # 水平居中检查：中心 x 在图片宽度 30%~70%
        if 0.3 * img_w <= cx <= 0.7 * img_w:
            return CLASS_SYSTEM_NOTIFICATION

    # ── 3. name_label ──
    for avatar in avatar_boxes:
        ax1, ay1, ax2, ay2 = avatar["xyxy"]
        avatar_cx = (ax1 + ax2) / 2
        avatar_cy = (ay1 + ay2) / 2
        avatar_h = ay2 - ay1
        # OCR 框中心在 avatar 右侧且 y 重叠
        if cx > ax2 and abs(cy - avatar_cy) < avatar_h * 0.8:
            return CLASS_NAME_LABEL

    return None
```

- [x] **Step 2: Unit test classify_ocr_item on known cases**

Run:
```bash
cd /Users/mac/projects/wechat-yolo-training && python -c "
from scripts.auto_label_text import classify_ocr_item, CLASS_TIMESTAMP, CLASS_SYSTEM_NOTIFICATION, CLASS_NAME_LABEL

# Case 1: timestamp (小框，时间格式)
item_ts = {'box': [[10,10],[100,10],[100,30],[10,30]], 'text': '7月10日 05:42', 'score': 0.9}
r = classify_ocr_item(item_ts, [], 1080, 2400)
assert r == CLASS_TIMESTAMP, f'timestamp failed: got {r}'
print(f'timestamp 分类正确: {r}')

# Case 2: system_notification
item_notif = {'box': [[300,500],[700,500],[700,520],[300,520]], 'text': '你已不是群成员', 'score': 0.9}
r = classify_ocr_item(item_notif, [], 1080, 2400)
assert r == CLASS_SYSTEM_NOTIFICATION, f'notification failed: got {r}'
print(f'system_notification 分类正确: {r}')

# Case 3: name_label (avatar at x=50, OCR at x=200, same y)
avatar = {'xyxy': (50, 400, 120, 470), 'class_id': 12, 'conf': 0.9}
item_name = {'box': [[140,420],[250,420],[250,450],[140,450]], 'text': '张三', 'score': 0.9}
r = classify_ocr_item(item_name, [avatar], 1080, 2400)
assert r == CLASS_NAME_LABEL, f'name_label failed: got {r}'
print(f'name_label 分类正确: {r}')

# Case 4: no match
item_unknown = {'box': [[10,10],[200,10],[200,30],[10,30]], 'text': '今天天气不错', 'score': 0.9}
r = classify_ocr_item(item_unknown, [], 1080, 2400)
assert r is None, f'unknown should be None, got {r}'
print(f'未匹配返回 None 正确')

print('所有分类测试通过')
"
```
Expected: all assertions pass, `所有分类测试通过`.

- [x] **Step 3: Commit**

```bash
cd /Users/mac/projects/wechat-yolo-training
git add scripts/auto_label_text.py
git commit -m "feat(auto-label): add text classification for timestamp/notification/name_label"
```

archived-with: 2026-08-22-auto-label-text
---

## Task 5: YOLO coordinate normalization + label dedup + append

**Files:**
- Modify: `scripts/auto_label_text.py` (add `ocr_to_yolo`, `is_duplicate`, `append_labels` functions)

**Interfaces:**
- Consumes: OCR items from Task 3, classifications from Task 4, existing label file
- Produces:
  - `ocr_to_yolo(item: dict, img_w: int, img_h: int) -> str`: returns YOLO label line `"class_id cx cy w h"`
  - `is_duplicate(new_line: str, existing_lines: list[str], threshold: float = 0.01) -> bool`
  - `append_labels(label_path: Path, new_lines: list[str]) -> int`: returns count of lines actually appended

- [x] **Step 1: Implement ocr_to_yolo**

```python
def ocr_to_yolo(item: dict, class_id: int, img_w: int, img_h: int) -> str:
    """
    将 OCR 四角点转为 YOLO 归一化格式字符串: "class_id cx cy w h"。
    坐标基于原始图片尺寸（遮盖图与原图尺寸相同）。
    """
    box = item["box"]
    x_coords = [p[0] for p in box]
    y_coords = [p[1] for p in box]
    cx = ((min(x_coords) + max(x_coords)) / 2) / img_w
    cy = ((min(y_coords) + max(y_coords)) / 2) / img_h
    w = (max(x_coords) - min(x_coords)) / img_w
    h = (max(y_coords) - min(y_coords)) / img_h
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
```

- [x] **Step 2: Implement is_duplicate**

```python
def is_duplicate(new_line: str, existing_lines: list[str], threshold: float = 0.01) -> bool:
    """
    判断 new_line 是否与 existing_lines 中某行重复。
    重复条件：相同 class_id 且中心点距离 < threshold（归一化坐标）。
    """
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
```

- [x] **Step 3: Implement append_labels**

```python
def append_labels(label_path: Path, new_lines: list[str]) -> int:
    """
    将 new_lines 追加到 label_path，跳过已存在的同类重复框。
    返回实际追加的行数。
    """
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
```

- [x] **Step 4: Test ocr_to_yolo + is_duplicate + append_labels**

Run:
```bash
cd /Users/mac/projects/wechat-yolo-training && python -c "
from pathlib import Path
from scripts.auto_label_text import ocr_to_yolo, is_duplicate, append_labels, CLASS_TIMESTAMP

# Test ocr_to_yolo
item = {'box': [[100,200],[300,200],[300,250],[100,250]], 'text': '7月10日 05:42', 'score': 0.9}
line = ocr_to_yolo(item, CLASS_TIMESTAMP, 1080, 2400)
assert line.startswith('14 '), f'class_id wrong: {line}'
print(f'YOLO 行: {line}')

# Test is_duplicate (identical = duplicate)
assert is_duplicate(line, [line]) == True
assert is_duplicate(line, []) == False
print('is_duplicate 测试通过')

# Test append_labels (dry-run to temp file)
import tempfile, os
tmp = Path(tempfile.mktemp(suffix='.txt'))
tmp.write_text('12 0.069176 0.844887 0.100953 0.053023\n')
added = append_labels(tmp, [line])
assert added == 1, f'expected 1 added, got {added}'
content = tmp.read_text()
assert '14 ' in content
print(f'append_labels 追加 {added} 行正确')
os.unlink(tmp)
print('所有标签写入测试通过')
"
```
Expected: all assertions pass.

- [x] **Step 5: Commit**

```bash
cd /Users/mac/projects/wechat-yolo-training
git add scripts/auto_label_text.py
git commit -m "feat(auto-label): add YOLO coord normalization, dedup, and label append"
```

archived-with: 2026-08-22-auto-label-text
---

## Task 6: Wire everything in process_image + dry-run mode

**Files:**
- Modify: `scripts/auto_label_text.py` (add `process_image` function, update `main`)

**Interfaces:**
- Consumes: all functions from Tasks 2-5, YOLO/OCR engines from Task 1
- Produces: `process_image(img_path, label_dir, yolo, ocr, conf, dry_run) -> dict` (returns per-image stats)

- [x] **Step 1: Implement process_image (insert before `main`)**

```python
def process_image(
    img_path: Path,
    label_dir: Path,
    yolo: YOLO,
    ocr_engine: RapidOCR,
    conf: float,
    dry_run: bool,
) -> dict:
    """
    处理单张图片：YOLO 检测 → 遮盖 → OCR → 分类 → 写入标签。
    返回 {"image": name, "detected": N, "ocr": K, "timestamp": T, "notification": S, "name": N_, "appended": A}。
    """
    # 读取原图尺寸
    img = cv2.imread(str(img_path))
    if img is None:
        return {"image": img_path.name, "error": "read_failed"}
    img_h, img_w = img.shape[:2]

    # Step 1-2: YOLO 检测 + 白色遮盖
    masked_path, yolo_boxes, avatar_boxes = detect_and_mask(img_path, yolo, conf)

    # Step 3: OCR
    ocr_items = run_ocr(ocr_engine, masked_path)

    # Step 4: 分类 + 坐标转换
    new_lines: list[str] = []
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

    # Step 5: 写入标签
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
```

- [x] **Step 2: Update main to use process_image and print stats**

Replace the existing `main` function with:

```python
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

    totals = {"timestamp": 0, "system_notification": 0, "name_label": 0, "appended": 0, "errors": 0}

    for i, img_path in enumerate(images, 1):
        stats = process_image(img_path, label_dir, yolo, ocr_engine, args.conf, args.dry_run)
        if "error" in stats:
            totals["errors"] += 1
            print(f"  [{i}/{len(images)}] {stats['image']}: {stats['error']}")
            continue
        for k in ("timestamp", "system_notification", "name_label", "appended"):
            totals[k] += stats[k]
        # 每 10 张输出进度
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
```

- [x] **Step 3: Verify full script runs on the test image (dry-run)**

Run:
```bash
cd /Users/mac/projects/wechat-yolo-training && python scripts/auto_label_text.py --dry-run --image-dir dataset/images/train --label-dir dataset/labels/train 2>&1 | tail -15
```
Expected: prints loading messages, processes 274 images, shows stats for timestamp/system_notification/name_label with non-zero counts. No error.

- [x] **Step 4: Commit**

```bash
cd /Users/mac/projects/wechat-yolo-training
git add scripts/auto_label_text.py
git commit -m "feat(auto-label): wire full pipeline with dry-run mode and stats output"
```

archived-with: 2026-08-22-auto-label-text
---

## Task 7: Single-image verification on test image

**Files:**
- None (validation only, no code changes)

**Interfaces:**
- Uses: complete `scripts/auto_label_text.py` from Tasks 1-6

- [x] **Step 1: Run dry-run on the single test image**

Run:
```bash
cd /Users/mac/projects/wechat-yolo-training && python scripts/auto_label_text.py --dry-run --image-dir dataset/images/train --label-dir /tmp/test_labels 2>&1
```
Expected: completes without error, stats show timestamp/name_label counts > 0.

- [x] **Step 2: Inspect masked image visually**

Run:
```bash
cd /Users/mac/projects/wechat-yolo-training && python -c "
from pathlib import Path
from scripts.auto_label_text import detect_and_mask, load_yolo
yolo = load_yolo('best.pt', 0.3)
img = Path('dataset/images/train/train_978x2176_1080x2400_Screenshot_20260714_191216_001.png')
masked_path, boxes, avatars = detect_and_mask(img, yolo, 0.3)
print(f'遮盖图已保存: {masked_path}')
print(f'总检测框: {len(boxes)}, avatar 框: {len(avatars)}')
"
```
Expected: masked image saved to `/tmp/masked_train_978x2176_1080x2400_Screenshot_20260714_191216_001.png`. Open it and confirm: bubble_text areas are white-masked, avatar/timestamp areas are visible.

- [x] **Step 3: Run actual append on test image (write labels, then revert)**

Run:
```bash
cd /Users/mac/projects/wechat-yolo-training && python -c "
from pathlib import Path
from scripts.auto_label_text import *
from ultralytics import YOLO
from rapidocr_onnxruntime import RapidOCR

yolo = load_yolo('best.pt', 0.3)
ocr_engine = load_ocr(
    '/Users/mac/projects/MHXY/PaddleOCRModels/content/models/PP-OCRv6_det_medium.onnx',
    '/Users/mac/projects/MHXY/PaddleOCRModels/content/models/PP-OCRv6_rec_medium.onnx'
)
img = Path('dataset/images/train/train_978x2176_1080x2400_Screenshot_20260714_191216_001.png')
label_dir = Path('dataset/labels/train')
stats = process_image(img, label_dir, yolo, ocr_engine, 0.3, dry_run=False)
print(stats)
"
```
Expected: `timestamp` and `name_label` counts > 0, `appended` > 0.

Run:
```bash
cd /Users/mac/projects/wechat-yolo-training && git diff dataset/labels/train/train_978x2176_1080x2400_Screenshot_20260714_191216_001.txt
```
Expected: shows appended lines with class IDs 13 and/or 14.

- [x] **Step 4: Revert the test label change**

```bash
cd /Users/mac/projects/wechat-yolo-training && git checkout dataset/labels/train/train_978x2176_1080x2400_Screenshot_20260714_191216_001.txt
```
Expected: label file restored to original state.

archived-with: 2026-08-22-auto-label-text
---

## Task 8: Full run on 274 images + quality spot-check

**Files:**
- None (validation only, no code changes)

**Interfaces:**
- Uses: complete `scripts/auto_label_text.py`

- [x] **Step 1: Run full pipeline (non-dry-run)**

Run:
```bash
cd /Users/mac/projects/wechat-yolo-training && python scripts/auto_label_text.py 2>&1
```
Expected: processes all 274 images, completes in ~8 minutes (PP-OCRv6 ~1.7s/image), outputs stats with timestamp/system_notification/name_label counts.

- [x] **Step 2: Check total label counts before and after**

Run:
```bash
cd /Users/mac/projects/wechat-yolo-training
echo "=== 执行前 ===" && cat dataset/labels/train/*.txt | grep -E '^1[134] ' | wc -l
# (保存上面的输出作为基线)
echo "=== 执行后 ===" && cat dataset/labels/train/*.txt | grep -E '^1[134] ' | wc -l
```
Expected: count increases. Run `grep` to count each class individually:
```bash
echo "11 (system_notification):" && cat dataset/labels/train/*.txt | grep '^11 ' | wc -l
echo "13 (name_label):" && cat dataset/labels/train/*.txt | grep '^13 ' | wc -l
echo "14 (timestamp):" && cat dataset/labels/train/*.txt | grep '^14 ' | wc -l
```

- [x] **Step 3: Spot-check 5 images manually**

For each of 5 randomly selected images, verify:
1. Open the image
2. Read its `.txt` label file
3. Check that new class 11/13/14 labels are visually correct (timestamp in upper area, notification centered, name_label right of avatar)

List the 5 images checked and pass/fail for each.

- [x] **Step 4: Commit**

```bash
cd /Users/mac/projects/wechat-yolo-training
git add dataset/labels/train/*.txt
git commit -m "feat(auto-label): auto-annotate timestamp/notification/name_label for 274 images"
```
