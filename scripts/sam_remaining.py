#!/usr/bin/env python3
"""
对未标注的图片跑 SAM 分割，输出 LabelStudio 预标注 JSON。
支持断点续跑（每 10 张保存一次）。
"""

import json, os, cv2, time, sys
from pathlib import Path
from ultralytics import SAM
import numpy as np

OUT = Path("dataset") / "sam_prelabels_224.json"
CHECKPOINT = Path("dataset") / "sam_prelabels_224_checkpoint.json"

CLS_NAMES = ["bubble_text","bubble_text_self","bubble_image","bubble_voice","bubble_video",
             "bubble_quote","bubble_forward","card_share","redpacket","transfer",
             "call_record","system_notification","avatar_other","name_label","timestamp",
             "unread_badge","sticker","avatar_self","notification_banner","group_announcement"]

def to_serializable(v):
    if isinstance(v, (np.floating, float)): return float(v)
    if isinstance(v, (np.integer, int)): return int(v)
    if isinstance(v, np.ndarray): return v.tolist()
    return v

# 已标注的图片
labeled = {f.stem for f in Path("dataset/labels/train").glob("*.txt")}
all_imgs = sorted(Path("dataset/images/train").glob("*.png"))
remaining = [f for f in all_imgs if f.stem not in labeled][:50]  # 先跑 50

print(f"本次处理: {len(remaining)} 张")

model = SAM("sam2_t.pt")
results_data = []
start_time = time.time()

for idx, img_path in enumerate(remaining):
    img = cv2.imread(str(img_path))
    if img is None: continue
    h, w = img.shape[:2]

    try:
        res = model(img_path, conf=0.1, iou=0.6, device="mps", verbose=False)
    except Exception as e:
        print(f"\n  [ERR] {img_path.name}: {e}")
        continue

    if len(res) == 0 or res[0].masks is None:
        continue

    ls_results = []
    boxes = res[0].boxes
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
        bw, bh = x2 - x1, y2 - y1
        area_ratio = (bw * bh) / (w * h)
        if area_ratio < 0.005 or area_ratio > 0.95:
            continue

        ls_results.append({
            "id": f"sam_{img_path.stem}_{i}",
            "type": "rectanglelabels",
            "from_name": "label",
            "to_name": "image",
            "original_width": w, "original_height": h, "image_rotation": 0,
            "value": {
                "rotation": 0,
                "x": to_serializable(x1 / w * 100),
                "y": to_serializable(y1 / h * 100),
                "width": to_serializable(bw / w * 100),
                "height": to_serializable(bh / h * 100),
                "rectanglelabels": ["unlabeled"],
            },
            "score": to_serializable(boxes.conf[i].item()),
        })

    if ls_results:
        results_data.append({
            "data": {"image": f"/data/upload/{img_path.name}"},
            "predictions": [{"model": {"version": "sam2"}, "score": 0.5, "result": ls_results}],
        })

    if (idx + 1) % 10 == 0:
        with open(CHECKPOINT, "w") as f:
            json.dump(results_data, f, ensure_ascii=False, indent=2)
        elapsed = time.time() - start_time
        print(f"  [{idx+1}/{len(remaining)}] {elapsed:.0f}s", flush=True)

with open(OUT, "w") as f:
    json.dump(results_data, f, ensure_ascii=False, indent=2)

total = sum(len(p["predictions"][0]["result"]) for p in results_data)
elapsed = time.time() - start_time
print(f"\n完成 {len(results_data)} 张, {total} 框, {elapsed:.0f}s")
print(f"输出: {OUT}")
