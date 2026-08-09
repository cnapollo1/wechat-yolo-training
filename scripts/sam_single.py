#!/usr/bin/env python3
"""对未标注的单聊截图跑 SAM 分割"""
import json, os, cv2, time
from pathlib import Path
from ultralytics import SAM
import numpy as np

OUT = Path("dataset") / "sam_prelabels_single.json"
CLS_NAMES = ["bubble_text","bubble_text_self","bubble_image","bubble_voice","bubble_video",
             "bubble_quote","bubble_forward","card_share","redpacket","transfer",
             "call_record","system_notification","avatar_other","name_label","timestamp",
             "unread_badge","sticker","avatar_self","notification_banner","group_announcement"]

def to_serializable(v):
    if isinstance(v, (np.floating, float)): return float(v)
    if isinstance(v, (np.integer, int)): return int(v)
    return v

# 收集原始单聊文件
single_names = set()
for res_dir in sorted(Path("ImageSrc/WX").iterdir()):
    if not res_dir.is_dir(): continue
    d = res_dir / "单聊"
    if d.exists():
        for f in d.glob("*.png"):
            single_names.add(f.name)

labeled = {f.stem for f in Path("dataset/labels/train").glob("*.txt")}

# 找出未标的单聊
imgs = sorted(Path("dataset/images/train").glob("*.png"))
to_process = []
for f in imgs:
    if f.stem not in labeled:
        for s in single_names:
            if s[:-4] in f.stem:
                to_process.append(f)
                break

print(f"需要 SAM 预标的单聊: {len(to_process)} 张")
print(f"预计: ~{len(to_process)*14.5//60} 分钟")

model = SAM("sam2_t.pt")
results_data = []
start = time.time()

for idx, img_path in enumerate(to_process[:50]):  # 先跑 50 张
    img = cv2.imread(str(img_path))
    if img is None: continue
    h, w = img.shape[:2]

    try:
        res = model(img_path, conf=0.1, iou=0.6, device="mps", verbose=False)
    except:
        continue

    if len(res) == 0 or res[0].masks is None:
        continue

    ls_results = []
    boxes = res[0].boxes
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
        bw, bh = x2 - x1, y2 - y1
        if (bw * bh) / (w * h) < 0.005 or (bw * bh) / (w * h) > 0.95:
            continue
        ls_results.append({
            "id": f"sam_{img_path.stem}_{i}", "type": "rectanglelabels",
            "from_name": "label", "to_name": "image",
            "original_width": w, "original_height": h, "image_rotation": 0,
            "value": {"rotation": 0, "x": to_serializable(x1/w*100),
                      "y": to_serializable(y1/h*100), "width": to_serializable(bw/w*100),
                      "height": to_serializable(bh/h*100), "rectanglelabels": ["unlabeled"]},
            "score": to_serializable(boxes.conf[i].item()),
        })
    if ls_results:
        results_data.append({
            "data": {"image": f"/data/upload/{img_path.name}"},
            "predictions": [{"model": {"version": "sam2"}, "score": 0.5, "result": ls_results}],
        })

    if (idx+1) % 10 == 0:
        with open(OUT, "w") as f:
            json.dump(results_data, f, ensure_ascii=False, indent=2)
        print(f"  [{idx+1}/50] {time.time()-start:.0f}s", flush=True)

with open(OUT, "w") as f:
    json.dump(results_data, f, ensure_ascii=False, indent=2)

total = sum(len(p["predictions"][0]["result"]) for p in results_data)
print(f"\n完成 {len(results_data)} 张, {total} 框, {time.time()-start:.0f}s")
print(f"输出: {OUT}")
