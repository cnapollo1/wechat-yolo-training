#!/usr/bin/env python3
"""生成带中文标注的预览图（用 PIL 渲染中文，替代 cv2.putText）。"""

import sys, cv2, random
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
# auto_label_text.py 在 worktree 里
_worktree_scripts = Path("/Users/mac/projects/wechat-yolo-training/.worktrees/feature/20260820/auto-label-text/scripts")
sys.path.insert(0, str(_worktree_scripts))
from auto_label_text import *
sys.path.insert(0, str(Path(__file__).parent.parent))
from ultralytics import YOLO
from rapidocr_onnxruntime import RapidOCR

# ── PIL 中文渲染 ──────────────────────────────────────────
FONT_PATH = "/System/Library/Fonts/STHeiti Medium.ttc"
FONT_SIZE = 18
FONT = ImageFont.truetype(FONT_PATH, FONT_SIZE)

YOLO_C = {0:(200,200,200), 2:(0,165,255), 3:(128,0,128), 5:(0,200,200),
          7:(0,0,200), 12:(255,0,0), 16:(0,128,0), 17:(255,128,0),
          18:(0,200,200), 21:(128,0,128)}
AUTO_C = {11:(0,255,255), 13:(255,0,0), 14:(0,255,0), 131:(0,100,255)}  # 131=fallback
NAMES = {0:'text',2:'image',3:'voice',5:'quote',7:'card',12:'avatar',
         16:'sticker',17:'avatar_self',18:'banner',21:'voice_self',
         11:'系统通知',13:'昵称',14:'时间'}
FALLBACK_NAMES = {13:'昵称(补漏)'}


def cv2_to_pil(img):
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def pil_to_cv2(img_pil):
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


import numpy as np


def draw_text_pil(draw, text, x, y, color_rgb, font=FONT):
    """在 PIL draw 上画带背景色的文字。"""
    # 背景框
    bbox = font.getbbox(text)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rectangle([x-1, y-th-2, x+tw+2, y+2], fill=(0, 0, 0))
    draw.text((x, y - th), text, font=font, fill=color_rgb)


def main():
    model_path = Path("/Users/mac/projects/wechat-yolo-training/runs/detect/runs/detect/runs/wechat-yolo-v7/weights/best.pt")
    yolo = load_yolo(str(model_path), 0.3)
    ocr = load_ocr(
        "/Users/mac/projects/MHXY/PaddleOCRModels/content/models/PP-OCRv6_det_medium.onnx",
        "/Users/mac/projects/MHXY/PaddleOCRModels/content/models/PP-OCRv6_rec_medium.onnx")

    out_dir = Path("/tmp/auto_label_preview_cn")
    out_dir.mkdir(exist_ok=True)

    label_dir = Path("dataset/labels/train")
    labeled = [(Path(t), [l for l in open(t).readlines() if l.startswith(('11 ', '13 ', '14 '))])
               for t in sorted(str(p) for p in label_dir.glob('*.txt'))]
    labeled = [(t, nl) for t, nl in labeled if nl]
    random.seed(123)
    samples = random.sample(labeled, min(10, len(labeled)))

    for txt, _ in samples:
        img_path = Path("dataset/images/train") / (txt.stem + ".png")
        if not img_path.exists():
            continue
        img_cv = cv2.imread(str(img_path))
        h, w = img_cv.shape[:2]
        img_pil = cv2_to_pil(img_cv)
        draw = ImageDraw.Draw(img_pil)

        # YOLO 检测
        results = yolo(img_cv, conf=0.3, verbose=False)[0]
        avatar_boxes = []
        for box in results.boxes:
            cls = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            color = YOLO_C.get(cls, (128, 128, 128))
            name = NAMES.get(cls, f'cls{cls}')
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            draw_text_pil(draw, f'{name} {float(box.conf[0]):.2f}', x1, y1 - 4, color)
            if cls in (12, 17):
                avatar_boxes.append({'xyxy': (x1, y1, x2, y2), 'class_id': cls})

        # 遮盖图 OCR
        mp, yolo_boxes, avs = detect_and_mask(img_path, yolo, 0.3)
        masked_img = cv2.imread(str(mp))
        ocr_items = run_ocr(ocr, mp)

        detected_names = []
        for item in ocr_items:
            cls = classify_ocr_item(item, avs, w, h)
            if cls:
                box = item['box']
                xc = [p[0] for p in box]
                yc = [p[1] for p in box]
                x1, y1 = int(min(xc)), int(min(yc))
                x2, y2 = int(max(xc)), int(max(yc))
                color = AUTO_C.get(cls, (255, 255, 255))
                name = NAMES.get(cls, f'cls{cls}')
                draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                draw_text_pil(draw, f'{name}: {item["text"]}', x1, y1 - 4, color)
                if cls == 13:
                    detected_names.append(item)

        # avatar 补漏
        extra = ocr_avatar_crops(ocr, masked_img, avs, detected_names, w, h)
        for item in extra:
            box = item['box']
            xc = [p[0] for p in box]
            yc = [p[1] for p in box]
            x1, y1 = int(min(xc)), int(min(yc))
            x2, y2 = int(max(xc)), int(max(yc))
            draw.rectangle([x1, y1, x2, y2], outline=(0, 100, 255), width=2)
            draw_text_pil(draw, f'昵称(补漏): {item["text"]}', x1, y1 - 4, (0, 100, 255))

        img_out = pil_to_cv2(img_pil)
        cv2.imwrite(str(out_dir / f'cn_{txt.stem}.png'), img_out)

    print(f'已生成 {len(samples)} 张中文预览图 -> {out_dir}')


if __name__ == "__main__":
    main()
