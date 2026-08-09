#!/usr/bin/env python3
"""
SAM 自动分割 + LabelStudio 预标注导出

对 dataset/images/train/ 下的每张图:
  1. SAM 自动分割所有区域 → 生成检测框
  2. 导出 LabelStudio 预标注 JSON
  3. 你在 LS 中只需「确认类别」，不用画框

用法:
    python scripts/sam_prelabel.py                     # 训练集所有图
    python scripts/sam_prelabel.py --split val         # 验证集
    python scripts/sam_prelabel.py --image xxx.png     # 单张图
    python scripts/sam_prelabel.py --dry-run           # 只看不做
"""

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

import cv2
import numpy as np
from ultralytics import SAM
from tqdm import tqdm


# 项目根目录
PROJECT = Path(__file__).parent.parent
DEFAULT_IMAGE_DIR = PROJECT / "dataset" / "images" / "train"

# SAM 模型（自动下载）
SAM_MODEL = "sam2_b.pt"  # sam2_b.pt / sam2_l.pt / sam2_t.pt


def sam_prelabel(image_dir: str, dry_run: bool = False):
    """对目录下所有图片运行 SAM，生成 LabelStudio 预标注 JSON"""
    image_dir = Path(image_dir)
    if not image_dir.exists():
        print(f"[ERROR] 目录不存在: {image_dir}")
        return

    images = sorted(image_dir.glob("*"))
    images = [f for f in images if f.suffix.lower() in (".png", ".jpg", ".jpeg")]
    if not images:
        print(f"[ERROR] 目录中没有图片: {image_dir}")
        return

    print(f"图片数: {len(images)}")
    print(f"加载 SAM 模型: {SAM_MODEL} ...")
    model = SAM(SAM_MODEL)
    print("SAM 加载完成\n")

    prelabels = []  # LabelStudio 预标注格式

    for img_path in tqdm(images, desc="SAM 分割"):
        # 读图
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        # SAM 推理
        results = model(img, conf=0.1, iou=0.6)

        if len(results) == 0 or results[0].masks is None:
            # SAM 没检测到任何东西 → 跳过（少数情况）
            continue

        masks = results[0].masks.data.cpu().numpy()
        boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()

        # 构建该图片的预标注结果
        img_uid = img_path.stem
        ls_results = []

        for i, (mask, box_xyxy) in enumerate(zip(masks, boxes_xyxy)):
            x1, y1, x2, y2 = map(float, box_xyxy)

            # 过滤太小的框（< 图片面积 0.5%）
            box_area = (x2 - x1) * (y2 - y1)
            img_area = w * h
            if box_area < img_area * 0.005:
                continue

            # 提取 mask 轮廓（用于 LabelStudio 的 RLE 或多边形）
            mask_bin = (mask > 0.5).astype(np.uint8)
            contours, _ = cv2.findContours(
                mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            # 用外接矩形（LabelStudio 可以直接用 bbox）
            result = {
                "id": f"{img_uid}_sam_{i}",
                "type": "rectanglelabels",
                "from_name": "label",
                "to_name": "image",
                "original_width": w,
                "original_height": h,
                "image_rotation": 0,
                "value": {
                    "rotation": 0,
                    "x": x1 / w * 100,  # LabelStudio 用百分比
                    "y": y1 / h * 100,
                    "width": (x2 - x1) / w * 100,
                    "height": (y2 - y1) / h * 100,
                    "rectanglelabels": ["unlabeled"],  # 待你分配类别
                },
                "score": float(results[0].boxes.conf[i].cpu().numpy()),
            }
            ls_results.append(result)

        if not ls_results:
            continue

        # LabelStudio 预标注格式
        prelabels.append(
            {
                "data": {
                    "image": f"/data/upload/{img_path.name}",  # LS 内部路径
                },
                "predictions": [
                    {
                        "model": {"version": "sam2"},
                        "score": 0.5,
                        "result": ls_results,
                    }
                ],
            }
        )

    if not prelabels:
        print("[WARN] SAM 没有在任何图片上检测到区域")
        print("      可能原因是 SAM 模型对低分辨率截图不敏感")
        print("      可以尝试将图片缩放到 640 以上再分割")
        return

    # 导出
    output_path = Path(image_dir).parent / "sam_prelabels.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(prelabels, f, ensure_ascii=False, indent=2)

    total_boxes = sum(len(p["predictions"][0]["result"]) for p in prelabels)
    avg_boxes = total_boxes / len(prelabels) if prelabels else 0

    print(f"\n预标注完成:")
    print(f"  图片数:       {len(prelabels)}")
    print(f"  总检测框数:   {total_boxes}")
    print(f"  平均每张框数: {avg_boxes:.1f}")
    print(f"  输出文件:     {output_path}")
    print(f"\n下一步:")
    print(f"  1. 在 LabelStudio 中创建项目")
    print(f"  2. 导入图片 → 选择 dataset/images/train/")
    print(f"  3. Settings → Pre-annotations → Upload: {output_path}")
    print(f"  4. 打开标注界面 → 每个框已被 SAM 画好")
    print(f"  5. 你只需要把 'unlabeled' 改成正确的类别名")
    print(f"\n注意: 预标注的类别全是 'unlabeled'，你需要逐个分配真实类别。")
    print(f"      但省掉了画框的步骤，预计可节省 70-80% 时间。")


def main():
    parser = argparse.ArgumentParser(description="SAM 预标注 → LabelStudio")
    parser.add_argument("--image-dir", "-d", default=str(DEFAULT_IMAGE_DIR),
                        help="图片目录")
    parser.add_argument("--dry-run", action="store_true",
                        help="只输出统计，不运行 SAM（用于检查图片数量）")
    args = parser.parse_args()

    if args.dry_run:
        image_dir = Path(args.image_dir)
        images = list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpg"))
        print(f"图片目录: {image_dir}")
        print(f"图片数量: {len(images)}")
        if images:
            print(f"示例: {images[0].name}")
        return

    sam_prelabel(args.image_dir)


if __name__ == "__main__":
    main()
