#!/usr/bin/env python3
"""
标注检查工具。

检查 YOLO 格式标注文件，确保:
  1. 每个 .txt 对应一个 .jpg/.png
  2. 坐标在 [0, 1] 范围内
  3. 类别 ID 在有效范围内
  4. 统计各类别数量

用法:
    python scripts/check_labels.py dataset/labels/train
"""

import argparse
from collections import Counter
from pathlib import Path

# wechat.yaml 中的类别
CLASSES = [
    "bubble_text",
    "bubble_text_self",
    "bubble_image",
    "bubble_voice",
    "bubble_video",
    "bubble_quote",
    "bubble_forward",
    "card_share",
    "redpacket",
    "transfer",
    "call_record",
    "system_notification",
    "avatar_other",
    "name_label",
    "timestamp",
    "unread_badge",
    "sticker",
    "avatar_self",
    "bubble_image_self",
    "bubble_voice_self",
    "bubble_video_self",
    "bubble_quote_self",
    "bubble_forward_self",
    "card_share_self",
    "redpacket_self",
    "transfer_self",
    "call_record_self",
    "sticker_self",    "notification_banner",
    "group_announcement",]


def check(args):
    label_dir = Path(args.labels)
    if not label_dir.is_dir():
        print(f"[ERROR] 目录不存在: {label_dir}")
        return

    txt_files = sorted(label_dir.glob("*.txt"))
    if not txt_files:
        print(f"[WARN] 没有找到 .txt 文件: {label_dir}")
        print(f"       请先运行 convert_labelstudio.py")
        return

    total_boxes = 0
    errors = []
    class_counts = Counter()

    for txt_path in txt_files:
        # 检查对应的图片是否存在
        for ext in [".jpg", ".jpeg", ".png", ".webp"]:
            img_path = txt_path.with_suffix(ext)
            if img_path.exists():
                break
        else:
            # 也可能图片在 ../images/ 下
            img_in_images = label_dir.parent / "images" / txt_path.with_suffix(".png").name
            if not img_in_images.exists():
                errors.append(f"{txt_path.name}: 找不到对应的图片文件")

        with open(txt_path) as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"{txt_path.name}:{line_num} 格式错误 (需要5个值)")
                    continue

                try:
                    cls_id = int(parts[0])
                    x, y, w, h = map(float, parts[1:])
                except ValueError:
                    errors.append(f"{txt_path.name}:{line_num} 数值解析失败")
                    continue

                if cls_id < 0 or cls_id >= len(CLASSES):
                    errors.append(f"{txt_path.name}:{line_num} 类别ID {cls_id} 超出范围")
                    continue

                for val, name in [(x, "x_center"), (y, "y_center"), (w, "width"), (h, "height")]:
                    if val < 0 or val > 1:
                        errors.append(f"{txt_path.name}:{line_num} {name}={val:.4f} 超出 [0,1]")
                        break

                class_counts[cls_id] += 1
                total_boxes += 1

    # 输出报告
    print(f"标注检查报告: {label_dir}")
    print(f"  .txt 文件数: {len(txt_files)}")
    print(f"  总标注框数: {total_boxes}")
    print()
    print("  各类别数量:")
    for cls_id in range(len(CLASSES)):
        count = class_counts.get(cls_id, 0)
        bar = "█" * min(count // 5, 50) + (" " if count > 0 else "")
        print(f"    {cls_id}: {CLASSES[cls_id]:20s}  {count:4d}  {bar}")
    print()
    if errors:
        print(f"  ⚠️  发现 {len(errors)} 个问题:")
        for err in errors[:20]:
            print(f"    - {err}")
        if len(errors) > 20:
            print(f"    ... 还有 {len(errors) - 20} 个")
    else:
        print(f"  ✅ 全部通过")


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO 标注检查工具")
    parser.add_argument("labels", help="labels 目录路径")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    check(args)
