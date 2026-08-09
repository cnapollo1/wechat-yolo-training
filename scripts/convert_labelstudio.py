#!/usr/bin/env python3
"""
LabelStudio COCO JSON → YOLO .txt 转换

你在完整截图上标注，坐标在完整图空间。
此脚本读取 crop 参数，将坐标转换到裁剪区域再归一化。

用法:
    python scripts/convert_labelstudio.py \
        --coco labelstudio_export.json \
        --mapping dataset/screen_coords.json \
        --output dataset/labels/train
"""

import argparse
import json
import os
import sys
from pathlib import Path


# YOLO 类别名 → ID（与 wechat.yaml 一致）
CLASS_MAP = {
    "bubble_text": 0, "bubble_text_self": 1,
    "bubble_image": 2, "bubble_voice": 3, "bubble_video": 4,
    "bubble_quote": 5, "bubble_forward": 6, "card_share": 7,
    "redpacket": 8, "transfer": 9, "call_record": 10,
    "system_notification": 11, "avatar_other": 12,
    "name_label": 13, "timestamp": 14, "unread_badge": 15,
    "sticker": 16, "avatar_self": 17,
    "notification_banner": 18, "group_announcement": 19,
    "bubble_image_self": 20, "bubble_voice_self": 21, "bubble_video_self": 22,
    "bubble_quote_self": 23, "bubble_forward_self": 24, "card_share_self": 25,
    "redpacket_self": 26, "transfer_self": 27, "call_record_self": 28,
    "sticker_self": 29,
}


def load_mapping(path: str) -> dict:
    """加载 screen_coords.json"""
    with open(path) as f:
        return json.load(f)


def find_mapping(uid: str, mapping: dict) -> dict | None:
    """按文件名（不含路径）匹配映射条目"""
    # uid 可以是完整文件名或 stem
    stem = Path(uid).stem
    for key, info in mapping.items():
        if stem in key or stem in info.get("original", ""):
            return info
    return None


def convert(args):
    # 加载映射
    mapping = load_mapping(args.mapping) if args.mapping else {}

    # 加载 COCO JSON
    with open(args.coco) as f:
        data = json.load(f)

    images = {img["id"]: img for img in data["images"]}
    categories = {cat["id"]: cat["name"] for cat in data["categories"]}

    annotations: dict = {}
    for ann in data["annotations"]:
        annotations.setdefault(ann["image_id"], []).append(ann)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    skipped = 0
    no_mapping = 0

    for img_id, anns in annotations.items():
        img = images[img_id]
        fname = img["file_name"]

        # 查找 crop 参数
        info = find_mapping(fname, mapping)
        if info is None:
            print(f"  [SKIP] 找不到映射: {fname}", file=sys.stderr)
            no_mapping += 1
            continue

        crop_l = info["crop_left"]
        crop_t = info["crop_top"]
        crop_w = info["crop_w"]
        crop_h = info["crop_h"]

        # 图片原始尺寸
        img_w, img_h = img["width"], img["height"]

        # 验证
        if img_w != info["img_w"] or img_h != info["img_h"]:
            print(f"  [WARN] {fname}: "
                  f"JSON 尺寸 {img_w}x{img_h} ≠ 目录名 {info['img_w']}x{info['img_h']}",
                  file=sys.stderr)

        lines = []
        for ann in anns:
            cat_name = categories.get(ann.get("category_id", -1))
            if cat_name not in CLASS_MAP:
                continue

            class_id = CLASS_MAP[cat_name]
            x, y, bw, bh = ann["bbox"]  # COCO: [x, y, w, h] 完整图空间

            # 框的中心
            cx = x + bw / 2
            cy = y + bh / 2

            # ----------------------------------------------------------------
            # 坐标转换: 完整图空间 → 裁剪图空间 → 归一化
            # ----------------------------------------------------------------
            # 1. 只保留在裁剪区域内的框（整个框或部分在区域内）
            #    如果框完全在裁剪区域外，跳过
            if cx < crop_l or cx > crop_l + crop_w or \
               cy < crop_t or cy > crop_t + crop_h:
                continue

            # 2. 转换到裁剪图空间
            crop_cx = cx - crop_l
            crop_cy = cy - crop_t

            # 3. 框宽高不需要移动，但需要裁剪到边界
            norm_cx = crop_cx / crop_w
            norm_cy = crop_cy / crop_h
            norm_w = bw / crop_w
            norm_h = bh / crop_h

            # 4. 裁到 [0, 1] 范围并过滤太小框
            norm_cx = max(0, min(1, norm_cx))
            norm_cy = max(0, min(1, norm_cy))
            norm_w = max(0, min(1, norm_w))
            norm_h = max(0, min(1, norm_h))

            if norm_w < 0.003 or norm_h < 0.003:
                continue  # 太小，忽略

            lines.append(
                f"{class_id} {norm_cx:.6f} {norm_cy:.6f} "
                f"{norm_w:.6f} {norm_h:.6f}"
            )

        if not lines:
            skipped += 1
            continue

        # 写 .txt（与预处理后的图片同名）
        # mapping 的 UID 格式是 train_xxx 或 val_xxx
        # 找到匹配的 UID
        matched_uid = None
        for uid, m in mapping.items():
            if Path(m.get("original", "")).stem == Path(fname).stem:
                matched_uid = uid
                break

        if matched_uid is None:
            # 用原始文件名
            matched_uid = Path(fname).stem

        txt_path = output_dir / f"{matched_uid}.txt"
        with open(txt_path, "w") as f:
            f.write("\n".join(lines))
        converted += 1

    total = len(annotations)
    print(f"转换完成:")
    print(f"  COCO:  {args.coco}")
    print(f"  输出:  {args.output}")
    print(f"  总图片: {total}")
    print(f"  成功:   {converted}")
    print(f"  跳过:   {skipped}（标注全在裁剪区外）")
    if no_mapping:
        print(f"  无映射: {no_mapping}（screen_coords.json 中找不到）")


def parse_args():
    parser = argparse.ArgumentParser(
        description="LabelStudio COCO → YOLO 格式转换（完整图→裁剪图→归一化）"
    )
    parser.add_argument("--coco", "-c", required=True,
                        help="LabelStudio 导出的 COCO JSON")
    parser.add_argument("--mapping", "-m",
                        default="dataset/screen_coords.json",
                        help="裁剪映射文件")
    parser.add_argument("--output", "-o", required=True,
                        help="输出目录 (dataset/labels/train 或 val)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    convert(args)
