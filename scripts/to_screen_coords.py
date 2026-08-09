#!/usr/bin/env python3
"""
YOLO 检测结果 → 屏幕坐标还原。

训练时图片被裁剪过，YOLO 输出的是裁剪图上的归一化坐标。
此脚本演示如何还原回屏幕坐标。

用法:
    python scripts/to_screen_coords.py \
        --box 0.5 0.3 0.2 0.1 \
        --uid train_500x1088_xxx

输出的坐标可直接用于 C# 实现参考。
"""

import argparse
import json
from pathlib import Path


def load_mapping(path="dataset/screen_coords.json"):
    with open(path) as f:
        return json.load(f)


def to_screen(box_cx, box_cy, box_w, box_h, info: dict):
    """
    将 YOLO 在裁剪图上的检测框还原到屏幕坐标。

    Args:
        box_cx, box_cy, box_w, box_h: YOLO 输出（归一化 0-1）
        info: 该图片的坐标参数（来自 screen_coords.json）

    Returns:
        (scr_x, scr_y, scr_w, scr_h) 屏幕物理像素坐标
    """
    crop_l = info["crop_left"]
    crop_t = info["crop_top"]
    crop_w = info["crop_w"]
    crop_h = info["crop_h"]
    scale_x = info["scale_x"]
    scale_y = info["scale_y"]

    # 1. 裁剪图坐标 → 原始图坐标
    img_x = box_cx * crop_w + crop_l
    img_y = box_cy * crop_h + crop_t
    img_w = box_w * crop_w
    img_h = box_h * crop_h

    # 2. 原始图坐标 → 屏幕坐标
    scr_x = img_x * scale_x
    scr_y = img_y * scale_y
    scr_w = img_w * scale_x
    scr_h = img_h * scale_y

    return round(scr_x), round(scr_y), round(scr_w), round(scr_h)


def main():
    parser = argparse.ArgumentParser(description="YOLO 检测结果 → 屏幕坐标还原")
    parser.add_argument("--box", nargs=4, type=float, required=True,
                        help="YOLO 输出: cx cy w h (归一化 0-1)")
    parser.add_argument("--uid", required=True,
                        help="图片 ID (screen_coords.json 中的 key)")
    parser.add_argument("--mapping", default="dataset/screen_coords.json",
                        help="坐标映射文件")
    args = parser.parse_args()

    mapping = load_mapping(args.mapping)
    info = mapping.get(args.uid)
    if info is None:
        print(f"[ERROR] 未找到 UID: {args.uid}")
        return

    scr = to_screen(*args.box, info)
    print(f"裁剪图坐标: cx={args.box[0]:.4f} cy={args.box[1]:.4f} "
          f"w={args.box[2]:.4f} h={args.box[3]:.4f}")
    print(f"屏幕坐标:   x={scr[0]} y={scr[1]} w={scr[2]} h={scr[3]}")
    print()
    print(f"/* C# 还原函数参考 */")
    print(f"var box = new YoloBox {{ Cx={args.box[0]}f, Cy={args.box[1]}f, "
          f"W={args.box[2]}f, H={args.box[3]}f }};")
    print(f"var info = new CropInfo {{")
    print(f"    CropLeft={info['crop_left']}, CropTop={info['crop_top']},")
    print(f"    CropWidth={info['crop_w']}, CropHeight={info['crop_h']},")
    print(f"    ScaleX={info['scale_x']}f, ScaleY={info['scale_y']}f")
    print(f"}};")
    print(f"var screenBox = box.ToScreen(info);")


if __name__ == "__main__":
    main()
