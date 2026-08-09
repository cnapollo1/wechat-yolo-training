#!/usr/bin/env python3
"""
微信截图预处理：裁剪 → 拆分训练/验证集 → 记录坐标映射

从 ImageSrc/WX/ 读取原始截图，按目录名中的 crop 参数裁剪，
输出到 dataset/images/{train,val}/，同时生成 screen_coords.json
用于推理时结果还原回屏幕坐标。

目录名格式:
  {img_w}x{img_h}_{scr_w}x{scr_h}_({crop_l}_{crop_t}-{crop_r}_{crop_b})
    例: 500x1088_1080x2340_(5_90-496_973)
"""

import json
import os
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

# 项目根目录
PROJECT = Path(__file__).parent.parent
IMAGE_SRC = PROJECT / "ImageSrc" / "WX"
OUTPUT_IMAGES = PROJECT / "dataset" / "images"
OUTPUT_MAPPING = PROJECT / "dataset" / "screen_coords.json"

# 训练/验证比例
VAL_RATIO = 0.2

# 目录名正则:
#  500x1088_1080x2340_(5_90-496_973)
DIR_PATTERN = re.compile(
    r"^(\d+)x(\d+)_(\d+)x(\d+)_\((\d+)_(\d+)-(\d+)_(\d+)\)$"
)


def parse_dirname(name: str) -> dict | None:
    """解析目录名为参数字典"""
    m = DIR_PATTERN.match(name)
    if not m:
        return None
    img_w, img_h, scr_w, scr_h, cl, ct, cr, cb = map(int, m.groups())
    return {
        "img_w": img_w,
        "img_h": img_h,
        "scr_w": scr_w,
        "scr_h": scr_h,
        "crop_left": cl,
        "crop_top": ct,
        "crop_right": cr,
        "crop_bottom": cb,
        "crop_w": cr - cl,
        "crop_h": cb - ct,
        "scale_x": scr_w / img_w,
        "scale_y": scr_h / img_h,
    }


def collect_images(src_dir: Path) -> list[tuple[Path, dict, str]]:
    """
    遍历 ImageSrc/WX/，收集所有截图。

    返回: [(图片路径, 坐标参数, 分组名), ...]
          分组名 = "单聊" / "群聊"，用于跨分辨率均匀拆分
    """
    items = []
    for dir_entry in sorted(src_dir.iterdir()):
        if not dir_entry.is_dir():
            continue
        info = parse_dirname(dir_entry.name)
        if info is None:
            continue

        # 遍历 单聊/群聊 子目录
        for sub_dir in sorted(dir_entry.iterdir()):
            if not sub_dir.is_dir():
                continue
            group = sub_dir.name  # "单聊" 或 "群聊"

            for img_file in sorted(sub_dir.glob("*")):
                if img_file.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                    continue
                items.append((img_file, info, group))

    return items


def crop_and_save(src_path: Path, info: dict, dst_path: Path) -> bool:
    """裁剪图片并保存"""
    img = cv2.imread(str(src_path))
    if img is None:
        print(f"  [WARN] 无法读取: {src_path}", file=sys.stderr)
        return False

    h_actual, w_actual = img.shape[:2]
    # 验证图片尺寸与目录名是否一致
    if w_actual != info["img_w"] or h_actual != info["img_h"]:
        print(f"  [WARN] {src_path.name}: "
              f"实际 {w_actual}x{h_actual} ≠ 目录名 {info['img_w']}x{info['img_h']}",
              file=sys.stderr)
        # 以实际为准，重新计算缩放
        info = {**info,
                "scale_x": info["scr_w"] / w_actual,
                "scale_y": info["scr_h"] / h_actual}

    cropped = img[info["crop_top"]:info["crop_bottom"],
                  info["crop_left"]:info["crop_right"]]
    if cropped.size == 0:
        print(f"  [ERROR] 裁剪后为空: {src_path}", file=sys.stderr)
        return False

    cv2.imwrite(str(dst_path), cropped)
    return True


def split_and_process(items: list):
    """按 单聊/群聊 分层拆分成 train/val，裁剪输出"""
    # 事先创建目录
    for split in ("train", "val"):
        (OUTPUT_IMAGES / split).mkdir(parents=True, exist_ok=True)

    # 按分组分层采样
    from collections import defaultdict
    groups: dict = defaultdict(list)
    for img_path, info, group in items:
        groups[group].append((img_path, info))

    train_items = []
    val_items = []
    rng = np.random.default_rng(42)

    for group, members in sorted(groups.items()):
        rng.shuffle(members)
        n_val = max(1, int(len(members) * VAL_RATIO))
        val_items.extend(members[:n_val])
        train_items.extend(members[n_val:])

    print(f"总图片: {len(items)}")
    print(f"  训练: {len(train_items)}")
    print(f"  验证: {len(val_items)}")

    # 处理训练集
    mapping = {}
    for img_path, info in train_items:
        uid = f"train_{img_path.stem}"
        dst = OUTPUT_IMAGES / "train" / f"{uid}.png"
        if crop_and_save(img_path, info, dst):
            mapping[uid] = info
            mapping[uid]["original"] = str(img_path)

    # 处理验证集
    for img_path, info in val_items:
        uid = f"val_{img_path.stem}"
        dst = OUTPUT_IMAGES / "val" / f"{uid}.png"
        if crop_and_save(img_path, info, dst):
            mapping[uid] = info
            mapping[uid]["original"] = str(img_path)

    # 保存坐标映射
    with open(OUTPUT_MAPPING, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
    print(f"\n坐标映射已保存: {OUTPUT_MAPPING}")

    # 统计训练集图片数
    n_train = len(list((OUTPUT_IMAGES / "train").glob("*")))
    n_val = len(list((OUTPUT_IMAGES / "val").glob("*")))
    print(f"\n最终输出:")
    print(f"  dataset/images/train/: {n_train} 张")
    print(f"  dataset/images/val/  : {n_val} 张")


def main():
    if not IMAGE_SRC.exists():
        print(f"[ERROR] 源目录不存在: {IMAGE_SRC}")
        print(f"        请先创建 {IMAGE_SRC} 并放入截图")
        sys.exit(1)

    items = collect_images(IMAGE_SRC)
    if not items:
        print(f"[ERROR] 未找到截图")
        print(f"        目录格式应为: {IMAGE_SRC}/<解析度>_(crop)/<单聊|群聊>/*.png")
        sys.exit(1)

    split_and_process(items)


if __name__ == "__main__":
    main()
