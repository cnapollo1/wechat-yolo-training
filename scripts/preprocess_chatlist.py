#!/usr/bin/env python3
"""
聊天列表截图预处理：拆分 train/val 并创建空标签文件。

用法:
    python scripts/preprocess_chatlist.py                     # 默认参数
    python scripts/preprocess_chatlist.py --val-ratio 0.2    # 验证集比例
    python scripts/preprocess_chatlist.py --seed 123         # 自定义随机种子
"""

import argparse
import random
import shutil
import sys
from pathlib import Path

PROJECT = Path(__file__).parent.parent
RAW_DIR = PROJECT / "chatlist" / "raw"
IMAGES_DIR = PROJECT / "chatlist" / "images"
LABELS_DIR = PROJECT / "chatlist" / "labels"


def main():
    parser = argparse.ArgumentParser(description="聊天列表截图预处理")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--raw-dir", default=str(RAW_DIR), help="原始截图目录")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    if not raw_dir.is_dir():
        print(f"错误: 原始截图目录不存在 {raw_dir}")
        print(f"请先将截图放入 {raw_dir}/")
        sys.exit(1)

    # 收集所有 PNG
    images = sorted(raw_dir.glob("*.png"))
    if not images:
        print(f"错误: {raw_dir} 下没有 PNG 图片")
        sys.exit(1)

    print(f"找到 {len(images)} 张原始截图")

    # 随机拆分
    random.seed(args.seed)
    indices = list(range(len(images)))
    random.shuffle(indices)
    split = int(len(indices) * (1 - args.val_ratio))
    train_indices = sorted(indices[:split])
    val_indices = sorted(indices[split:])

    print(f"训练集: {len(train_indices)} 张")
    print(f"验证集: {len(val_indices)} 张")

    # 创建目录
    for d in [IMAGES_DIR / "train", IMAGES_DIR / "val",
              LABELS_DIR / "train", LABELS_DIR / "val"]:
        d.mkdir(parents=True, exist_ok=True)

    # 复制文件
    for idx, img_path in [(i, images[i]) for i in train_indices]:
        dst_img = IMAGES_DIR / "train" / img_path.name
        dst_lbl = LABELS_DIR / "train" / f"{img_path.stem}.txt"
        shutil.copy2(img_path, dst_img)
        if not dst_lbl.exists():
            dst_lbl.touch()

    for idx, img_path in [(i, images[i]) for i in val_indices]:
        dst_img = IMAGES_DIR / "val" / img_path.name
        dst_lbl = LABELS_DIR / "val" / f"{img_path.stem}.txt"
        shutil.copy2(img_path, dst_img)
        if not dst_lbl.exists():
            dst_lbl.touch()

    # 验证
    train_imgs = list((IMAGES_DIR / "train").glob("*.png"))
    val_imgs = list((IMAGES_DIR / "val").glob("*.png"))
    train_lbls = list((LABELS_DIR / "train").glob("*.txt"))
    val_lbls = list((LABELS_DIR / "val").glob("*.txt"))

    print(f"\n完成!")
    print(f"  images/train/: {len(train_imgs)} 张图片")
    print(f"  images/val/:   {len(val_imgs)} 张图片")
    print(f"  labels/train/: {len(train_lbls)} 个标签文件")
    print(f"  labels/val/:   {len(val_lbls)} 个标签文件")

    if len(train_imgs) != len(train_lbls) or len(val_imgs) != len(val_lbls):
        print("\n警告: 图片和标签数量不匹配!")
        sys.exit(1)

    print("\n下一步:")
    print("  1. 用 Label Studio 标注图片")
    print("  2. 或运行 scripts/auto_label_chatlist.py 自动预标注")


if __name__ == "__main__":
    main()
