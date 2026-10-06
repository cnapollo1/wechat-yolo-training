#!/usr/bin/env python3
"""
把裁剪域标注反变换回完整屏，生成完整屏训练集（治本阶段）。

训练图 = 完整手机屏 crop 出的聊天区，标签为相对裁剪图的归一化坐标。
生产输入 = 完整手机屏。本脚本把标注映射回完整屏，产出可直接重训的数据集。

用法:
    python scripts/remap_labels_to_full.py
输出:
    dataset_full/images/{train,val}/<key>.png
    dataset_full/labels/{train,val}/<key>.txt
"""

import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
IMAGE_SRC = ROOT / "ImageSrc" / "WX"
COORDS = ROOT / "dataset" / "screen_coords.json"
LABELS_TRAIN = ROOT / "dataset" / "labels" / "train"
OUT = ROOT / "dataset_full"

# 只处理 978x2176 族（生产 1080x2400 同域；500x1088 族仅 91 框近似噪声）
FAMILY_W = 978
VAL_RATIO = 0.10
SEED = 42


def remap(info, box):
    """crop 归一化框 → 完整图归一化框。box=(cx,cy,w,h)。返回 (新框, reason)。"""
    cx, cy, w, h = box
    fcx = (cx * info["crop_w"] + info["crop_left"]) / info["img_w"]
    fcy = (cy * info["crop_h"] + info["crop_top"]) / info["img_h"]
    fw = (w * info["crop_w"]) / info["img_w"]
    fh = (h * info["crop_h"]) / info["img_h"]
    # 中心越界（被裁剪切断，几何失效）→ 丢弃
    if not (0.0 <= fcx <= 1.0 and 0.0 <= fcy <= 1.0):
        return None, "drop_center"
    # 四边 clamp 到 [0,1]
    x1 = max(0.0, fcx - fw / 2)
    x2 = min(1.0, fcx + fw / 2)
    y1 = max(0.0, fcy - fh / 2)
    y2 = min(1.0, fcy + fh / 2)
    nw, nh = x2 - x1, y2 - y1
    if nw <= 0.01 or nh <= 0.01:
        return None, "drop_tiny"
    ncx, ncy = (x1 + x2) / 2, (y1 + y2) / 2
    reason = "clamped" if (abs(nw - fw) > 1e-6 or abs(nh - fh) > 1e-6) else "kept"
    return (ncx, ncy, nw, nh), reason


def main():
    data = json.load(open(COORDS))
    srcs = {p.stem: p for p in IMAGE_SRC.rglob("*.png")}

    samples = []  # (key, src_path, group, [label_lines])
    stats = {"kept": 0, "clamped": 0, "drop_center": 0, "drop_tiny": 0}

    for key, info in data.items():
        if not key.startswith("train_") or info["img_w"] != FAMILY_W:
            continue
        src = srcs.get(key[len("train_"):])
        label_path = LABELS_TRAIN / f"{key}.txt"
        if src is None or not label_path.exists():
            continue
        lines = []
        for line in label_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cls = int(parts[0])
            rb, reason = remap(info, tuple(float(x) for x in parts[1:]))
            stats[reason] += 1
            if rb is None:
                continue
            lines.append(f"{cls} {rb[0]:.6f} {rb[1]:.6f} {rb[2]:.6f} {rb[3]:.6f}")
        if not lines:
            continue
        samples.append((key, src, src.parent.name, lines))

    print(f"有效样本: {len(samples)}  框统计: {stats}")

    rng = np.random.default_rng(SEED)
    by_group = {}
    for i, (_, _, group, _) in enumerate(samples):
        by_group.setdefault(group, []).append(i)
    train_idx, val_idx = set(), set()
    for group, idxs in by_group.items():
        rng.shuffle(idxs)
        n_val = max(1, round(len(idxs) * VAL_RATIO))
        val_idx.update(idxs[:n_val])
        train_idx.update(idxs[n_val:])
    print(f"train: {len(train_idx)}  val: {len(val_idx)}")

    for split, idxs in (("train", train_idx), ("val", val_idx)):
        img_dir = OUT / "images" / split
        lab_dir = OUT / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        for i in sorted(idxs):
            key, src, _, lines = samples[i]
            shutil.copyfile(src, img_dir / f"{key}.png")
            (lab_dir / f"{key}.txt").write_text("\n".join(lines) + "\n")
    print(f"已生成: {OUT}")


if __name__ == "__main__":
    main()
