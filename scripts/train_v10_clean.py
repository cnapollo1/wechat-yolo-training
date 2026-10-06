#!/usr/bin/env python3
"""
对照实验：验证 fliplr=0.5 是否破坏了「己方/对方」的左右判别能力。

除 fliplr 外，所有参数与 v8 完全一致（含起点模型 v7/last.pt），保证单一变量。
"""
from pathlib import Path
from ultralytics import YOLO

BASE = Path(__file__).parent.parent
data_yaml = BASE / "dataset" / "wechat.yaml"
start = BASE / "runs/detect/runs/detect/runs/wechat-yolo-v7/weights/last.pt"

model = YOLO(str(start))
model.train(
    data=str(data_yaml),
    epochs=100,
    imgsz=640,
    batch=8,
    device="mps",
    workers=4,
    patience=50,
    seed=42,
    project="runs/train",
    name="wechat-yolo-v10-flip0-clean",
    exist_ok=True,
    pretrained=True,
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    weight_decay=0.001,
    box=7.5,
    cls=0.6,
    dfl=1.5,
    label_smoothing=0.1,
    dropout=0.1,
    augment=True,
    mosaic=1.0,
    mixup=0.1,
    copy_paste=0.25,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    degrees=0.0, translate=0.1, scale=0.5,
    shear=0.0, perspective=0.0,
    flipud=0.0,
    fliplr=0.0,          # ★ 唯一变量：关闭左右翻转 + 已清理脏标
    close_mosaic=15,
)
print("实验完成: runs/train/wechat-yolo-v10-flip0-clean/weights/")
