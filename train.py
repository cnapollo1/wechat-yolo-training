#!/usr/bin/env python3
"""
微信截图消息类型检测 — YOLOv8 训练脚本

用法:
    python train.py                          # 默认参数训练
    python train.py --model yolov8m.pt       # 用 medium 模型
    python train.py --epochs 200             # 更多轮次
    python train.py --resume                 # 中断后续跑
"""

import argparse
import os
from pathlib import Path

from ultralytics import YOLO


def train(args):
    # 数据集配置路径
    data_yaml = args.data or str(Path(__file__).parent / "dataset" / "wechat.yaml")

    if not os.path.isfile(data_yaml):
        print(f"[ERROR] 数据集配置不存在: {data_yaml}")
        print(f"        请先创建 {data_yaml}")
        return

    # 加载模型
    #   yolov8n.pt — nano（最快，精度最低，适合验证流程）
    #   yolov8s.pt — small
    #   yolov8m.pt — medium（推荐）
    #   yolov8l.pt — large
    #   yolov8x.pt — xlarge
    print(f"加载预训练模型: {args.model}")
    model = YOLO(args.model)

    # 训练
    print("开始训练...")
    model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        seed=42,
        project=args.project,
        name=args.name,
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        # ─── 学习率 ───
        lr0=0.001,           # 低学习率，小目标收敛更稳定
        lrf=0.01,            # 最终学习率 = lr0 * lrf
        weight_decay=0.001,  # 正则化，防过拟合壁纸纹理
        # ─── 损失权重 ───
        box=7.5,             # 检测框损失权重（默认7.5）
        cls=0.6,             # 分类损失权重（默认0.5，提高改善分类）
        dfl=1.5,             # 分布聚焦损失（默认1.5）
        # ─── 正则化 ───
        label_smoothing=0.1, # 标签平滑，降低壁纸误检
        dropout=0.1,         # Dropout 防过拟合
        # ─── 数据增强 ───
        augment=True,
        mosaic=1.0,          # Mosaic 增强
        mixup=0.1,           # 混合增强
        copy_paste=0.25,     # 复制粘贴增强小目标
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,          # 微信不能上下翻转
        fliplr=0.5,          # 左右翻转有效（气泡互换）
        close_mosaic=15,     # 最后15轮关闭Mosaic，让小目标不被切碎
        resume=args.resume,
    )

    print(f"\n训练完成!")
    print(f"最佳模型: {args.project}/{args.name}/weights/best.pt")
    print(f"最后模型: {args.project}/{args.name}/weights/last.pt")


def parse_args():
    parser = argparse.ArgumentParser(
        description="微信截图消息类型检测 — YOLOv8 训练",
    )
    parser.add_argument("--model", default="yolov8m.pt",
                        help="预训练模型 (n/s/m/l/x)")
    parser.add_argument("--data", default=None,
                        help="dataset/wechat.yaml 路径")
    parser.add_argument("--epochs", type=int, default=150,
                        help="训练轮次")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="输入图片尺寸")
    parser.add_argument("--batch", type=int, default=8,
                        help="Batch size")
    parser.add_argument("--device", default="",
                        help="训练设备 (0/1/cpu/mps)")
    parser.add_argument("--workers", type=int, default=4,
                        help="数据加载线程数")
    parser.add_argument("--patience", type=int, default=50,
                        help="Early stop 等待轮次")
    parser.add_argument("--project", default="runs/train",
                        help="输出目录")
    parser.add_argument("--name", default="wechat-yolo",
                        help="本次训练名称")
    parser.add_argument("--resume", action="store_true",
                        help="中断后续跑")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
