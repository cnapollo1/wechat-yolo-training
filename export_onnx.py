#!/usr/bin/env python3
"""
YOLOv8 训练结果 → ONNX 导出

用法:
    python export_onnx.py                                   # 默认导出 best.pt
    python export_onnx.py --weights runs/train/wechat-yolo/weights/last.pt
    python export_onnx.py --device cpu
    python export_onnx.py --simplify                        # ONNX Simplifier 优化
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def export(args):
    weight_path = args.weights

    if not Path(weight_path).exists():
        print(f"[ERROR] 模型文件不存在: {weight_path}")
        print(f"        请先运行 python train.py 训练")
        return

    print(f"加载训练好的模型: {weight_path}")
    model = YOLO(weight_path)

    print("导出 ONNX...")
    success = model.export(
        format="onnx",
        imgsz=args.imgsz,
        dynamic=True,         # 支持动态 batch
        simplify=args.simplify,
        device=args.device,
    )

    if success:
        onnx_path = str(Path(weight_path).with_suffix(".onnx"))
        print(f"\n✅ 导出成功: {onnx_path}")
        print(f"   大小: {Path(onnx_path).stat().st_size / 1024:.0f} KB")
        print(f"\n  → 复制到你的 C# 项目，用 OnnxRuntime 加载:")
        print(f"     var session = new InferenceSession(\"{Path(onnx_path).name}\");")
        print(f"\n  ⚠️ 注意: 该 ONNX 的类别分支【已内置 sigmoid】，输出即概率(0-1)。")
        print(f"     C# 解码时不要再 sigmoid，否则背景 0→0.5、全部锚点会过阈值。")
        print(f"     （验证: raw 类值 min=0 max=0.93 即正常；若 max 是几十的大数则为 logit，需 sigmoid）")
    else:
        print("\n❌ 导出失败")


def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLOv8 → ONNX 导出",
    )
    parser.add_argument("--weights", "-w",
                        default="runs/train/wechat-yolo/weights/best.pt",
                        help="训练的 .pt 模型路径")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="模型输入尺寸")
    parser.add_argument("--device", default="cpu",
                        help="导出设备 (cpu / 0)")
    parser.add_argument("--simplify", "-s", action="store_true",
                        help="ONNX Simplifier 优化")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export(args)
