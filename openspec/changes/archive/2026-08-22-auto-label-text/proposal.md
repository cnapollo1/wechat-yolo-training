## Why

当前训练数据集（v7，30类）中，`name_label(13)`、`timestamp(14)`、`system_notification(11)` 三类文字元素的标签数量均为 **0**。这三类是微信聊天截图中视觉特征明显的小字元素，手动标注耗时且低效，需要自动化批量生产训练标签。

## What Changes

- 新增 Python 脚本 `scripts/auto_label_text.py`
- 流程：YOLO 模型检测 → 白色遮盖已检测区域 → PP-OCRv6 medium 识别剩余文字 → 按位置/内容分类到 3 类 → 写入 YOLO 标签
- 复用 MHXY 项目的 PP-OCRv6_det_medium.onnx + PP-OCRv6_rec_medium.onnx（通过 RapidOCR 加载）
- 输出直接追加进 `dataset/labels/train/*.txt`（当前 3 类为 0，无冲突）

## Capabilities

### New Capabilities
- `auto-label-text`: OCR 自动标注 name_label/timestamp/system_notification，含遮盖、OCR 识别、文本分类、YOLO 标签写入

### Modified Capabilities
（无）

## Impact

- 新增文件：`scripts/auto_label_text.py`（~150-200 行）
- 依赖：`rapidocr-onnxruntime`、`ultralytics`、`opencv-python`（均已在 venv）
- 模型路径：硬编码指向 MHXY 项目的 PP-OCRv6 medium 模型文件
- 不修改任何现有脚本
