# Comet Design Handoff

- Change: auto-label-text
- Phase: design
- Mode: compact
- Context hash: 75267f7d9812978c3180f72ba1b76b2657153277039739538a3851296e35b0bd

Generated-by: comet-handoff.sh

OpenSpec remains the canonical capability spec. This handoff is a deterministic, source-traceable context pack, not an agent-authored summary.

## openspec/changes/auto-label-text/proposal.md

- Source: openspec/changes/auto-label-text/proposal.md
- Lines: 1-25
- SHA256: fdb9153cf687d8092d760952d85d997e38a89b9896868fab10293114bb082f80

```md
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
```

## openspec/changes/auto-label-text/design.md

- Source: openspec/changes/auto-label-text/design.md
- Lines: 1-81
- SHA256: 96b607702ad6c89288cdad368e6dac61f4c700b832698c64538ec49b7b05ef47

[TRUNCATED]

```md
## Context

当前 wechat-yolo-v7 模型（30类）训练数据中，`name_label(13)`、`timestamp(14)`、`system_notification(11)` 三类标签数量均为 0。这三类是微信聊天截图中的小字元素，视觉特征明显，可以用 OCR 自动识别生产标签。

已有资源：
- v7 模型：`runs/detect/runs/detect/runs/wechat-yolo-v7/weights/best.pt`
- PP-OCRv6 medium ONNX：`/Users/mac/projects/MHXY/PaddleOCRModels/content/models/PP-OCRv6_det_medium.onnx` + `PP-OCRv6_rec_medium.onnx`
- 训练图片：`dataset/images/train/*.png`（274张，裁剪后图片）
- 训练标签：`dataset/labels/train/*.txt`（当前 3 类为 0）

## Goals / Non-Goals

**Goals:**
- 自动标注 name_label(13)、timestamp(14)、system_notification(11) 三类
- 白色遮盖已检测区域，OCR 只识别模型未覆盖的剩余文字
- PP-OCRv6 medium 输出文字 + 四角点坐标，转为 YOLO 归一化标签

**Non-Goals:**
- 不自动标注气泡内文字（bubble_text 等已被模型覆盖）
- 不做生僻字/emoji 混合昵称的特殊处理（已知 OCR 漏检局限）
- 不修改现有标签或删除已有标注

## Decisions

### D1: "抠掉"实现 → 白色遮盖副本

**选择**：在内存中复制原图，将模型检测框区域涂白色，再对遮盖图做 OCR

**理由**：
- 不破坏原图（用户明确要求）
- 实现简单（OpenCV `cv2.rectangle` 填充）
- OCR 只看到剩余像素，无需后处理排除

**替代方案**：逻辑区域排除（对原图 OCR，再按 IoU 剔除与模型框重叠的结果）→ 实现更复杂，OCR 全图处理速度稍慢，不如遮盖直观

### D2: OCR 引擎 → RapidOCR + PP-OCRv6 medium

**选择**：用 `rapidocr-onnxruntime` 加载 MHXY 项目的 PP-OCRv6 medium 模型

**理由**：
- 和 MHXY 用同一套模型，确保识别质量一致
- RapidOCR 支持 `det_model_path` / `rec_model_path` 参数，初始化已验证可行
- PP-OCRv6 medium 粮度高于 v3 默认模型（置信度普遍更高）

**单图耗时**：~1.7s（v6 medium），274 张约 8 分钟

### D3: 文本分类策略 → 位置 + 正则规则

OCR 输出的纯文本需要分类到 3 个类别，采用**位置 + 内容双重判断**：

| 类别 | 判断规则 |
|------|---------|
| `timestamp (14)` | 正则匹配时间格式（`\d{1,2}月\d{1,2}日\s*\d{2}:\d{2}`，`\d{1,2}:\d{2}`）+ 框高 < 40px + 位于图片中部偏右 |
| `system_notification (11)` | 正则匹配系统提示关键词（已添加、已撤回、拍了拍、现在可以开始、你已不是）+ 框居中 |
| `name_label (13)` | 位于 avatar 框右侧（x 略大于 avatar 框右边界，y 重叠）+ 不是时间/系统提示 |

**fallback**：无法匹配任何规则的 OCR 文本跳过（宁缺勿乱标）

### D4: 坐标转换 → 直接相对于裁剪图

训练图片已经是裁剪后的图片（如 `train_500x1088_...png`），OCR 坐标直接相对于该图，无需额外 crop 转换。写入 YOLO 标签时直接归一化：

```
norm_cx = (x1 + x2) / 2 / img_width
norm_cy = (y1 + y2) / 2 / img_height
norm_w  = (x2 - x1) / img_width
norm_h  = (y2 - y1) / img_height
```

### D5: 与现有标签合并 → 追加模式

当前三类标签数量为 0，追加不会冲突。脚本读取现有 `.txt` 行，**过滤掉已存在的同类别框**（以防重复运行），再追加新检测到的框。

## Risks / Trade-offs

| 风险 | 影响 | 缓解 |
|------|------|------|
| 生僻字昵称 OCR 漏检 | 部分 name_label 无法自动标注 | 已知局限，常见昵称覆盖率足够训练 |
| avatar 框不准导致 name_label 位置判断失效 | 分类规则误判 | avatar 框由 v7 模型检测，精度 95%+ |
| model 遮盖区域不准（漏遮或过遮） | 漏遮：气泡文字被 OCR 当作 name_label；过遮：timestamp 被误遮 | v7 mAP50=96.1%，误差可控；分类规则作为兜底过滤 |
```

Full source: openspec/changes/auto-label-text/design.md

## openspec/changes/auto-label-text/tasks.md

- Source: openspec/changes/auto-label-text/tasks.md
- Lines: 1-26
- SHA256: 09d4c90be462ecfd61739e7c15748ce20fc4ee62207e8c93b2001bcff6a27ecd

```md
## 1. 基础框架

- [ ] 1.1 创建 `scripts/auto_label_text.py` 骨架：argparse 参数解析（`--model`, `--det-model`, `--rec-model`, `--conf`, `--image-dir`, `--label-dir`）
- [ ] 1.2 加载 YOLO 模型（v7 best.pt）和 RapidOCR（PP-OCRv6 medium），验证初始化成功

## 2. 核心流水线

- [ ] 2.1 实现 YOLO 检测 → 白色遮盖（复制原图，对每个检测框 `cv2.rectangle` 填白色）
- [ ] 2.2 实现 OCR 识别：对遮盖图调用 RapidOCR，返回 `[(四角点, 文字, 置信度)]`
- [ ] 2.3 实现 avatar 框提取：从 YOLO 结果中筛选 `avatar_other(12)` 和 `avatar_self(17)` 框，供 name_label 分类使用

## 3. 文本分类

- [ ] 3.1 实现 timestamp 分类：正则 `\d{1,2}月\d{1,2}日\s*\d{2}:\d{2}` + `\d{1,2}:\d{2}`
- [ ] 3.2 实现 system_notification 分类：关键词匹配（已添加、已撤回、拍了拍、现在可以开始、你已不是等）
- [ ] 3.3 实现 name_label 分类：OCR 框中心落在某个 avatar 框右侧区域（x > avatar.x2，y 重叠）

## 4. 标签写入

- [ ] 4.1 实现 YOLO 归一化坐标转换（四角点 → cx/cy/w/h 归一化到图片尺寸）
- [ ] 4.2 实现追加写入：读取现有 `.txt` → 过滤已存在的同类框 → 追加新框 → 写回

## 5. 验证

- [ ] 5.1 对 `train_978x2176_1080x2400_Screenshot_20260714_191216_001.png` 手动验证遮盖图、OCR 结果、分类、标签写入正确
- [ ] 5.2 跑全量 274 张，统计新增各类别框数，抽查 5-10 张图片确认质量
```

## openspec/changes/auto-label-text/specs/auto-label-text/spec.md

- Source: openspec/changes/auto-label-text/specs/auto-label-text/spec.md
- Lines: 1-37
- SHA256: 6ab4965680f2449ed7ec68e624888af1e9c79a9723d9b65c3bf33883215658c5

```md
## ADDED Requirements

### Requirement: YOLO 遮盖检测
系统 SHALL 对每张训练图片运行 v7 模型检测，将所有检测框区域在副本图上涂白色遮盖。

#### Scenario: 成功遮盖
- **WHEN** 对训练图片运行 YOLO 检测（conf ≥ 0.3）
- **THEN** 输出遮盖图：原图副本中所有检测框区域被白色（RGB 255,255,255）填充

### Requirement: OCR 文字识别
系统 SHALL 使用 PP-OCRv6 medium 对遮盖图进行 OCR，输出文字 + 四角点坐标 + 置信度。

#### Scenario: 成功识别
- **WHEN** 对遮盖图运行 PP-OCRv6 medium OCR
- **THEN** 返回列表，每项包含四角点坐标（像素）和识别文字及置信度

### Requirement: 文本分类
系统 SHALL 将 OCR 结果按位置/内容规则分类到 name_label(13)、timestamp(14)、system_notification(11)。

#### Scenario: 时间戳分类
- **WHEN** OCR 文本匹配时间格式正则（`\d{1,2}月\d{1,2}日\s*\d{2}:\d{2}` 或 `\d{1,2}:\d{2}`）
- **THEN** 分类为 timestamp(14)

#### Scenario: 系统通知分类
- **WHEN** OCR 文本包含系统提示关键词（已添加、已撤回、拍了拍、现在可以开始、你已不是等）
- **THEN** 分类为 system_notification(11)

#### Scenario: 昵称分类
- **WHEN** OCR 文本框位于某个 avatar 框右侧（x 略大于 avatar 右边界，y 重叠），且不是时间/系统提示
- **THEN** 分类为 name_label(13)

### Requirement: YOLO 标签写入
系统 SHALL 将分类后的框转为 YOLO 归一化格式，追加写入对应 `.txt` 文件，跳过已存在的同类框。

#### Scenario: 追加写入
- **WHEN** 某张图片产生 N 个新自动标注框（不含已有同类框）
- **THEN** 追加 N 行到 `dataset/labels/train/<image>.txt`，格式为 `class_id norm_cx norm_cy norm_w norm_h`
```

