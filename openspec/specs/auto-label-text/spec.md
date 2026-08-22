# auto-label-text Specification

## Purpose
TBD - created by archiving change auto-label-text. Update Purpose after archive.
## Requirements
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

