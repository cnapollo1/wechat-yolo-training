## 1. 基础框架

- [x] 1.1 创建 `scripts/auto_label_text.py` 骨架：argparse 参数解析（`--model`, `--det-model`, `--rec-model`, `--conf`, `--image-dir`, `--label-dir`）
- [x] 1.2 加载 YOLO 模型（v7 best.pt）和 RapidOCR（PP-OCRv6 medium），验证初始化成功

## 2. 核心流水线

- [x] 2.1 实现 YOLO 检测 → 白色遮盖（复制原图，对每个检测框 `cv2.rectangle` 填白色）
- [x] 2.2 实现 OCR 识别：对遮盖图调用 RapidOCR，返回 `[(四角点, 文字, 置信度)]`
- [x] 2.3 实现 avatar 框提取：从 YOLO 结果中筛选 `avatar_other(12)` 和 `avatar_self(17)` 框，供 name_label 分类使用

## 3. 文本分类

- [x] 3.1 实现 timestamp 分类：正则 `\d{1,2}月\d{1,2}日\s*\d{2}:\d{2}` + `\d{1,2}:\d{2}`
- [x] 3.2 实现 system_notification 分类：关键词匹配（已添加、已撤回、拍了拍、现在可以开始、你已不是等）
- [x] 3.3 实现 name_label 分类：OCR 框中心落在某个 avatar 框右侧区域（x > avatar.x2，y 重叠）

## 4. 标签写入

- [x] 4.1 实现 YOLO 归一化坐标转换（四角点 → cx/cy/w/h 归一化到图片尺寸）
- [x] 4.2 实现追加写入：读取现有 `.txt` → 过滤已存在的同类框 → 追加新框 → 写回

## 5. 验证

- [x] 5.1 对 `train_978x2176_1080x2400_Screenshot_20260714_191216_001.png` 手动验证遮盖图、OCR 结果、分类、标签写入正确
- [x] 5.2 跑全量 274 张，统计新增各类别框数，抽查 5-10 张图片确认质量
