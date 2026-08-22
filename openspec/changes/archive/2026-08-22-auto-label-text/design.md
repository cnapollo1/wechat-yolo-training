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
| 重复运行导致重复标签 | 标签膨胀 | 追加前检查已有同类别框，去重 |
