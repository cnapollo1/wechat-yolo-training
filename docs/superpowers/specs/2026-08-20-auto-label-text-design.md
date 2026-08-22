---
comet_change: auto-label-text
role: technical-design
canonical_spec: openspec
archived-with: 2026-08-22-auto-label-text
status: final
---

## 1. 目标

为训练数据集生产 `name_label(13)`、`timestamp(14)`、`system_notification(11)` 三类标签（当前均为 0）。

## 2. 流水线架构

```
原始训练图 (dataset/images/train/*.png)
   │
   ▼ YOLO v7 检测 (conf ≥ 0.3)
   │  → 30类检测框
   ▼ 复制原图，检测框区域涂白色 (cv2.rectangle fill)
   │  → 遮盖图（原图不受损）
   ▼ PP-OCRv6 medium (via RapidOCR, det+rec ONNX)
   │  → [(四角点坐标, 文字, 置信度)]
   ▼ 分类规则（3类正则/位置判断）
   │  → timestamp / system_notification / name_label
   ▼ YOLO 归一化 → 追加写入 .txt
```

## 3. 关键决策

### D1: 遮盖方式 — 白色填充副本

```python
masked = img.copy()
for box in yolo_boxes:
    x1,y1,x2,y2 = box.xyxy
    masked[y1:y2, x1:x2] = [255, 255, 255]
# 写 /tmp/masked_xxx.png 供 OCR，原图不变
```

### D2: OCR 引擎 — PP-OCRv6 medium + RapidOCR

```python
ocr = RapidOCR(
    det_model_path="/Users/mac/projects/MHXY/PaddleOCRModels/content/models/PP-OCRv6_det_medium.onnx",
    rec_model_path="/Users/mac/projects/MHXY/PaddleOCRModels/content/models/PP-OCRv6_rec_medium.onnx"
)
result, elapse = ocr(masked_path)
# result: [[四角点], 文字, 置信度]
```

已验证：初始化成功，单图 ~1.7s，输出格式与 v3 兼容。

### D3: 文本分类规则（优先级从高到低）

**timestamp (14)**:
```
正则: \d{1,2}月\d{1,2}日\s*\d{2}:\d{2}  （如 "7月10日 05:42"）
正则: \d{1,2}:\d{2}                       （如 "0:04"）
附加: 框高 < 45px（时间戳字体较小）
```

**system_notification (11)**:
```
关键词包含任一: 已添加|已撤回|拍了拍|现在可以开始|你已不是|邀请你|加入了群聊|被移出群聊|以上是打招呼的内容
附加: 框水平居中（x_center 在图片宽度 30%~70% 范围内）
```

**name_label (13)**:
```
前置: 提取所有 avatar_other(12) + avatar_self(17) 框
判断: OCR 框中心 x > avatar.x2，且 |OCR_center_y - avatar_center_y| < avatar_height*0.8
排除: 不匹配 timestamp/system_notification 规则
```

**未匹配**: 跳过，不写入标签。

### D4: 坐标转换

四角点 → YOLO 格式（相对裁剪图尺寸归一化）：
```python
x_coords = [p[0] for p in box]
y_coords = [p[1] for p in box]
cx = ((min(x_coords) + max(x_coords)) / 2) / img_width
cy = ((min(y_coords) + max(y_coords)) / 2) / img_height
w  = (max(x_coords) - min(x_coords)) / img_width
h  = (max(y_coords) - min(y_coords)) / img_height
```

### D5: 标签写入 — 去重追加

```python
# 读取已有标签
existing = open(label_path).readlines()
# 过滤已存在的同类框（class_id + 中心位置接近视为重复）
new_lines = [l for l in auto_labels if not is_duplicate(l, existing)]
# 追加
with open(label_path, 'a') as f:
    f.writelines(new_lines)
```

去重规则：同 class_id 且中心点距离 < 10px（归一化坐标）视为重复。

## 4. 已知局限

| 局限 | 影响 | 缓解 |
|------|------|------|
| 生僻字昵称 OCR 漏检 | 部分 name_label 无法自动标注 | 常见昵称覆盖率足够训练 |
| avatar 框偏移 | name_label 分类位置判断失效 | v7 avatar 检测 mAP 95%+ |
| PP-OCRv6 单图 1.7s | 274 张约 8 分钟 | 可接受，单次运行 |

## 5. 测试策略

1. 单图验证：`train_978x2176_1080x2400_Screenshot_20260714_191216_001.png`（已验证通过）
   - 遮盖图正确（气泡/头像/卡片被白遮盖）
   - OCR 捕获 timestamp + name_label，不捕获 bubble_text
2. 全量运行：274 张，统计各类别新增框数
3. 抽查：随机选 5-10 张图片，人工核对标签位置和分类
