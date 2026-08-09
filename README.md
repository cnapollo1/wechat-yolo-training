# 微信截图消息类型检测 —— YOLOv8 训练项目

## 项目结构

```
wechat-yolo-training/
├── ImageSrc/WX/               ← 原始截图放这里（按分辨率分目录）
├── dataset/
│   ├── wechat.yaml            ← 17 类配置
│   ├── images/{train,val}/    ← 预处理裁剪后的图片
│   ├── labels/{train,val}/    ← YOLO 格式标注 .txt（convert 后生成）
│   └── screen_coords.json     ← 坐标映射（推理时还原屏幕坐标）
├── scripts/
│   ├── preprocess.py          ← 第一步：裁剪图片、拆分训练/验证集
│   ├── convert_labelstudio.py ← 第二步：LabelStudio COCO → YOLO 格式
│   ├── check_labels.py        ← 第三步：检查标注质量
│   ├── to_screen_coords.py    ← 推理时还原屏幕坐标 (Python 参考)
│   └── YoloScreenCoord.cs     ← 推理时还原屏幕坐标 (C# 实现)
├── train.py                   ← YOLOv8 训练
├── export_onnx.py             ← 训练完转 ONNX
└── requirements.txt
```

## 标注类别

| ID | 名称 | 说明 |
|:--:|------|------|
| 0 | `bubble_text` | 文字气泡（对方发的） |
| 1 | `bubble_text_self` | 文字气泡（自己发的） |
| 2 | `bubble_image` | 图片消息 |
| 3 | `bubble_voice` | 语音消息 |
| 4 | `bubble_video` | 视频消息（有播放按钮图标） |
| 5 | `bubble_quote` | 引用回复（左侧有引用竖线） |
| 6 | `bubble_forward` | 转发消息（多条消息组合框） |
| 7 | `card_share` | 分享卡片（链接/音乐/小程序/文件/位置/名片，OCR 再细分） |
| 8 | `redpacket` | 红包（红色矩形） |
| 9 | `transfer` | 转账（转账详情条） |
| 10 | `call_record` | 通话记录 |
| 11 | `system_notification` | 系统通知（居中文字） |
| 12 | `avatar_other` | 头像（圆角正方形，对方） |
| 13 | `name_label` | 昵称标签（气泡上方小字，群聊用） |
| 14 | `timestamp` | 时间标签（居中小字） |
| 15 | `unread_badge` | 未读角标（红色圆圈+数字） |
| 16 | `sticker` | 大表情/动图（独立消息，无气泡边框） |
| 17 | `avatar_self` | 头像（圆角正方形，自己） |
| 18 | `notification_banner` | 右侧上方提醒 |
| 19 | `group_announcement` | 顶部群公告 |
| 20 | `bubble_image_self` | 图片消息（自己） |
| 21 | `bubble_voice_self` | 语音消息（自己） |
| 22 | `bubble_video_self` | 视频消息（自己） |
| 23 | `bubble_quote_self` | 引用回复（自己） |
| 24 | `bubble_forward_self` | 转发消息（自己） |
| 25 | `card_share_self` | 分享卡片（自己） |
| 26 | `redpacket_self` | 红包（自己） |
| 27 | `transfer_self` | 转账（自己） |
| 28 | `call_record_self` | 通话记录（自己） |
| 29 | `sticker_self` | 大表情/动图（自己） |

## 标注工具

推荐 **LabelStudio**：

```bash
pip install label-studio
label-studio start
```

打开浏览器 → 创建项目 → 用以下配置导入：

```xml
<View>
  <Image name="image" value="$image"/>
  <RectangleLabels name="label" toName="image">
    <Label value="bubble_text" background="#2196F3"/>
    <Label value="bubble_text_self" background="#4CAF50"/>
    <Label value="bubble_image" background="#FF9800"/>
    <Label value="bubble_voice" background="#F44336"/>
    <Label value="bubble_video" background="#E91E63"/>
    <Label value="bubble_quote" background="#00BCD4"/>
    <Label value="bubble_forward" background="#9C27B0"/>
    <Label value="card_share" background="#673AB7"/>
    <Label value="redpacket" background="#F44336"/>
    <Label value="transfer" background="#FF5722"/>
    <Label value="call_record" background="#795548"/>
    <Label value="system_notification" background="#607D8B"/>
    <Label value="avatar_other" background="#9E9E9E"/>
    <Label value="name_label" background="#FFC107"/>
    <Label value="timestamp" background="#8BC34A"/>
    <Label value="unread_badge" background="#F44336"/>
    <Label value="sticker" background="#FF9800"/>
    <Label value="avatar_self" background="#607D8B"/>
    <Label value="notification_banner" background="#E91E63"/>
    <Label value="group_announcement" background="#3F51B5"/>
    <Label value="bubble_image_self" background="#4CAF50"/>
    <Label value="bubble_voice_self" background="#4CAF50"/>
    <Label value="bubble_video_self" background="#4CAF50"/>
    <Label value="bubble_quote_self" background="#4CAF50"/>
    <Label value="bubble_forward_self" background="#4CAF50"/>
    <Label value="card_share_self" background="#4CAF50"/>
    <Label value="redpacket_self" background="#4CAF50"/>
    <Label value="transfer_self" background="#4CAF50"/>
    <Label value="call_record_self" background="#4CAF50"/>
    <Label value="sticker_self" background="#4CAF50"/>
  </RectangleLabels>
</View>
```

标完后导出的 COCO JSON → 用 `scripts/convert_labelstudio.py` 转 YOLO 格式。

## 流程

```bash
cd wechat-yolo-training
source .venv/bin/activate

# Step 0: 截图放好
# 把手机截图放到 ImageSrc/WX/ 下，按分辨率分目录:
#   ImageSrc/WX/500x1088_1080x2340_(5_90-496_973)/单聊/xxx.png
#   ImageSrc/WX/500x1088_1080x2340_(5_90-496_973)/群聊/xxx.png
#   ImageSrc/WX/978x2176_1080x2400_(12_192-965_2011)/单聊/xxx.png
#              ...

# Step 1: 预处理（裁剪 + 拆分训练/验证集）
python scripts/preprocess.py
# → 输出 dataset/images/{train,val}/  +  screen_coords.json

# Step 2: 标注
# 把 dataset/images/train/ 和 val/ 下的图片导入 LabelStudio
# 框选并打标签 → 导出 COCO JSON

# Step 3: 转换标注为 YOLO 格式
python scripts/convert_labelstudio.py \
    --coco export.json \
    --output dataset/labels/train
python scripts/convert_labelstudio.py \
    --coco export_val.json \
    --output dataset/labels/val

# Step 4: 检查标注
python scripts/check_labels.py dataset/labels/train
python scripts/check_labels.py dataset/labels/val

# Step 5: 训练
python train.py --model yolov8n.pt --epochs 100

# Step 6: 导出 ONNX → 复制到 C# 项目
python export_onnx.py
cp runs/train/wechat-yolo/weights/best.onnx /你的C#项目/

# Step 7: C# 推理
# 引用 YoloScreenCoord.cs，推理结果 → 还原屏幕坐标
```
