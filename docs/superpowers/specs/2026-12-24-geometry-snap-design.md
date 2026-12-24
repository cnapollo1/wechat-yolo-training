# 微信标注几何吸附设计（geometry snap）

- 日期：2026-12-24
- 仓库：`/Users/mac/projects/wechat-yolo-training`
- 状态：待评审

## 1. 意图与背景

YOLO 自动预标和人工标注里，同类元素的坐标不统一（框边界左右晃、头像高矮不一）。微信 iOS 聊天界面的布局有**固定几何列**：头像 x1/x2/高度固定、昵称 x1 固定、对方气泡 x1 固定、自己气泡 x2 固定、群公告整块固定、顶栏/输入栏是固定带。

本设计把这些规则固化成配置 + 后处理脚本：**自动预标产出的框在写回前按规则吸附到 canonical 值**，让数据集标签一致、可复现；偏差同时报告出来供复核。

## 2. 目标 / 非目标 / 反目标

### 目标

- 新增 `layout_rules.yaml`：记录 iPhone 11 Pro（1126×2436）微信聊天界面的固定几何规则
- 新增 `scripts/snap_boxes.py`：对 YOLO 标签按规则吸附（固定 x1/x2/高度/整块），输出偏差报告
- 与预标流程衔接：预标（迭代训练工具 prelabel / `prelabel_combined.py`）产出 YOLO txt 后调用
- 支持 `--dry-run`（只报告不改文件）与 `--apply`（写回）
- 规则可扩展（`quote` 等样本补齐后加）

### 非目标

- 不补漏检框、不删除正常框
- 不改模型
- 不处理 Android 或其它分辨率的旧数据集（v1 仅 1126×2436，规则按分辨率）
- 不强制 y 方向（除整块固定的 `group_announcement`）
- 不做 rule-first 生成（方案 B）

### 反目标

- 吸附不得把框改到越界或 w/h≤0
- 不得静默修改：每次运行都输出偏差报告
- 不带 `--apply` 时绝不写文件

## 3. 约束与事实（测量数据）

来源：38 张 iPhone 11 Pro **1126×2436** 浅色聊天截图 × 旧 v12 模型（30 类，imgsz=896，conf≥0.55）统计。

> **坐标系口径**：1126×2436 是 iPhone-use / CMIO 的采集输出（比 iPhone 11 Pro 标称 1125×2436 宽 1px，0.09%；已检查边缘无黑边/重复列，为输出宽度本身）。所有 canonical 值以 **1126×2436** 为准；YOLO 标签归一化用图片自身 w/h（x/1126、y/2436），不混用 1125 逻辑尺寸的常量。

### 3.1 横向固定列（px）

| 类 | 固定值 | 样本 / 波动 |
|---|---|---|
| `avatar_other` | x1=36, x2=162（宽 126）, h=129 | n=87，x1 34–39，x2 160–164，h 122–133 |
| `avatar_self` | x1=958, x2=1087（宽 129）, h=130 | n=15，几乎零波动 |
| `name_label` | x1=198 | n=75，193–202 |
| `bubble_text` | x1=190 | n=71（剔除顶/底栏误检） |
| `bubble_image` | x1=193 | n=15 |
| `bubble_voice` | x1=197 | n=4 |
| `redpacket` | x1=196 | n=12 |
| `bubble_text_self` | x2=930 | n=9，928–934 |
| `bubble_voice_self` | x2=931 | n=6 |
| `group_announcement` | 整块 x1=17, y1=292, x2=1091, y2=432 | n=6，完全一致 |
| `timestamp` / `system_notification` | 水平居中，中心 x=563 (=W/2) | timestamp 中位 563 |

### 3.2 相对关系（也是固定的）

| 关系 | 中位差 |
|---|---|
| `name_label.x1 − avatar_other.x2` | 36（32–38） |
| `name_label.y1 − avatar_other.y1` | −15（昵称在头像上方） |
| `bubble.y1 − name_label.y2` | +2.5 |
| `avatar_self.x1 − 自己气泡.x2` | 28（24–29） |
| 自己气泡.y1 − avatar_self.y1 | +1（与自己头像顶齐平） |

### 3.3 固定带（只做校验告警，不吸附）

- **顶栏带**：y ∈ [0, ~290]（状态栏 + 导航栏；group_announcement 从 y=292 起）
- **输入栏带**：y ∈ [~2165, 2436]（"可按住 转文字" y=2238；误检框 2165–2307）

### 3.4 文本气泡高度（按行数，也是固定值）

同批 38 张截图测量（`bubble_text` 对方 / `bubble_text_self` 自己）：

| 行数 | `bubble_text` 高度 | `bubble_text_self` 高度 |
|---|---|---|
| 1 行 | ~131（129–134，n=16） | 129（n=3） |
| 2 行 | ~199（195–202，n=20） | — |
| 3 行 | ~259–260（259–261，n=8） | 261（n=3） |
| 4 行 | ~330（330–331，n=8） | — |
| 9 行 | — | 674（n=3） |

- 规律：高度 ≈ 131 + (行数−1) × 68（9 行：131 + 8×68 = 675 ≈ 674 ✓）
- 引用气泡/引用块 1 行高度 ≈ 106–108（3 条同源样本，待补采确认）

### 3.5 其它固定尺寸（实测 / 待补）

- **红包/转账卡片**：实测 3 张转账卡片（旧模型判为 `redpacket`）`w≈703`（700–704）× `h≈331`（330–332），x1≈196–197，x2≈897–899 → **宽高固定**
- **语音消息** `bubble_voice`：高 ≈ 129–131（同 1 行文本气泡）；**宽度随语音时长变化**（461 / 507），不固定
- **语音通话记录 / 视频通话记录**：38 张样本 **0 条** → 用户确认「高度固定」，具体值待补采
- `bubble_video` / `sticker` / `bubble_quote` 等样本 0 或过少 → 待补

### 3.6 已知缺口 / 注意

- 数值来自旧 Android 模型在 iOS 截图上的推理 → 有 ±2–3px 回归抖动；canonical 值后续用精标校准一次
- `quote` / `bubble_quote_self`：38 张里 **0 条样本** → 规则留空，待补采后加（用户已确认「对方 x1 / 自己 x2 固定」）
- 小样本：`avatar_self` 15、`bubble_voice_self` 6、`bubble_text_self` 9、`group_announcement` 6
- 其它类（`bubble_video`、`sticker`、`card_share`、`transfer` 等）样本少，规则先不写，待补

## 4. 方案对比（Approaches）

- **A（选定）预标后处理「几何吸附」**：YOLO 出框后 `snap_boxes` 强制固定列/高度/整块，报告中顺带列超容差告警
- **B 几何先验生成（rule-first）**：OCR/像素先找内容再按规则拼框；一致但实现复杂、易错 → 不做
- **C 只校验不修改**：只告警不吸附 → 没解决「自动标不统一」 → 只保留其告警作为 A 的副产品

## 5. 设计细节

### 5.1 规则文件 `layout_rules.yaml`

```yaml
# 测量坐标系（像素）。只对 1126×2436 的图片生效。
resolution: [1126, 2436]

# 每类吸附规则：可用字段 x1 / x2 / height / box / center_x
# 未列出的类不处理。
classes:
  avatar_other:       {x1: 36,  x2: 162,  height: 129}
  avatar_self:        {x1: 958, x2: 1087, height: 130}
  name_label:         {x1: 198}
  bubble_text:        {x1: 190, height_ladder: [131, 199, 260, 330]}
  bubble_image:       {x1: 193}
  bubble_voice:       {x1: 197, height: 130}
  redpacket:          {x1: 196, width: 703, height: 331}
  bubble_text_self:   {x2: 930, height_ladder: [129, 261, 674]}
  bubble_voice_self:  {x2: 931, height: 128}
  group_announcement: {box: [17, 292, 1091, 432]}
  # timestamp:        {center_x: 563}   # 可选；默认不启用
  # bubble_quote:     {x1: TBD, ...}      # 待补采（用户确认 x1 固定；1 行高≈106–108）
  # bubble_quote_self:{x2: TBD, ...}
  # call_record:      {x1: TBD, height: TBD}  # 高度固定，待补样本
  # call_record_self: {x2: TBD, height: TBD}

# 固定带（只做校验告警，不吸附）
bands:
  top:   {y_max: 290}
  input: {y_min: 2165}

# 偏差超过此值（像素）→ 报告中标 flag（--apply 时仍按规则吸附）
flag_threshold_px: 12
```

### 5.2 吸附语义

读入每行 YOLO（`cls xc yc w h` 归一化）→ 转像素 `(x1,y1,x2,y2)`，按规则字段应用：

| 字段 | 语义 |
|---|---|
| `x1` | `x1 := value`（x2 不变，宽度随之变化） |
| `x2` | `x2 := value`（x1 不变） |
| `height` | 保持中心 y：`y1=cy-v/2, y2=cy+v/2` |
| `box` | `[x1,y1,x2,y2]` 全部写死（`group_announcement`） |
| `center_x` | `cx := value`，整框水平平移使中心对齐 |
| `height_ladder` | 取与当前高度最接近的阶梯值，保持中心 y 调整高度（1/2/3/4 行）；偏差超阈值时标 flag（仍吸附） |
| `width` | 宽度固定：同时给 x1 → `x2 = x1 + value`；同时给 x2 → `x1 = x2 − value` |

- 多字段同时给出：按 `x1 → x2 → height` 顺序依次应用
- 应用后 clamp 到图内；若 `w≤0` 或 `h≤0` → 丢弃该框并在报告标 `error`
- 归一化写回（6 位小数），格式与现有 labels 一致

### 5.3 脚本 `scripts/snap_boxes.py`

```
python3 scripts/snap_boxes.py \
  --images dataset/images/train --labels dataset/labels/train \
  [--rules layout_rules.yaml] [--dry-run | --apply] [--report snap_report.json]
```

- 用 PIL 读图片尺寸；不是 `[1126, 2436]` 的跳过并在报告计数
- 逐 labels 文件解析（`cls xc yc w h`）→ 按规则吸附 → 写回（仅 `--apply`）
- `--dry-run`（默认）：只算不写
- 报告 JSON：逐框 `before` / `after` / `dx1` / `dx2` / `dh` / `flag` / `band` / `error`，以及每类汇总
- stdout 汇总：每类 n、中位 Δ、超阈值 count

### 5.4 与预标流程衔接

- 迭代训练工具 prelabel 步骤（产 YOLO txt 之后）调用 `snap_boxes.py --apply`（接口约定，具体挂接在迭代工具那侧）
- 独立运行：对 1126×2436 的 labels 目录先 `--dry-run` 看报告，再 `--apply`
- `MHXY/OCR/prelabel_combined.py`（在 MHXY 仓库）的输出 labels 可接同一脚本

### 5.4.1 作用范围（已定）

- **v1 仅作用于 1126×2436 的 iOS 新数据**（`pool/raw` / `rounds/*/pending/labels` 等）
- 旧 dataset（953×1819、491×883，源自 Android 裁剪）**不改动**；脚本按图片尺寸分流，尺寸不匹配的跳过并计数
- 验收用的「有规则标签」样本：由构建者用 v12 模型对 `pool/raw` 跑一遍预标生成临时 labels（放临时目录，不入 dataset）

### 5.5 校验（附带）

- 超过 `flag_threshold_px` 的框列清单（`flag`）
- 气泡类框落在 top/input 带内的 → 标 `band_violation`
- 无规则类 / 非 1126×2436 图 → 跳过并计数

## 6. 留给构建者

- 规则数值微调（中位数 vs 众数；同侧气泡 x1 是否统一为一个常量）
- 报告字段细节 / 控制台表格形式
- 是否加 `--classes` 过滤
- `quote` 等 TBD 字段占位方式

## 7. 验收思路

- `--dry-run` 能在 1126×2436 测试 labels（v12 模型对 `pool/raw` 预标生成的临时 labels）上跑通并输出偏差报告
- `--apply` 后所有有规则的类别的框满足固定值（误差 0）；1/2/3/4 行 `bubble_text` 高度吸附到 ladder 值（131/199/260/330）
- 不带 `--apply` 不写文件
- 非 1126×2436 的图被跳过并在报告里计数
- 越界/非法框被丢弃并报告
- 规则里没有的类原样保留
