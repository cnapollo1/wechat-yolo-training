# 迭代训练工具设计（wechat-yolo-training）

- 日期：2026-12-24
- 仓库：`/Users/mac/projects/wechat-yolo-training`
- 范围：新增迭代训练工具（Python CLI），支撑「选难图 → 预标 → 人工复核 → 合并 → 增量微调 + 回放」闭环
- 状态：已确认（用户 2026-12-24 确认：先用 30 类跑闭环 + 开循环前修 val）

## 1. 意图与背景

现有训练流程靠人工决定标哪些图、逐次全量重训，标注成本高，也没有针对模型弱点的反馈闭环。本工具把「找模型看不清的图」自动化：每轮用当前模型扫未标注原图池，把漏检 / 低置信度 / OCR 文本未被检测框覆盖的图挑出来，经人工复核修正后作为下一轮增量训练数据（附少量旧图回放防止遗忘）。目标是用最小标注成本持续提升模型指标。

每轮只处理小批量（默认 30 张），人工复核约 30–60 分钟，训练在 MPS 上约 20–40 分钟，便于高频轮转。

## 2. 目标 / 非目标 / 反目标

### 目标

- 提供 `iterate.py` CLI：`status`、`select`、`prelabel`、`merge`、`train` 五个子命令
- 多信号硬图评分，每轮输出可解释的分数与信号
- 轮次清单 `rounds/round-NN/manifest.json` 记录本轮全流程与指标
- 与 X-AnyLabeling 配合复核（原生 YOLO txt 格式，零转换）
- 增量微调（上一轮 best + 本轮新图 + 回放旧图）
- 采集范围与排除清单作为配置记录在案（采集动作由 iPhone-use / Agent 执行）
- 预留可选 MCP adapter（同一批 Python 函数暴露为 MCP 工具）

### 非目标

- 不做采集 / 投屏（由 iPhone-use 负责）
- 不做标注 GUI（使用第三方 X-AnyLabeling）
- 不做多人协作
- 不改模型架构（沿用现有 train.py 的 YOLOv8 设定）
- 不自动决定类别体系（以 `dataset/wechat.yaml` 为准）

### 反目标

- 未复核的预标不进 dataset
- 合并不得静默覆盖 / 丢失已有数据
- 不把验证集（`dataset/images/val`）卷入训练或改动

## 3. 约束与假定

- 数据格式：`dataset/images/{train,val}` + `dataset/labels/{train,val}`（YOLO txt）+ `dataset/wechat.yaml`（当前 `nc: 30`；**已定：先用 30 类跑通闭环**，类别迁移后续再做；工具动态读取 class names 不硬编码）
- 全图训练、不裁剪；采集分辨率为 iPhone 11 Pro 1125×2436
- 环境：macOS + MPS；已有 `ultralytics`、`opencv-python`、`PyYAML`、`rapidocr_onnxruntime`（仓库 `auto_label_text.py` 已在用）
- 现有数据：train 264 + val 111；基线权重 `runs/detect/runs/train/wechat-yolo-v12-29imgs/weights/best.pt`（路径可配；`runs/` 被 gitignore，仅本地存在）
- 命名约定：合并入 dataset 的图片加 `{seq:05d}_train_` 前缀（与现有 `rename_with_seq.py` 一致），标签同名
- 若类别体系升级（如 30→35 类），先更新 `dataset/wechat.yaml` 与旧标签映射，再跑循环；工具不硬编码类别 ID
- 验证集固定为 `dataset/images/val`（当前 111 张，清理数据卫生后冻结），循环只往 train 加图

## 4. 已确认的决策

| 决策 | 选择 | 原因 |
|---|---|---|
| 工具形态 | Python CLI（`wechat-yolo-training`） | 确定性、快、与 ultralytics 同栈；MCP 只是可选薄适配 |
| 采集 | iPhone-use（MCP/HTTP） | 手机操作由 iPhone-use 负责 |
| 预标 / 复核工具 | X-AnyLabeling | 原生 YOLO txt 读写、本地无服务、省转换 |
| 每轮批量 | 默认 30 张（可配 20–50） | 复核 30–60 分钟、训练 20–40 分钟 |
| 训练策略 | 增量微调 + 回放（新 30 + 旧 30） | 符合「每次训练数据少」、迭代快；回放防遗忘 |
| 采集排除 | 公众号/服务号/订阅号/小程序/视频号/收藏/文件传输助手/微信团队/腾讯新闻 + 非聊天页 | 参考 MHXY `ContactBlocklist` |
| 硬图评分 | 多信号（no_detect / low_conf / ocr_miss / near_threshold） | 见 §6.4 |
| 训练/推理尺寸 | 默认 `imgsz=896`（`--imgsz 1280` 可覆盖） | 640 下小字仅 13–15px 偏小；896 → 18–21px，实测检测 ~25ms（MPS）、40 epoch 训练 ~8 分钟 |
| 类别体系 | 先用现有 **30 类** `dataset/wechat.yaml` | 工具动态读 yaml；v12 权重也是 30 类头；30→39 迁移要重标 card_share 拆分+重建输出层重训，闭环跑通后再做 |
| val 数据卫生 | 开循环前**修**（移除 4 张与 train 重复 + 处理 1 张无 label）再冻结 | 验证泄漏+漏标当负样本，影响 mAP 基线 |

## 5. 方案对比（Approaches）

- **A（选定）分步子命令 + 轮次清单**：`iterate.py` + manifest，多信号打分，X-AnyLabeling 复核，增量微调 + 回放
- **B Label Studio 全程托管**：web 重、接模型预标要 ML backend、每次 JSON 转换；旧脚本直接写 LS sqlite 脆弱
- **C 极简 `select.py`**：只做打分复制，无状态/轮次管理，合并易乱

A 被选中。

## 6. 设计细节

### 6.1 目录结构与模块

```
wechat-yolo-training/
├── iterate.py                    # CLI 入口（argparse，子命令）
├── iterate_lib/
│   ├── __init__.py
│   ├── config.py                 # 读取 iterate.yaml + wechat.yaml
│   ├── manifest.py               # rounds/round-NN/manifest.json 读写
│   ├── dataset.py                # 类别名、dataset 文件操作、序号命名
│   ├── scoring.py                # 硬图评分：YOLO 推理 + RapidOCR 锚点
│   ├── select.py                 # select 命令
│   ├── prelabel.py               # prelabel 命令
│   ├── merge.py                  # merge 命令
│   ├── train.py                  # train 命令（增量微调 + 回放）
│   ├── status.py                 # status 命令
│   └── mcp_server.py             # 可选 MCP adapter（v2）
├── iterate.yaml                  # 工具配置
├── pool/
│   └── raw/                      # 未标注原图池（iPhone-use 采集落这里）
├── rounds/
│   └── round-01/
│       ├── manifest.json
│       ├── pending/images/       # select 选出的硬图
│       └── pending/labels/       # prelabel 生成的 txt + classes.txt
└── docs/superpowers/specs/2026-12-24-iterative-training-design.md
```

- `python iterate.py <cmd>` 从仓库根运行；读 `iterate.yaml`
- 每个子命令可 `--json` 输出便于 Agent 解析

### 6.2 配置 `iterate.yaml`

```yaml
dataset_yaml: dataset/wechat.yaml
train_images: dataset/images/train
train_labels: dataset/labels/train
val_images: dataset/images/val
pool_raw: pool/raw
rounds_dir: rounds
current_model: runs/detect/runs/train/wechat-yolo-v12-29imgs/weights/best.pt

select:
  batch_size: 30
  conf: 0.25
  low_conf_hi: 0.5
  ocr_anchor: true
  ocr_min_conf: 0.5
  dedupe: true

prelabel:
  high_conf: 0.7
  low_conf_floor: 0.25

train:
  base_model: auto          # auto = 上一轮 best / current_model
  epochs: 40
  imgsz: 896                # 默认 896（小字 18–21px）；可用 --imgsz 1280 覆盖
  batch: 8
  device: mps
  replay: 30                # 旧图回放数量
  lr0: 0.0005
  patience: 20

blocklist:                  # 采集排除词（记录用；采集侧执行）
  - 公众号
  - 服务号
  - 订阅号
  - 小程序
  - 视频号
  - 收藏
  - 文件传输助手
  - 微信团队
  - 腾讯新闻
```

（键名为初版，构建时可微调；阈值 / 数量均可在 CLI 覆盖）

### 6.3 轮次状态机与 manifest

`rounds/round-NN/manifest.json`：

```json
{
  "round": 1,
  "created_at": "2026-12-24T...",
  "state": "selected",
  "base_model": "runs/train/.../best.pt",
  "select": {
    "batch_size": 30, "pool_size": 1200,
    "selected": [
      {"id": "000012", "src": "pool/raw/xxx.png", "score": 0.93,
       "signals": {"no_detect": true, "n_low_conf": 3, "ocr_miss": 2, "n_det": 0}}
    ]
  },
  "prelabel": {"model": "...", "high_conf": 0.7, "done": 30},
  "review": {"tool": "x-anylabeling", "reviewed": 30, "rejected": 0},
  "merge": {"added": 30, "next_seq": 295},
  "train": {"out_dir": "runs/train/wechat-yolo-r1", "epochs": 40,
            "eval": {"mAP50": 0.87, "mAP50_95": 0.61}, "weights": ".../best.pt"}
}
```

- 状态流：`selected → prelabeled → reviewed → merged → trained`
- 每个子命令只从允许的前置 state 推进并写回；`status` 展示当前轮次 / 待办
- 重复执行做幂等检查（同轮同状态不重复写）

### 6.4 select：硬图评分

对 `pool/raw` 每张图（跳过已处理 / 已拒绝 / 已合并，跳过精确重复 md5 + 感知哈希近似重复）：

1. 用当前模型推理 `conf=0.25, iou=0.5`
2. 计算信号
   - `no_detect`：`n_det == 0`（完全没检出）
   - `n_low_conf`：置信度落在 `[conf, low_conf_hi)`（0.25–0.5）的框数
   - `ocr_miss`：RapidOCR 在聊天区域识别出的文本行中，**未被任何检测框覆盖**（覆盖率 < 阈值）的条数 → 强漏检信号
   - `near_threshold`：置信度在 0.5–0.65 的边缘框数
3. 综合分（权重可配）：

   ```
   score = 2.0*no_detect + 1.0*min(n_low_conf,5)/5 + 1.5*min(ocr_miss,5)/5 + 0.5*min(near_threshold,5)/5
   ```

4. 取分最高的 N 张（同分按 `n_low_conf`、`ocr_miss` 降序）；不足 N 张时随机补齐池中剩余图
5. 复制图片到 `rounds/round-NN/pending/images/`（保留原 stem）
6. `--class rare` 选项：用 OCR 关键词（转账/红包/位置/名片/合并转发/文章/小程序）优先挑出可能含稀有类的图
7. 维护 `pool/rejected.txt`（人工删掉的图不再入选）；已入选 / 已合并的从池中排除（按路径或哈希记录）

### 6.5 prelabel：自动初标

- 对 `pending/images/` 用当前模型推理（`conf=0.25`）→ 写 `pending/labels/<stem>.txt`（YOLO 归一化）
- **预标后调用几何吸附**：对 1126×2436 图调用 `scripts/snap_boxes.py`（`layout_rules.yaml`）把固定列/高度吸附一致（详见 `2026-12-24-geometry-snap-design.md`）
- 同时写 `pending/labels/classes.txt`（从 `wechat.yaml` 的 names 顺序生成，供 X-AnyLabeling 识别类名）
- 置信度 < `high_conf` 的框在 manifest 的 `prelabel` 中标记为「需复核」，并可生成调试叠加图 `pending/debug/`（可选）
- 预标失败 / 0 框的图仍保留，供人工标注

### 6.6 X-AnyLabeling 复核约定

人工步骤：

1. 启动 X-AnyLabeling（桌面 App）
2. 打开 `rounds/round-NN/pending/images/`（同目录 `labels/` 自动加载）
3. 修正：补漏框、删误检、改类别；删除整张不需要的图（视为「拒绝」）
4. 保存（X-AnyLabeling 原地写回 YOLO txt）
5. 回到 CLI：`python iterate.py merge --round NN`

- 类别以 `classes.txt` / `wechat.yaml` 一致；X-AnyLabeling 的内置 AI 自动标注可选用（可选，不依赖）
- 若图片被删除 → merge 记为 rejected，写入 `pool/rejected.txt`

### 6.7 merge：校验与入库

`iterate.py merge --round NN`：

1. 校验：`pending/images` 内每张图存在同名 label（缺失→拒绝并告警）；类 ID < nc；坐标合法（0..1，x2>x1）
2. 去重：哈希匹配已存在 dataset（**train 与 val 都算**，防止验证集泄漏）的跳过
3. 入库：复制到 `dataset/images/train/`，命名 `{next_seq:05d}_train_<原stem>.png`；标签到 `dataset/labels/train/<同名>.txt`
4. `next_seq` = 当前 train 最大序号 + 1
5. 写入 manifest `merge`，state → merged
6. **不碰** `dataset/images/val`、`dataset/labels/val`

> 启动前一次性数据卫生（循环期间 val 冻结）：val 现有 4 张与 train 字节级重复（`train_978x2176_..._20261002_174732/174851/175928/175955.png`）+ 1 张无 label（`00336_val_..._194102_897.png`）。循环开始前处理这 5 处（从 val 移除重复 / 补标或移除漏标图），之后循环内不再改动 val。`status` 在 val 有缺标/重复时给出告警。

### 6.8 train：增量微调 + 回放

`iterate.py train --round NN`：

1. 构造本轮训练清单（临时 `wechat-round.yaml` + 文件列表）：
   - 本轮合并的 N 张新图
   - + 从 dataset 已有 train 中**分层抽样** R 张旧图（默认 R=30；按类别稀有度优先保证覆盖）
2. 起点权重：上一轮 `best.pt`（首轮 = `iterate.yaml.current_model` = `runs/detect/runs/train/wechat-yolo-v12-29imgs/weights/best.pt`）。**权重缺失时 `train` 明确报错停止**（不回退预训练权重）
3. 调用 ultralytics（复用现有 `train.py` 超参基调但调小）：
   - `epochs=40, imgsz=896, batch=8, device=mps, lr0=0.0005, patience=20, close_mosaic=10`
   - 数据增强同 v12（mosaic/mixup/copy_paste/hsv/translate/scale；`fliplr=0` 保持左右判别）
   - 输出目录取绝对路径 `runs/train/wechat-yolo-r{NN}`（注意 ultralytics 会把 project 再套一层 runs_dir，需显式指定避免嵌套）
   - `--imgsz 1280` 可覆盖为精度优先（小字 26–30px）
4. 训练后在**固定验证集** `dataset/images/val` 评估，写 `eval.mAP50 / mAP50_95 / 各类别 AP` 到 manifest
5. 记录本轮 `weights`。**`current_model` 默认不自动前移**：仅当 `mAP50 ≥ 上轮 mAP50 - 0.01`（阈值可配）才推进到本轮 best；若回退则 manifest 标 `rollback_suggested`、`current_model` 保持上轮，权重保留待人工确认（`--accept` 可强制推进）
6. 回退不覆盖旧权重文件

**imgsz 选择依据**（本机 MPS，YOLOv8s 实测）：640 / 896 / 1280 的小字像素约 13–15 / 18–21 / 26–30 px；单张检测 ~19 / 25 / 27 ms（CPU ~43 / 72 / 102 ms）；40 epoch（60 train + 111 val）训练 ~4 / 8 / 17 分钟。默认 896，`--imgsz 1280` 精度优先；最终部署推理尺寸与训练保持一致。

### 6.9 status

`iterate.py status [--json]` 输出：

- 当前轮次、状态、下一步待办
- 未标注池数量 `pool/raw`、已拒绝数量
- dataset train/val 图片数、各类别框数（稀有类占比）
- 各轮 eval 指标（mAP50 等）趋势

### 6.10 MCP adapter（可选，第二阶段）

- `iterate_lib/mcp_server.py`：用 Python `mcp` SDK 暴露工具 → 与 CLI 共用同一批函数：
  - `iterate_status()`、`iterate_select(n=30)`、`iterate_prelabel()`、`iterate_merge(round)`、`iterate_train(round)`
- 注册到 OpenCode MCP 配置即可让 Agent 驱动；**不在 v1 实现**，CLI 完成后随时可加

### 6.11 采集范围与排除（由 iPhone-use / Agent 执行）

**排除（会话级，参考 MHXY `ContactBlocklist`；Name 前缀匹配 + Summary 完全匹配）**：
`公众号、服务号、订阅号、小程序、视频号、收藏、文件传输助手、微信团队、腾讯新闻`

**排除（页面级）**：朋友圈、通讯录、设置、搜索页、小程序内页、文章页——只在微信「聊天详情页」截图

**采集覆盖（对齐 35 类）**：

- 常见：`text` / `image` / `voice` / `video` / `file` / `quote` / `emoji`
- 中等：`contact` / `miniprogram` / `link_card`（公众号文章、网页、视频号、音乐、直播）
- 稀有：`transfer` / `red_envelope` / `location` / `merged_forward`
- 自然出现：`avatar_other/self`、`name_label`、`timestamp`、`system_notification`、`call_record`、`group_announcement`、`notification_banner`、`unread_badge`
- 多样性：深/浅色 × 单聊/群聊 × 稀疏/密集 × self/other

**每轮数量建议**：默认 30 张硬图；稀有类专项轮 15–20 张（转账/红包/位置/名片/合并转发每类 5–10 张）

## 7. 留给构建者

- 权重默认值（评分权重、OCR 覆盖率阈值）是初值，按实际效果调
- X-AnyLabeling 版本与安装方式（官网 / 发行版）
- `pool/raw` 与 iPhone-use 采集落盘的衔接方式（Agent 手动 / MCP 或 HTTP API 抓取）
- 感知哈希算法选择（dHash 之类）
- `iterate.yaml` 键名细节

## 8. 验收思路

- `iterate.py status / select / prelabel / merge / train` 均可运行且幂等（`--dry-run` / `--json`）
- select 在有 YOLO 模型的条件下能产出评分清单；无模型时回退随机选图
- merge 后 dataset 计数增加且命名 / 标签合法；val 未被改动
- train 产出新权重并在 val 上输出 mAP 指标
- 全流程跑通一轮（30 张）后可复现第二轮
