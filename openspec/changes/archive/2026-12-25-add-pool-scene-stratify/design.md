# Design

## Context

- 现有 `iterate_lib/chattype.py` 已能在 prelabel 阶段根据标签和头像像素判定群聊/单聊（`name_label` 或 ≥2 种不同头像为群聊）。
- `iterate_lib/scoring.py` 在 `select` 阶段已运行模型 + OCR 计算硬图信号，但不返回类别/会话类型标签。
- `pool/raw` 只有图片，没有标签；采集报告只记录会话名、状态与截图数量，截图与会话的映射只能按顺序推断。
- 采集器 `iPhone-use/scripts/collect_wechat.py` 保存截图时只写 PNG 与运行结束时的报告 JSON。

## Goals / Non-Goals

**Goals:**
- 在采集时零额外设备交互地写入逐张元数据 sidecar。
- 采集后、进入训练前，为池中每张截图生成统一的场景索引。
- 让 `select` 能按配置配额选图，且保持现有 API/无索引行为兼容。

**Non-Goals:**
- 不改动检测类别集合与 `layout_rules.yaml` 的标注规则。
- 不追求自动标签 100% 准确；最终训练标签仍以人工复核与 `snap_boxes` 规则为准。
- 不在 `select` 内实时跑模型打标（避免选图变慢、测试变重）；索引由独立命令生成。

## Decisions

### 1. Sidecar 与图片同目录、同 stem

采集器在 `out_dir` 写 `<stem>.json`，图片列表只匹配 `.png/.jpg/.jpeg`，不会影响去重与图片枚举；`merge` 只复制图片和标签，不会把 sidecar 带入 dataset。报告增加 `items` 便于查询。会话标识使用 `sha1(chat_title)[:12]`，标题仍保留在本地 sidecar 供追溯。

### 2. 池索引用 `tag-pool` 离线生成

`iterate_lib/pool_index.py` 提供纯函数（标签派生、分桶、索引读写）和默认推理器（YOLO + RapidOCR）。模型预测给出现有场景集合；OCR 关键词只做稀有场景补充（红包/转账/位置/文件/腾讯会议/名片/群公告），不用于生成训练标签。`chattype` 增加基于像素框的判定函数，供无标签的池图片复用。索引不存 OCR 原文，避免体积和隐私扩散。

### 3. 分桶采用优先级唯一归属

候选只能归属一个桶：`rare` > `boundary` > `single`/`group` > `other`。这样配额互不重叠、实现简单且结果可解释。整数配额用最大余数法分配，桶内按硬图分降序取；不足用未选候选按分数补齐。配置在 `iterate.yaml` 的 `select.stratify`，默认关闭以保持既有测试期望；实际工程配置开启。

### 4. 兼容性

`select_round` 签名保持不变，只从配置读取策略；无索引/关闭时退化为原排序。原有测试的 `iterate.yaml` 不含 `stratify`，走默认关闭或空索引，结果不变。manifest 仅新增字段。

## Risks / Trade-offs

- [自动标签漏检稀有类] → OCR 关键词与模型预测并集；缺失类配额仍可能落空，此时按分数补位，后续人工复核修正后再训练。
- [索引过期] → `tag-pool` 按图片 mtime/size 判断是否增量更新，支持随时重跑；索引中记录模型路径与生成时间。
- [sidecar 落在图片目录] → 只写 `.json`，不影响图片枚举/去重/合并；不进入 dataset。
- [配额过细导致选图僵化] → 保留非配额补位；可随时调整配额或将 `enabled` 置 false 回退。

## Migration Plan

1. 先更新采集器并跑 iPhone-use Python 单测。
2. 更新迭代工具、配置与单测。
3. 对现有 `pool/raw` 运行 `iterate.py tag-pool` 生成索引并统计分布。
4. 下一轮采集后自动带 sidecar，执行 `tag-pool` 后 `select` 即按配额生效；如需回退将 `select.stratify.enabled` 设为 false。
