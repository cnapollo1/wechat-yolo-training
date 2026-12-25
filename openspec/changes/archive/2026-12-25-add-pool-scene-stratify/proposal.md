# Proposal: 采集元数据、池场景预打标与分层选图

## Why

当前 pool 只有图片和临时采集报告，没有可检索的会话类型/消息场景元数据。现有 89 张 iPhone 截图中约 78% 含昵称标签（群聊占多数），单聊、自己发送的消息和红包/转账/文件卡等稀有场景严重缺失；而 `select` 只按硬图分数排序，无法按缺口均衡采样。需要让采集截图带上分类元数据，并在选图时按分层配额优先补齐弱项。

## What Changes

- **采集侧 sidecar**：采集每张截图时在其旁边写入 JSON sidecar，记录会话 ID/标题、会话类型猜测、屏序号与采集时间；采集报告的 `items` 列出逐张元数据。
- **池场景索引与自动预打标**：新增 `iterate.py tag-pool` 命令，使用当前模型 + OCR + 规则特征扫描 `pool/raw`，生成可增量更新的 `pool/index.json`，为每张图打上 `chat_type`（单聊/群聊）、`scenes`（检测/OCR 场景标签）与布局标签。
- **分层配额选图**：`select` 读取池索引与 `select.stratify` 配置，按「稀有场景 > 边界版式 > 单聊/群聊」桶分配配额，桶内按硬图分数排序，桶不足时用剩余候选按分数补位；无索引时保持原有排序行为。
- **prelabel 场景记录**：预标注完成后同步写入 `pending/scene_tags.json`，便于复核和统计。

## Capabilities

### New Capabilities

- `pool-scene-stratify`: 采集截图元数据 sidecar、池场景自动预打标索引以及按场景配额的分层选图。

### Modified Capabilities

（无）

## Impact

- `iterate_lib/chattype.py`、新增 `iterate_lib/pool_index.py`、`iterate_lib/select.py`、`iterate_lib/prelabel.py`、`iterate_lib/config.py`、`iterate.py`
- `iterate.yaml`（新增 `pool_index` 与 `select.stratify` 配置）
- `Tests`：`tests/test_iterate_pool_index.py`、`tests/test_iterate_select.py`、`tests/test_iterate_chattype.py`
- 采集脚本：`iPhone-use/scripts/collect_wechat.py` 及对应 Python 单测（跨仓库，仅新增只读元数据，不改变采集行为）
