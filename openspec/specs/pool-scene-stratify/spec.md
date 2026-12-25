# pool-scene-stratify Specification

## Purpose

为采集池提供可检索的会话/场景分类元数据，并让选图环节能够按缺口和版式分层配额选取训练样本。

## Requirements

### Requirement: 采集截图写入逐张元数据 sidecar

采集器保存每张截图时 MUST 同时写入一份 JSON sidecar，并在采集报告的 `items` 中记录同样元数据。

#### Scenario: 采集保存截图

- **WHEN** 采集器成功保存一张新截图 `wx_<ts>_<seq>.png`
- **THEN** 同目录生成 `<stem>.json`，包含 `image`、`chat_id`（会话名哈希）、`chat_title`、`chat_type_guess`、`screen_index`、`captured_at`
- **AND** 采集报告的 `items` 列表按保存顺序包含对应条目

#### Scenario: 标题含群人数的会话

- **WHEN** 会话标题匹配 `（数字）` 或 `(数字)` 后缀，或以「群聊」开头
- **THEN** `chat_type_guess` 为 `group`，否则为 `unknown`

### Requirement: 池场景自动预打标索引

系统 MUST 支持一条命令扫描 `pool/raw` 中的 iPhone 截图，生成 `pool/index.json`，把每张图片映射为结构化标签。

#### Scenario: 生成索引

- **WHEN** 执行 `tag-pool` 命令
- **THEN** 对每张符合数据规则的截图写入 `chat_type`（`single`/`group`）、`scenes`（模型预测类别与 OCR 关键词补充）、`layout`（`top_announcement`、`notification_banner`、`has_self`、`has_other`、`long_text`）与 `collector` 元数据（若存在 sidecar）
- **AND** 重复执行只更新新增或变更的图片，索引文件保持可读 JSON

#### Scenario: 不依赖训练标签

- **WHEN** 池中图片尚无 YOLO 标签文件
- **THEN** 预打标仍能基于当前模型预测与 OCR 生成标签

### Requirement: 分层配额选图

`select` MUST 支持按配置的分层配额从候选中选图，并保持无索引时的原有行为。

#### Scenario: 按配额选图

- **WHEN** 池索引存在且 `select.stratify.enabled` 为真，且批次大小为 N
- **THEN** 每个候选按优先级归入唯一桶：`rare`（命中 `rare_classes`）> `boundary`（含布局边界标签）> `single`/`group`（会话类型）> `other`
- **AND** 按 `quotas` 计算各桶整数配额，桶内按硬图分数从高到低选取
- **AND** 配额未用完时，从剩余候选中按分数从高到低补足 N 张
- **AND** 选中结果在 manifest 中记录每张的 `bucket` 与策略统计

#### Scenario: 缺少索引或未启用

- **WHEN** `select.stratify.enabled` 为假或 `pool/index.json` 不存在
- **THEN** 选图结果与原有按分数取 top-N 的行为一致

#### Scenario: 同一轮幂等

- **WHEN** 对同一 round 重复调用 `select`
- **THEN** 直接返回已有 manifest，不重复选图
