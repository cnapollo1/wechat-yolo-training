# Tasks

## 1. 采集侧逐张元数据 sidecar

- [x] 1.1 在 `iPhone-use/scripts/collect_wechat.py` 增加标题群聊类型猜测、会话哈希与逐张 sidecar 写入，并在报告加入 `items`（验证：iPhone-use Python 单测覆盖标题猜测与 sidecar 字段并全部通过）
- [x] 1.2 为 `_collect_chat` 传递屏序号/会话元数据，保持现有 `_collect_chat` 调用兼容（验证：单测调用默认参数仍通过，sidecar 含 `screen_index`）

## 2. 池场景自动预打标与索引

- [x] 2.1 扩展 `iterate_lib/chattype.py` 支持直接由预测框判定单聊/群聊（验证：新增单测通过，原标签输入单测仍通过）
- [x] 2.2 新增 `iterate_lib/pool_index.py`：纯函数派生场景/布局标签、增量读写 `pool/index.json`、默认模型+OCR 标注器与缺失类覆盖统计（验证：新增单测覆盖派生标签、增量更新与异常输入）
- [x] 2.3 在 `iterate.py` 增加 `tag-pool` 子命令与配置路径（验证：`--help` 可见且单测调用 CLI 成功）

## 3. 分层配额选图

- [x] 3.1 `iterate_lib/config.py` 与 `iterate.yaml` 增加 `pool_index`、`select.stratify` 配置与当前缺失类清单（验证：配置加载单测含新字段）
- [x] 3.2 `iterate_lib/select.py` 支持读取池索引、优先级分桶、最大余数配额与分数补位，并在 manifest 记录 `bucket`/策略统计（验证：新增分层单测覆盖配额、空桶补位、无索引回退、幂等）
- [x] 3.3 `iterate_lib/prelabel.py` 在预标注后写出 `pending/scene_tags.json`（验证：prelabel 单测检查文件存在且字段正确）

## 4. 集成验证与文档

- [x] 4.1 运行全部 Python 单测（wechat-yolo-training 与 iPhone-use 相关测试）并确认通过
- [x] 4.2 对现有 `pool/raw` 执行 `tag-pool` 生成 `pool/index.json`，输出单聊/群聊、稀有场景与缺失类统计（验证：索引包含当前全部符合规则图片，统计可复现）
