# val60 冻结记录

- 冻结时间：2026-12-28T08:21:33
- 图片数：60（原 val30 + 30 张候选）
- 框数：854，覆盖 44/46 类；缺失：`share_code_self`、`group_invite_card_self`
- 数据目录：`dataset/images/val`、`dataset/labels/val`（仅 iPhone 1126×2436 参与评估）
- 评估列表与配置：`rounds/val60/val_list.txt`、`rounds/val60/wechat-val60.yaml`
- 新增候选：30 张（见 `rounds/val60/candidates_merged.json`）；未并入的 3 张留在 `val_candidates` 归档

## 基线重评（val60）

| 模型 | mAP50 | mAP50-95 | P | R |
|---|---:|---:|---:|---:|
| r03 | 0.5131 | 0.4950 | 0.6890 | 0.4865 |
| r04 | 0.5324 | 0.5163 | 0.6143 | 0.5329 |
| r04_5 | 0.6427 | 0.6187 | 0.7243 | 0.6269 |
| r05 | 0.6669 | 0.6473 | 0.7241 | 0.6173 |
| r06 | 0.6816 | 0.6618 | 0.7240 | 0.6230 |

> 注意：val60 是按稀有类定向补强的困难验证集（含大量新稀有类），与旧 val30 的 0.88 不可直接比较；后续 round-07+ 统一以 val60 为基线。

- 当前模型：R06（`rounds/current.json` 已更新为 val60 基线）
