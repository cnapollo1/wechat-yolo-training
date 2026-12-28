# 复核目录（X-AnyLabeling 专用）

统一从这里打开，所有目录下都是「图片 + 同名 .json」，X-AnyLabeling 直接选目录即可：

| 用途 | 打开这个目录 | 文件命名 |
|---|---|---|
| 当前训练集（194 张 iPhone） | `/Users/mac/projects/wechat-yolo-training/review/train` | `r3_365_train_wx_...png`（前缀 r1~r6 表示轮次） |
| 当前验证集（60 张 iPhone） | `/Users/mac/projects/wechat-yolo-training/review/val` | `wx_...png` |
| 第 7 轮待复核（30 张） | `/Users/mac/projects/wechat-yolo-training/review/round-07` | `wx_...png` |
| 第 6 轮（30 张） | `/Users/mac/projects/wechat-yolo-training/review/round-06` | `wx_...png` |
| 第 5 轮（30 张） | `/Users/mac/projects/wechat-yolo-training/review/round-05` | `wx_...png` |
| 第 4 轮（30 张） | `/Users/mac/projects/wechat-yolo-training/review/round-04` | `wx_...png` |
| 第 3 轮（30 张） | `/Users/mac/projects/wechat-yolo-training/review/round-03` | `wx_...png` |
| 第 2 轮（45 张） | `/Users/mac/projects/wechat-yolo-training/review/round-02` | `wx_...png` |
| 第 1 轮（29 张） | `/Users/mac/projects/wechat-yolo-training/review/round-01` | `wx_...png` |

说明：
- `round-01..04` 是指向 `rounds/round-NN/pending/images` 的软链接，在 X-AnyLabeling 里编辑保存会直接写到真实 pending 目录；
- `review/train`、`review/val` 的图片是硬链接、json 是从当前 `dataset/labels/{train,val}` 生成的副本；如果在这里修改并保存，请告诉我，我再同步回 dataset 的 txt/标签；
- 以后我列文件名时会同时写清「在 `review/xxx` 下的文件名」，不再只给裸文件名。

## 训练文件命名

`r<轮次>_<全局序号>_train_<原采集文件名>.png`，例如 `r3_365_train_wx_20261225-194253_59.png` 表示 round-03 入库、全局序号 365 的训练图。
