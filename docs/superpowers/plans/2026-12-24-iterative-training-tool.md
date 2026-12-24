# 迭代训练工具（iterate）实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `wechat-yolo-training` 新增 `iterate.py` + `iterate_lib/`（config/manifest/dataset/scoring/select/prelabel/merge/train/status），实现「选难图 → 预标(+几何吸附) → 人工复核 → 合并 → 增量微调 + 回放」闭环；开循环前清理 val 数据卫生。

**Architecture:** 分步子命令 CLI（argparse 子命令）读写 `iterate.yaml` + `rounds/round-NN/manifest.json`；纯函数（评分信号、标签校验、命名/哈希）可单测；YOLO / RapidOCR / ultralytics 仅在薄包装处调用，测试可注入 fake。状态机 `selected → prelabeled → merged → trained`，重复执行幂等。

**Tech Stack:** Python 3.14（`.venv`：ultralytics、Pillow、PyYAML、opencv-python、rapidocr_onnxruntime）、`unittest`、MPS。

**Spec:** `docs/superpowers/specs/2026-12-24-iterative-training-design.md`（+ 几何吸附 `2026-12-24-geometry-snap-design.md`）

## Global Constraints

- 类别体系：现有 **30 类** `dataset/wechat.yaml`（工具动态读，不硬编码）；imgsz 默认 **896**（可 `--imgsz` 覆盖）
- 每轮默认 **30** 张、增量微调 + **回放 30** 张、`epochs=40`、`batch=8`、`device=mps`、`lr0=0.0005`、`patience=20`、`close_mosaic=10`、`fliplr=0`
- 起点权重默认 `runs/detect/runs/train/wechat-yolo-v12-29imgs/weights/best.pt`；**缺失直接报错**
- 合并：与 train + val 哈希去重；命名 `{seq:05d}_train_<stem>.png`；**不碰 val**
- 预标后对 1126×2436 图调用 `scripts/snap_boxes.py --apply` 做几何吸附
- 每子命令支持 `--json`；重复执行幂等
- `current_model` 默认不自动前移：`mAP50 ≥ 上轮 - 0.01` 才推进，否则 manifest 标 `rollback_suggested`
- 测试命令：`cd /Users/mac/projects/wechat-yolo-training && .venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v`

## Review Focus

- `pool/raw` 为空或全已处理 → select 不崩，输出空清单
- 待合并图缺 label / label 非法（cls≥nc、坐标越界）→ merge 拒绝并记录
- 待合并图与 train/val 哈希重复 → 跳过并记录
- 训练权重缺失 → train 报错退出，不静默回退
- manifest 处于后一状态时重复命令 → 幂等（不重复选/合并/训练）

---

### Task 1: 配置 + 轮次清单 + dataset 工具

**Files:**
- Create: `iterate.yaml`
- Create: `iterate_lib/__init__.py`、`iterate_lib/config.py`、`iterate_lib/manifest.py`、`iterate_lib/dataset.py`
- Create: `tests/test_iterate_core.py`

**Interfaces:**
- `config.load_config(root: Path = ROOT, path: Path | None = None) -> dict`（与 DEFAULTS 深合并；`ROOT = Path(__file__).resolve().parents[1]`）
- `config.load_class_names(dataset_yaml: Path) -> dict[int, str]`
- `manifest.round_dir(root, n) -> Path`（`root/rounds/round-{n:02d}`）、`load_manifest(root, n) -> dict | None`、`save_manifest(root, n, data) -> Path`、`next_round_number(root) -> int`（无→1，否则 max+1）
- `dataset.list_images(dir) -> list[Path]`（.png/.jpg/.jpeg 小写）、`find_image(dir, stem) -> Path|None`、`md5_file(p) -> str`、`next_seq(train_images: Path) -> int`（最大数字前缀+1，默认 1）

- [ ] **Step 1: 写失败测试 `tests/test_iterate_core.py`**

```python
import tempfile, unittest
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iterate_lib import config, manifest, dataset

class CoreTests(unittest.TestCase):
    def test_load_config_defaults(self):
        cfg = config.load_config(ROOT)
        self.assertEqual(cfg["select"]["batch_size"], 30)
        self.assertEqual(cfg["train"]["imgsz"], 896)
        self.assertEqual(cfg["train"]["replay"], 30)

    def test_load_class_names(self):
        names = config.load_class_names(ROOT / "dataset" / "wechat.yaml")
        self.assertEqual(names[0], "bubble_text")
        self.assertEqual(len(names), 30)

    def test_manifest_roundtrip(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            self.assertEqual(manifest.next_round_number(root), 1)
            manifest.save_manifest(root, 1, {"round": 1, "state": "selected"})
            self.assertEqual(manifest.load_manifest(root, 1)["state"], "selected")
            self.assertEqual(manifest.next_round_number(root), 2)

    def test_next_seq(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "00001_train_a.png").write_bytes(b"")
            (d / "00007_train_b.png").write_bytes(b"")
            self.assertEqual(dataset.next_seq(d), 8)
            self.assertEqual(dataset.next_seq(d / "empty"), 1)

    def test_list_images_and_md5(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "b.jpg").write_bytes(b"x"); (d / "a.png").write_bytes(b"y"); (d / "c.txt").write_bytes(b"z")
            self.assertEqual([p.name for p in dataset.list_images(d)], ["a.png", "b.jpg"])
            self.assertEqual(dataset.md5_file(d / "a.png"), dataset.md5_file(d / "a.png"))

if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 运行确认失败**

Run: `.venv/bin/python -m unittest discover -s tests -p 'test_iterate_core.py' -v` → `ModuleNotFoundError: No module named 'iterate_lib'`

- [ ] **Step 3: 实现**

`iterate.yaml`：

```yaml
dataset_yaml: dataset/wechat.yaml
train_images: dataset/images/train
train_labels: dataset/labels/train
val_images: dataset/images/val
val_labels: dataset/labels/val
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
  snap: true

train:
  base_model: auto
  epochs: 40
  imgsz: 896
  batch: 8
  device: mps
  replay: 30
  lr0: 0.0005
  patience: 20
```

实现要点：`load_config` 先 `yaml.safe_load(iterate.yaml)`（不存在则用 DEFAULTS）再与 `DEFAULTS` 深合并（dict 递归合并）→ 相对路径保持字符串（由调用方用 `root / cfg[...]` 拼）。
`manifest.round_dir` → `root / "rounds" / f"round-{n:02d}"`；`load_manifest` 读 `round_dir/manifest.json`，不存在返回 None；`save_manifest` 建目录写 json（ensure_ascii=False, indent=2）。
`next_seq`: 扫描 `*.png` 等，取 stem 前缀 `split("_")[0]` 可转 int 的最大值 +1，空目录返回 1。

- [ ] **Step 4: 测试通过**（5 tests）
- [ ] **Step 5: Commit** `feat: 迭代训练工具基础（配置/轮次清单/dataset 工具）`

---

### Task 2: 硬图评分纯函数 `scoring.py`

**Files:** Create `iterate_lib/scoring.py`；append `tests/test_iterate_scoring.py`

**Interfaces:**
- `compute_signals(detections, ocr_items, width, height, cfg=None) -> dict`
  - `detections`: `[{"cls": int, "conf": float, "box": (x1,y1,x2,y2)}]`（像素）
  - `ocr_items`: `[{"x": c, "y": c, "text": str}]`（像素中心）
  - 返回 `{"n_det", "no_detect", "n_low_conf", "n_near", "ocr_miss", "rare_hits"}`
  - `n_low_conf`：conf∈[conf, low_conf_hi)；`n_near`：conf∈[low_conf_hi, 0.65)；`no_detect = n_det==0`
  - `ocr_miss`：OCR 中心在聊天带 `0.12H ≤ y ≤ 0.88H` 且不在任何检测框（扩 2px）内的条数
  - `rare_hits`：OCR text 含稀有词（转账/红包/位置/名片/合并转发/文章/小程序/视频号/音乐/直播）的条数
  - cfg 非给定用 `{"conf":0.25,"low_conf_hi":0.5}`
- `score_signals(sig) -> float` = `2.0*no_detect + 1.0*min(n_low_conf,5)/5 + 1.5*min(ocr_miss,5)/5 + 0.5*min(n_near,5)/5`

- [ ] **Step 1: 失败测试 `tests/test_iterate_scoring.py`**

```python
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from iterate_lib import scoring

class ScoringTests(unittest.TestCase):
    def test_no_detect_high_score(self):
        sig = scoring.compute_signals([], [], 1126, 2436)
        self.assertTrue(sig["no_detect"])
        self.assertEqual(scoring.score_signals(sig), 2.0)

    def test_low_conf_and_near(self):
        dets = [
            {"cls": 0, "conf": 0.3, "box": (100, 300, 400, 400)},
            {"cls": 0, "conf": 0.55, "box": (100, 500, 400, 600)},
            {"cls": 0, "conf": 0.9, "box": (100, 700, 400, 800)},
        ]
        sig = scoring.compute_signals(dets, [], 1126, 2436)
        self.assertEqual(sig["n_det"], 3)
        self.assertEqual(sig["n_low_conf"], 1)
        self.assertEqual(sig["n_near"], 1)
        self.assertFalse(sig["no_detect"])

    def test_ocr_miss_and_band(self):
        dets = [{"cls": 0, "conf": 0.9, "box": (100, 500, 400, 600)}]
        ocr = [
            {"x": 200, "y": 550, "text": "covered"},      # 框内 → 覆盖
            {"x": 800, "y": 800, "text": "missed"},       # 带内未覆盖 → miss
            {"x": 200, "y": 50, "text": "status bar"},    # 顶栏带 → 不算
            {"x": 200, "y": 2350, "text": "input"},       # 输入栏带 → 不算
        ]
        sig = scoring.compute_signals(dets, ocr, 1126, 2436)
        self.assertEqual(sig["ocr_miss"], 1)

    def test_rare_hits(self):
        ocr = [{"x": 200, "y": 500, "text": "这个红包真大"},
               {"x": 200, "y": 600, "text": "普通消息"}]
        sig = scoring.compute_signals([], ocr, 1126, 2436)
        self.assertEqual(sig["rare_hits"], 1)

    def test_score_formula(self):
        sig = {"no_detect": False, "n_low_conf": 3, "ocr_miss": 2, "n_near": 4}
        expected = 1.0 * 3 / 5 + 1.5 * 2 / 5 + 0.5 * 4 / 5
        self.assertAlmostEqual(scoring.score_signals(sig), expected)
```

- [ ] **Step 2: 失败确认** → `ModuleNotFoundError: No module named 'iterate_lib.scoring'`
- [ ] **Step 3: 实现**（纯函数；用点是否在矩形内判断覆盖；`RARE_KEYWORDS` 常量）
- [ ] **Step 4: 测试通过**（5 tests）
- [ ] **Step 5: Commit** `feat: 硬图评分纯函数`

---

### Task 3: select 命令

**Files:** Create `iterate_lib/select.py`；append `tests/test_iterate_select.py`

**Interfaces:**
- `select_round(root: Path = ROOT, round_no: int | None = None, batch_size: int | None = None, rare: bool = False, scorer=None) -> dict`
  - `scorer(image_path: Path) -> (signals: dict, score: float)`（默认 None 时延迟 import 真实 `score_image`，见 Task 4）
  - 返回 manifest dict，**写入** `rounds/round-NN/manifest.json`：`{"round", "created_at", "state": "selected", "base_model", "select": {"batch_size", "pool_size", "selected": [{"src","score","signals"}]}}`
  - 跳过 `pool/state.json` 中 processed / rejected 的哈希；选中后把哈希加入 processed；复制图到 `round_dir/pending/images/`
  - `rare=True`：按 `(rare_hits, score)` 降序
  - 幂等：若 `round_no` 已有 manifest 且 state 不是 selected → 直接返回既有 manifest（不重复选）
  - 池空或全处理 → 仍写 manifest（selected=[]），不崩

- [ ] **Step 1: 失败测试（关键断言）**

```python
import json, tempfile, unittest
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iterate_lib import select as select_mod, config

class SelectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "pool" / "raw").mkdir(parents=True)
        for i in range(5):
            (self.root / "pool" / "raw" / f"img{i}.png").write_bytes(bytes([i]) * 16)
        (self.root / "iterate.yaml").write_text("select: {batch_size: 2, conf: 0.25}\n")

    def _scorer(self, p):
        i = int(p.stem[-1])
        return ({"no_detect": i == 0, "n_low_conf": i, "ocr_miss": 0, "n_near": 0, "rare_hits": 0}, float(i))

    def test_select_top_and_copy(self):
        m = select_mod.select_round(self.root, 1, batch_size=2, scorer=self._scorer)
        self.assertEqual(m["state"], "selected")
        names = [Path(s["src"]).name for s in m["select"]["selected"]]
        self.assertEqual(names, ["img4.png", "img3.png"])
        self.assertTrue((self.root / "rounds" / "round-01" / "pending" / "images" / "img4.png").exists())
        # processed 记录 → 再选不重复
        m2 = select_mod.select_round(self.root, 2, batch_size=2, scorer=self._scorer)
        names2 = [Path(s["src"]).name for s in m2["select"]["selected"]]
        self.assertEqual(names2, ["img2.png", "img1.png"])

    def test_idempotent_round(self):
        m1 = select_mod.select_round(self.root, 1, batch_size=1, scorer=self._scorer)
        m2 = select_mod.select_round(self.root, 1, batch_size=1, scorer=self._scorer)
        self.assertEqual(m1["select"]["selected"][0]["src"], m2["select"]["selected"][0]["src"])

    def test_empty_pool(self):
        for p in (self.root / "pool" / "raw").glob("*"): p.unlink()
        m = select_mod.select_round(self.root, 1, scorer=self._scorer)
        self.assertEqual(m["select"]["selected"], [])
```

- [ ] **Step 2: 失败确认**
- [ ] **Step 3: 实现**（`pool/state.json` 读写 `{"processed": [...], "rejected": [...]}`；候选按 score 降序；复制用 `shutil.copy2`；`\n` 内幂等）
- [ ] **Step 4: 测试通过**（3 tests）
- [ ] **Step 5: Commit** `feat: select 硬图选择`

---

### Task 4: 真实评分包装 + prelabel（含几何吸附）

**Files:** Modify `iterate_lib/scoring.py`（加真实包装）；Create `iterate_lib/prelabel.py`；append `tests/test_iterate_prelabel.py`

**Interfaces:**
- `scoring.score_image(image_path: Path, model, ocr, cfg: dict) -> (signals, score)`：`model.predict(...)`→detections；`ocr(str(path))`→ocr items（`RapidOCR` 返回 `[(box, text, score)]`，box 四点多边形，中心取均值）
- `prelabel.prelabel_round(root=ROOT, round_no=None, conf=None, predictor=None, snap=None) -> dict`
  - manifest 必须存在且 state == "selected"（否则 raise ValueError）
  - `predictor(image_path) -> list[dict]`：`{"cls": int, "conf": float, "xyxy": [x1,y1,x2,y2]}`；None 用真实 ultralytics 模型（`cfg["current_model"]`，缺失报错）
  - 写 `pending/labels/<stem>.txt`（6 位小数归一化）、`pending/labels/classes.txt`（names 按索引 0..n-1）
  - `snap` 默认 cfg["prelabel"]["snap"]；True 时调用 `scripts/snap_boxes.py --images pending/images --labels pending/labels --rules layout_rules.yaml --dataset-yaml <dataset_yaml> --apply`（subprocess）
  - 写 manifest `prelabel: {"model","high_conf","done","low_conf_boxes"}`，state → "prelabeled"
  - 幂等：state 已是 prelabeled 直接返回

- [ ] **Step 1: 失败测试**

```python
import tempfile, unittest
from pathlib import Path
import sys
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iterate_lib import prelabel, manifest

class PrelabelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "rounds" / "round-01" / "pending" / "images").mkdir(parents=True)
        (self.root / "dataset").mkdir()
        (self.root / "dataset" / "wechat.yaml").write_text("names:\n  0: bubble_text\n  1: bubble_text_self\n")
        Image.new("RGB", (1126, 2436), (240, 240, 240)).save(
            self.root / "rounds" / "round-01" / "pending" / "images" / "a.png")
        manifest.save_manifest(self.root, 1, {"round": 1, "state": "selected"})

    def test_prelabel_writes_labels(self):
        def predictor(p):
            return [{"cls": 0, "conf": 0.9, "xyxy": [190, 100, 600, 231]}]
        m = prelabel.prelabel_round(self.root, 1, predictor=predictor, snap=False)
        txt = (self.root / "rounds" / "round-01" / "pending" / "labels" / "a.txt").read_text().strip()
        self.assertEqual(len(txt.split()), 5)
        self.assertEqual(txt.split()[0], "0")
        classes = (self.root / "rounds" / "round-01" / "pending" / "labels" / "classes.txt").read_text().splitlines()
        self.assertEqual(classes, ["bubble_text", "bubble_text_self"])
        self.assertEqual(m["state"], "prelabeled")

    def test_requires_selected_state(self):
        manifest.save_manifest(self.root, 1, {"round": 1, "state": "prelabeled"})
        with self.assertRaises(ValueError):
            prelabel.prelabel_round(self.root, 1, predictor=lambda p: [], snap=False)
```

- [ ] **Step 2: 失败确认**
- [ ] **Step 3: 实现**（含 `--conf` 默认 0.25 与 lowconf 计数；snap subprocess 用 `sys.executable` + 仓库根 `scripts/snap_boxes.py`）
- [ ] **Step 4: 测试通过**（2 tests）
- [ ] **Step 5: Commit** `feat: prelabel 预标 + 几何吸附衔接`

---

### Task 5: merge 合并校验与入库

**Files:** Create `iterate_lib/merge.py`；append `tests/test_iterate_merge.py`

**Interfaces:**
- `merge_round(root=ROOT, round_no=None) -> dict`
  - manifest state ∈ {"prelabeled"}（否则 ValueError；若已 "merged"/"trained" 直接返回）
  - 待合并 = `pending/images/*`；找不到 label（或缺 label）/ 非法（cls≥nc 或坐标越界 x1<0 …）/ 与 train+val 哈希重 → 跳过并分别计数/记录
  - 通过：复制到 `dataset/images/train/{seq:05d}_train_{stem}.png`（seq 从 `dataset.next_seq` 起递增）与 `dataset/labels/train/<同名>.txt`
  - manifest `merge: {"added", "skipped_duplicate", "rejected", "files": [...], "next_seq"}`，state → "merged"
  - **不碰 val**
  - 记录 rejected 到 `rounds/round-NN/merge_rejected.json`（可选）

- [ ] **Step 1: 失败测试**

```python
import hashlib, tempfile, unittest
from pathlib import Path
import sys
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iterate_lib import merge, manifest

class MergeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for d in ("dataset/images/train", "dataset/labels/train", "dataset/images/val", "dataset/labels/val",
                  "rounds/round-01/pending/images", "rounds/round-01/pending/labels"):
            (self.root / d).mkdir(parents=True)
        (self.root / "dataset" / "wechat.yaml").write_text(
            "names:\n  0: bubble_text\n  1: bubble_text_self\n")
        # 已有一张 train + 一张 val
        Image.new("RGB", (4, 4), (1, 1, 1)).save(self.root / "dataset/images/train/00001_train_old.png")
        Image.new("RGB", (4, 4), (2, 2, 2)).save(self.root / "dataset/images/val/val1.png")
        self.png_new = self.root / "rounds/round-01/pending/images/new.png"
        Image.new("RGB", (4, 4), (3, 3, 3)).save(self.png_new)
        (self.root / "rounds/round-01/pending/labels/new.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        self.dupsrc = self.root / "rounds/round-01/pending/images/dup.png"
        self.dupsrc.write_bytes((self.root / "dataset/images/val/val1.png").read_bytes())
        (self.root / "rounds/round-01/pending/labels/dup.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        manifest.save_manifest(self.root, 1, {"round": 1, "state": "prelabeled"})

    def test_merge_adds_and_dedupes(self):
        m = merge.merge_round(self.root, 1)
        self.assertEqual(m["state"], "merged")
        self.assertEqual(m["merge"]["added"], 1)
        self.assertEqual(m["merge"]["skipped_duplicate"], 1)
        added = list((self.root / "dataset/images/train").glob("00002_train_new.png"))
        self.assertEqual(len(added), 1)
        self.assertTrue((self.root / "dataset/labels/train/00002_train_new.txt").exists())
        self.assertEqual(m["merge"]["next_seq"], 3)

    def test_invalid_label_rejected(self):
        (self.root / "rounds/round-01/pending/labels/new.txt").write_text("0 0.5 0.5 1.5 0.1\n")
        (self.root / "rounds/round-01/pending/labels/dup.txt").unlink()
        m = merge.merge_round(self.root, 1)
        self.assertEqual(m["merge"]["added"], 0)
        self.assertEqual(len(m["merge"]["rejected"]), 2)

    def test_val_unchanged(self):
        before = sorted(p.name for p in (self.root / "dataset/images/val").iterdir())
        merge.merge_round(self.root, 1)
        self.assertEqual(sorted(p.name for p in (self.root / "dataset/images/val").iterdir()), before)
```

- [ ] **Step 2: 失败确认**
- [ ] **Step 3: 实现**（`_validate_label_file(path, nc)` 纯函数：逐行 5 段、0≤xc,yc,w,h≤1、w>0/h>0；哈希用 `dataset.md5_file`）
- [ ] **Step 4: 测试通过**（3 tests）
- [ ] **Step 5: Commit** `feat: merge 合并校验与入库`

---

### Task 6: train 增量微调 + 回放

**Files:** Create `iterate_lib/train.py`；append `tests/test_iterate_train.py`

**Interfaces:**
- `train.load_cfg(root) -> dict`（`config.load_config(root)` 薄包装，供测试用）
- `build_round_train_list(root, cfg, manifest, replay_count=30) -> list[Path]`：本轮 `merge.files`（`dataset/images/train/<name>`）+ 从 dataset train 其它图里按 seed=42 抽样 `replay_count` 张（不含本轮；v1 随机抽样，稀有类分层留后续）
- `train_round(root=ROOT, round_no=None, epochs=None, imgsz=None, accept=False, trainer=None) -> dict`
  - manifest state 必须 "merged"（已 trained 直接返回；否则 ValueError）
  - 权重 = `rounds/current.json`.current_model（不存在→`cfg["current_model"]`）；**文件不存在 raise FileNotFoundError**
  - 生成 `rounds/round-NN/wechat-round.yaml`（`path: root`, `train: <train_list.txt>`, `val: dataset/images/val`, `nc`, `names` 来自 dataset yaml）与 `train_list.txt`
  - `trainer(weights, data_yaml, args) -> {"mAP50": float, "mAP50_95": float, "weights": str}`；None 时调真实 ultralytics（`epochs/imgsz/batch/device/lr0/patience/close_mosaic=10/fliplr=0`，输出 `runs/train/wechat-yolo-r{NN}`，train 后 `model.val`）
  - 比较：`prev = current.json.get("mAP50")`；`new >= prev - 0.01` 或 prev 为 None → 更新 `rounds/current.json`（`current_model`, `mAP50`）；否则 `rollback_suggested=True` 不更新
  - manifest `train: {"out_dir", "epochs", "eval": {"mAP50", "mAP50_95"}, "weights", "rollback_suggested"}`，state → "trained"

- [ ] **Step 1: 失败测试**

```python
import json, tempfile, unittest
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iterate_lib import train as train_mod, manifest

class TrainTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "dataset/images/val").mkdir(parents=True)
        (self.root / "dataset/labels/val").mkdir(parents=True)
        (self.root / "dataset/images/train").mkdir(parents=True)
        (self.root / "dataset/labels/train").mkdir(parents=True)
        (self.root / "dataset/wechat.yaml").write_text("names:\n  0: bubble_text\n")
        for i in range(5):
            (self.root / f"dataset/images/train/0000{i}_train_old.png").write_bytes(b"old")
        (self.root / "iterate.yaml").write_text(
            "current_model: weights.pt\ntrain: {epochs: 40, imgsz: 896, replay: 2}\n")
        (self.root / "weights.pt").write_bytes(b"w")
        manifest.save_manifest(self.root, 1, {
            "round": 1, "state": "merged",
            "merge": {"files": ["00006_train_new.png"], "added": 1}})
        (self.root / "dataset/images/train/00006_train_new.png").write_bytes(b"new")

    def test_build_train_list_has_replay(self):
        cfg = train_mod.load_cfg(self.root)
        m = manifest.load_manifest(self.root, 1)
        files = train_mod.build_round_train_list(self.root, cfg, m, replay_count=2)
        names = [Path(p).name for p in files]
        self.assertIn("00006_train_new.png", names)
        self.assertEqual(len(files), 3)

    def test_train_round_records_and_updates_current(self):
        calls = {}
        def fake_trainer(weights, data_yaml, args):
            calls["weights"] = str(weights); calls["args"] = args
            return {"mAP50": 0.7, "mAP50_95": 0.5, "weights": str(self.root / "new.pt")}
        m = train_mod.train_round(self.root, 1, trainer=fake_trainer)
        self.assertEqual(m["state"], "trained")
        self.assertEqual(m["train"]["eval"]["mAP50"], 0.7)
        cur = json.loads((self.root / "rounds" / "current.json").read_text())
        self.assertEqual(cur["mAP50"], 0.7)
        self.assertEqual(m["train"]["rollback_suggested"], False)

    def test_missing_weights_raises(self):
        (self.root / "weights.pt").unlink()
        with self.assertRaises(FileNotFoundError):
            train_mod.train_round(self.root, 1, trainer=lambda *a: {})

    def test_rollback_when_regressed(self):
        (self.root / "rounds").mkdir(exist_ok=True)
        (self.root / "rounds" / "current.json").write_text(json.dumps(
            {"current_model": str(self.root / "weights.pt"), "mAP50": 0.8}))
        m = train_mod.train_round(self.root, 1, trainer=lambda *a: {"mAP50": 0.5, "mAP50_95": 0.3, "weights": str(self.root / "new.pt")})
        self.assertTrue(m["train"]["rollback_suggested"])
        cur = json.loads((self.root / "rounds" / "current.json").read_text())
        self.assertEqual(cur["mAP50"], 0.8)
```

- [ ] **Step 2: 失败确认**
- [ ] **Step 3: 实现**（`load_cfg(root)` 小助手：`config.load_config(root)`；trainer 默认实现见 Interfaces；yaml 用 `yaml.safe_dump` 写 names 为 `{int: name}`）
- [ ] **Step 4: 测试通过**（4 tests）
- [ ] **Step 5: Commit** `feat: train 增量微调 + 回放 + 回退判定`

---

### Task 7: status + CLI `iterate.py`

**Files:** Create `iterate_lib/status.py`、`iterate.py`；append `tests/test_iterate_cli.py`

**Interfaces:**
- `status.status_report(root=ROOT) -> dict`：`{"rounds": [...], "current_round": n, "state": ..., "next": [...], "pool": {"raw": n, "processed": n, "rejected": n}, "dataset": {"train": n, "val": n, "class_boxes": {...}}, "eval_history": [{"round", "mAP50"}]}`
- `iterate.py`：argparse subcommands `select|prelabel|merge|train|status`，支持 `--json`；每个子命令调用对应 `*_round`；`--round`、`select --batch/--rare`、`prelabel --conf`、`train --epochs/--imgsz/--accept`。v1 暂不做 `--dry-run`（用 `--json` 查看结果；`select` 的幂等/不复制由 --json 检查）
- `main(argv=None) -> int`（0 成功，1 异常打印 stderr）

- [ ] **Step 1: 失败测试**

```python
import json, subprocess, sys, tempfile, unittest
from pathlib import Path
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]

class CliTests(unittest.TestCase):
    def test_status_json(self):
        r = subprocess.run([sys.executable, str(ROOT / "iterate.py"), "status", "--json"],
                           capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads(r.stdout)
        self.assertIn("dataset", data)
        self.assertIn("rounds", data)

    def test_select_cli_roundtrip(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "pool" / "raw").mkdir(parents=True)
            Image.new("RGB", (1126, 2436), (240, 240, 240)).save(root / "pool" / "raw" / "a.png")
            (root / "iterate.yaml").write_text("select: {batch_size: 1}\n")
            # fake scorer via 环境变量? 直接调用模块即可（CLI 的真实 scorer 需要模型，跳过）
            ...
```
> 说明：CLI 的 select/prelabel 需要真实模型；CLI 测试只覆盖 `status`/参数解析与 `--json` 输出骨架（其余由前序模块测试覆盖）。

- [ ] **Step 2: 失败确认**
- [ ] **Step 3: 实现**
- [ ] **Step 4: 测试通过**
- [ ] **Step 5: Commit** `feat: iterate CLI（status 等子命令）`

---

### Task 8: val 数据卫生 + 端到端第 1 轮

**Files:** 无代码改动（数据卫生脚本命令）；可选新增 `docs` 说明

- [ ] **Step 1: val 清理**（把 4 张与 train 重复的 val 图 + 那张无 label 的图移到 `dataset/quarantine/val/`，对应 label 一并移走）
  - 结果：`dataset/images/val` = 106、`dataset/labels/val` = 106、无 val 重复/缺 label
- [ ] **Step 2: 真机数据 round 1**：
  - `python3 iterate.py status --json`
  - `python3 iterate.py select --batch 30 --json`（pool/raw 38 → 选 30 张）
  - `python3 iterate.py prelabel --json`（当前模型预标 + snap_boxes 吸附）
  - （人工复核：X-AnyLabeling 可选）
  - `python3 iterate.py merge --json`
  - `python3 iterate.py train --json`（40 epoch，896，MPS；约 8–20 分钟）→ 产出 `runs/train/wechat-yolo-r01/weights/best.pt` 与 eval mAP50
- [ ] **Step 3: 复跑 `iterate.py status --json`**，确认 manifest state=trained、eval 记录、current.json 更新
- [ ] **Step 4: Commit（如有修正）**
