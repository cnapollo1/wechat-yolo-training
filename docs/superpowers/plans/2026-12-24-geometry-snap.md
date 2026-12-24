# 微信标注几何吸附（geometry snap）实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `wechat-yolo-training` 新增 `layout_rules.yaml` + `scripts/snap_boxes.py`，把 1126×2436 iOS 微信截图的 YOLO 标框按固定几何列/高度/阶梯吸附，保证自动预标标签一致。

**Architecture:** 规则集中写在 `layout_rules.yaml`（1126×2436 像素坐标系）；`scripts/snap_boxes.py` 读 YOLO 标签（`cls xc yc w h` 归一化）→ 转像素 → 按类规则吸附 → 输出偏差报告；默认 dry-run，`--apply` 才写回。核心是纯函数 `apply_rule` 与 `process_labels`，CLI 只是薄包装。

**Tech Stack:** Python 3.14（仓库 `.venv`）、Pillow、PyYAML、`unittest`（无 pytest）。

**Spec:** `docs/superpowers/specs/2026-12-24-geometry-snap-design.md`

## Global Constraints

- 只处理尺寸 = `rules["resolution"]`（1126×2436）的图片；其它尺寸**跳过并计数**，旧 Android dataset（953×1819 / 491×883）不动
- 不带 `--apply` **绝不写文件**（默认 dry-run）
- 吸附后 clamp 到图内；若 `x2<=x1` 或 `y2<=y1` → 丢弃该框并在报告标 `error`
- 规则里没有的类：原样保留，不进报告 items
- 写回 YOLO 格式 `cls xc yc w h`，归一化 6 位小数
- 不强制 y 方向（`box` 规则除外）
- 坐标系：canonical 值以 1126×2436 为准（比标称 1125 宽 1px）
- 测试命令：`cd wechat-yolo-training && python3 -m unittest discover -s tests -p 'test_*.py' -v`（在 `.venv` 里跑）

## Review Focus

- label 行少于 5 段 / 多余空白 / 空文件 → 不崩，跳过并计入 `malformed_lines`
- label 有对应图片缺失 → 跳过并计数 `images_missing_image`
- 规则导致的非法框（`x1` 超过 `x2`）→ `apply_rule` 返回 error，框被丢弃、报告 `errors+1`
- 吸附结果越界 → clamp 到 [0,img_w]/[0,img_h]
- 规则类落在顶栏带/输入栏带 → 报告标 `band`（只告警，不阻止吸附）

---

### Task 1: 规则文件 + 吸附核心 `apply_rule`

**Files:**
- Create: `layout_rules.yaml`
- Create: `scripts/snap_boxes.py`
- Create: `tests/test_snap_boxes.py`（测试目录不存在则新建）

**Interfaces:**
- Produces:
  - `load_rules(path: Path) -> dict`
  - `apply_rule(rule: dict, box: tuple[float, float, float, float], img_w: int, img_h: int) -> tuple[tuple[float, float, float, float] | None, str | None]`
    - `box` 为像素坐标 `(x1,y1,x2,y2)`；成功返回 `(new_box, None)`，失败返回 `(None, error_str)`
    - 应用顺序：`box` → `x1` → `x2` → `width` → `height` / `height_ladder` → `center_x` → clamp → 校验
    - `width`：同时给了 x1 则 `x2 = x1 + v`；给 x2 则 `x1 = x2 - v`
    - `height`：保持中心 y；`height_ladder`：取与当前高度最接近的阶梯值，保持中心 y
    - `center_x`：整框水平平移使中心 = v
    - `box`：四值全设（之后的字段不再覆盖；仍会 clamp/校验）

- [ ] **Step 1: 写失败测试**

```python
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import snap_boxes


class ApplyRuleTests(unittest.TestCase):
    def test_x1(self):
        box, err = snap_boxes.apply_rule({"x1": 36}, (30.0, 100.0, 200.0, 200.0), 1126, 2436)
        self.assertIsNone(err)
        self.assertEqual(box, (36.0, 100.0, 200.0, 200.0))

    def test_x2(self):
        box, err = snap_boxes.apply_rule({"x2": 930}, (100.0, 0.0, 500.0, 50.0), 1126, 2436)
        self.assertIsNone(err)
        self.assertEqual(box, (100.0, 0.0, 930.0, 50.0))

    def test_width_with_x1(self):
        box, _ = snap_boxes.apply_rule({"x1": 196, "width": 703}, (190.0, 100.0, 890.0, 200.0), 1126, 2436)
        self.assertEqual(box[0], 196.0)
        self.assertEqual(box[2], 899.0)

    def test_height_keeps_center(self):
        box, _ = snap_boxes.apply_rule({"height": 330}, (10.0, 100.0, 200.0, 410.0), 1126, 2436)
        self.assertAlmostEqual(box[1], 90.0)
        self.assertAlmostEqual(box[3], 420.0)

    def test_height_ladder_nearest(self):
        box, _ = snap_boxes.apply_rule({"height_ladder": [131, 199, 260, 330]},
                                       (10.0, 100.0, 200.0, 305.0), 1126, 2436)  # h=205 → 199
        self.assertAlmostEqual(box[3] - box[1], 199.0)
        box, _ = snap_boxes.apply_rule({"height_ladder": [131, 199, 260, 330]},
                                       (10.0, 100.0, 200.0, 370.0), 1126, 2436)  # h=270 → 260
        self.assertAlmostEqual(box[3] - box[1], 260.0)

    def test_box_rule(self):
        box, err = snap_boxes.apply_rule({"box": [17, 292, 1091, 432]}, (10.0, 10.0, 20.0, 20.0), 1126, 2436)
        self.assertIsNone(err)
        self.assertEqual(box, (17.0, 292.0, 1091.0, 432.0))

    def test_center_x(self):
        box, _ = snap_boxes.apply_rule({"center_x": 563}, (344.0, 0.0, 652.0, 40.0), 1126, 2436)
        self.assertAlmostEqual((box[0] + box[2]) / 2, 563.0)

    def test_invalid_box_error(self):
        box, err = snap_boxes.apply_rule({"x1": 500}, (100.0, 100.0, 200.0, 200.0), 1126, 2436)
        self.assertIsNone(box)
        self.assertIsNotNone(err)

    def test_clamp(self):
        box, err = snap_boxes.apply_rule({"box": [-5, 0, 1200, 2436]}, (0.0, 0.0, 10.0, 10.0), 1126, 2436)
        self.assertIsNone(err)
        self.assertEqual(box, (0.0, 0.0, 1126.0, 2436.0))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 运行测试确认失败**

Run: `cd /Users/mac/projects/wechat-yolo-training && .venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'snap_boxes'`

- [ ] **Step 3: 写 `layout_rules.yaml` 与 `scripts/snap_boxes.py` 的最小实现**

`layout_rules.yaml`（与设计文档 §5.1 一致）：

```yaml
# 微信 iOS 聊天界面几何吸附规则（iPhone 11 Pro 1126×2436 截图实测）
# 只对 [1126, 2436] 的图片生效；其它分辨率跳过。
resolution: [1126, 2436]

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

bands:
  top:   {y_max: 290}
  input: {y_min: 2165}

flag_threshold_px: 12
```

`scripts/snap_boxes.py` 只实现 `load_rules` 与 `apply_rule`（其余 Task 再加）：

```python
#!/usr/bin/env python3
"""微信标注几何吸附（geometry snap）：按 layout_rules.yaml 吸附 YOLO 标签。"""

from __future__ import annotations

from pathlib import Path

import yaml


def load_rules(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def apply_rule(rule, box, img_w, img_h):
    """按规则吸附像素框 (x1,y1,x2,y2)；返回 (新框, None) 或 (None, 错误)。"""
    x1, y1, x2, y2 = box
    if "box" in rule:
        x1, y1, x2, y2 = (float(v) for v in rule["box"])
    else:
        if "x1" in rule:
            x1 = float(rule["x1"])
        if "x2" in rule:
            x2 = float(rule["x2"])
        if "width" in rule:
            w = float(rule["width"])
            if "x1" in rule:
                x2 = x1 + w
            elif "x2" in rule:
                x1 = x2 - w
            else:
                x2 = x1 + w
        if "height" in rule:
            cy = (y1 + y2) / 2.0
            y1 = cy - float(rule["height"]) / 2.0
            y2 = cy + float(rule["height"]) / 2.0
        if "height_ladder" in rule:
            cur = y2 - y1
            target = min(rule["height_ladder"], key=lambda v: abs(v - cur))
            cy = (y1 + y2) / 2.0
            y1 = cy - float(target) / 2.0
            y2 = cy + float(target) / 2.0
        if "center_x" in rule:
            dx = float(rule["center_x"]) - (x1 + x2) / 2.0
            x1 += dx
            x2 += dx
    x1 = max(0.0, min(float(img_w), x1))
    x2 = max(0.0, min(float(img_w), x2))
    y1 = max(0.0, min(float(img_h), y1))
    y2 = max(0.0, min(float(img_h), y2))
    if x2 <= x1 or y2 <= y1:
        return None, "invalid box after snap"
    return (x1, y1, x2, y2), None
```

- [ ] **Step 4: 运行测试确认通过**

Run: `cd /Users/mac/projects/wechat-yolo-training && .venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v`
Expected: PASS（9 tests）

- [ ] **Step 5: Commit**

```bash
cd /Users/mac/projects/wechat-yolo-training
git add layout_rules.yaml scripts/snap_boxes.py tests/test_snap_boxes.py
git commit -m "feat: 新增几何吸附规则与 apply_rule 核心"
```

---

### Task 2: 标签目录处理 `process_labels`（dry-run / apply）

**Files:**
- Modify: `scripts/snap_boxes.py`
- Modify: `tests/test_snap_boxes.py`

**Interfaces:**
- Consumes: Task 1 `apply_rule`
- Produces:
  - `load_class_names(dataset_yaml: Path) -> dict[int, str]`（读 `names`，key 转 int）
  - `process_labels(images_dir: Path, labels_dir: Path, rules: dict, class_names: dict[int, str], apply: bool = False) -> dict`
    - 返回报告 dict：
      - `images_scanned`, `images_skipped_resolution`, `images_missing_image`
      - `boxes_total`, `boxes_ruled`, `boxes_flagged`, `boxes_error`, `malformed_lines`
      - `items`: `[{"image": str, "class": str, "before": [x1,y1,x2,y2], "after": [..], "flag": bool, "error": str|None}]`（只含有规则的类）
    - `apply=True` 时写回 `labels_dir` 的同名 txt（`cls xc yc w h`，6 位小数）；`False` 时不动文件

- [ ] **Step 1: 写失败测试（追加到 `tests/test_snap_boxes.py`）**

```python
import tempfile
from PIL import Image


class ProcessLabelsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.images = root / "images"
        self.labels = root / "labels"
        self.images.mkdir()
        self.labels.mkdir()
        self.rules = {
            "resolution": [1126, 2436],
            "classes": {"avatar_other": {"x1": 36, "x2": 162, "height": 129}},
            "bands": {"top": {"y_max": 290}, "input": {"y_min": 2165}},
            "flag_threshold_px": 12,
        }
        self.names = {0: "avatar_other", 9: "other_cls"}

    def _write(self, name, w, h, lines):
        Image.new("RGB", (w, h), (240, 240, 240)).save(self.images / f"{name}.png")
        (self.labels / f"{name}.txt").write_text("\n".join(lines) + "\n")

    def test_dry_run_does_not_modify(self):
        orig = "0 0.084 0.5 0.116 0.053"
        self._write("a", 1126, 2436, [orig])
        rep = snap_boxes.process_labels(self.images, self.labels, self.rules, self.names, apply=False)
        self.assertEqual(rep["images_scanned"], 1)
        self.assertEqual(len(rep["items"]), 1)
        self.assertEqual(rep["items"][0]["class"], "avatar_other")
        self.assertEqual((self.labels / "a.txt").read_text().strip(), orig)

    def test_apply_writes_fixed_box(self):
        self._write("a", 1126, 2436, ["0 0.084 0.5 0.116 0.053"])
        snap_boxes.process_labels(self.images, self.labels, self.rules, self.names, apply=True)
        parts = (self.labels / "a.txt").read_text().split()
        xc, yc, w, h = map(float, parts[1:5])
        x1 = (xc - w / 2) * 1126
        x2 = (xc + w / 2) * 1126
        hh = h * 2436
        self.assertAlmostEqual(x1, 36.0, delta=0.01)
        self.assertAlmostEqual(x2, 162.0, delta=0.01)
        self.assertAlmostEqual(hh, 129.0, delta=0.01)
        self.assertEqual(len(parts), 5)

    def test_non_target_resolution_skipped(self):
        self._write("b", 100, 100, ["0 0.5 0.5 0.1 0.1"])
        rep = snap_boxes.process_labels(self.images, self.labels, self.rules, self.names, apply=False)
        self.assertEqual(rep["images_skipped_resolution"], 1)
        self.assertEqual(rep["items"], [])

    def test_unknown_class_untouched(self):
        line = "9 0.5 0.5 0.2 0.2"
        self._write("c", 1126, 2436, [line])
        snap_boxes.process_labels(self.images, self.labels, self.rules, self.names, apply=True)
        self.assertEqual((self.labels / "c.txt").read_text().strip(), line)

    def test_malformed_line_does_not_crash(self):
        self._write("d", 1126, 2436, ["0 0.5 0.5", "0 0.084 0.5 0.116 0.053"])
        rep = snap_boxes.process_labels(self.images, self.labels, self.rules, self.names, apply=False)
        self.assertEqual(rep["malformed_lines"], 1)
        self.assertEqual(len(rep["items"]), 1)

    def test_missing_image_counted(self):
        (self.labels / "e.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        rep = snap_boxes.process_labels(self.images, self.labels, self.rules, self.names, apply=False)
        self.assertEqual(rep["images_missing_image"], 1)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `cd /Users/mac/projects/wechat-yolo-training && .venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v`
Expected: FAIL — `AttributeError: module 'snap_boxes' has no attribute 'process_labels'`

- [ ] **Step 3: 实现 `load_class_names` 与 `process_labels`**

实现要点：
- 找图片：`images_dir / f"{label_stem}.png"`，再试 `.jpg` / `.jpeg`；找不到 → `images_missing_image += 1`，跳过
- 图片尺寸用 `PIL.Image.open(...).size`；`!= tuple(rules["resolution"])` → `images_skipped_resolution += 1`，跳过
- 逐行 `parts = line.split()`；`len(parts) != 5` → `malformed_lines += 1`，跳过（`apply` 时保留原行）
- `cls_id = int(parts[0])`；`name = class_names.get(cls_id)`；若 `name not in rules["classes"]` → 原样保留
- 转像素：`x1=(xc-w/2)*W, y1=(yc-h/2)*H, x2=(xc+w/2)*W, y2=(yc+h/2)*H`
- `apply_rule(rule, box, W, H)` → error → `boxes_error += 1` 并丢弃该框（apply 时不写这一行）；成功 → 计算 `flag = max(|dx1|,|dx2|,|dy1|,|dy2|) > flag_threshold_px`（阈值取 `rules.get("flag_threshold_px", 12)`）
- `apply=True`：把该文件所有“有规则类的框行”用新坐标重写（归一化 6 位小数：`xc=(x1+x2)/2/W` 等），无规则类/畸形行原样保留

- [ ] **Step 4: 运行测试确认通过**

Run: `cd /Users/mac/projects/wechat-yolo-training && .venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v`
Expected: PASS（15 tests）

- [ ] **Step 5: Commit**

```bash
cd /Users/mac/projects/wechat-yolo-training
git add scripts/snap_boxes.py tests/test_snap_boxes.py
git commit -m "feat: snap_boxes 支持标签目录处理（dry-run/apply）"
```

---

### Task 3: 固定带校验 + 汇总 + CLI

**Files:**
- Modify: `scripts/snap_boxes.py`
- Modify: `tests/test_snap_boxes.py`

**Interfaces:**
- Consumes: Task 2 `process_labels` / `load_class_names`
- Produces:
  - `check_band(box: tuple[float,float,float,float], bands: dict) -> str | None` — 返回 `"top"` / `"input"` / `None`
    - `top`: `y1 < bands["top"]["y_max"]`；`input`: `y2 > bands["input"]["y_min"]`
  - `build_summary(items: list[dict]) -> dict[str, dict]` — 每类 `{"n", "flagged"}`
  - `main(argv: list[str] | None = None) -> int` — CLI：
    ```
    python3 scripts/snap_boxes.py --images DIR --labels DIR \
      [--rules layout_rules.yaml] [--dataset-yaml dataset/wechat.yaml] \
      [--apply] [--report snap_report.json]
    ```
    - 默认 dry-run；`--apply` 写回
    - `--report` 写 JSON 报告（`items` + 汇总 + 计数）
    - stdout 打印一行汇总：`[snap] images=.. boxes=.. ruled=.. flagged=.. errors=..`
  - `process_labels` 的 `items` 增加 `band` 字段（`check_band` 结果）

- [ ] **Step 1: 写失败测试（追加）**

```python
import json
import subprocess


class BandCliTests(unittest.TestCase):
    def test_check_band(self):
        bands = {"top": {"y_max": 290}, "input": {"y_min": 2165}}
        self.assertEqual(snap_boxes.check_band((36.0, 200.0, 162.0, 330.0), bands), "top")
        self.assertEqual(snap_boxes.check_band((36.0, 2000.0, 162.0, 2300.0), bands), "input")
        self.assertIsNone(snap_boxes.check_band((36.0, 500.0, 162.0, 630.0), bands))

    def test_build_summary(self):
        items = [
            {"class": "avatar_other", "flag": False},
            {"class": "avatar_other", "flag": True},
            {"class": "bubble_text", "flag": False},
        ]
        s = snap_boxes.build_summary(items)
        self.assertEqual(s["avatar_other"], {"n": 2, "flagged": 1})
        self.assertEqual(s["bubble_text"], {"n": 1, "flagged": 0})

    def test_cli_dry_run_then_apply(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            Image.new("RGB", (1126, 2436), (240, 240, 240)).save(images / "a.png")
            (labels / "a.txt").write_text("0 0.084 0.5 0.116 0.053\n")
            rules = root / "rules.yaml"
            rules.write_text(
                "resolution: [1126, 2436]\n"
                "classes:\n  avatar_other: {x1: 36, x2: 162, height: 129}\n"
                "bands:\n  top: {y_max: 290}\n  input: {y_min: 2165}\n"
                "flag_threshold_px: 12\n"
            )
            names = root / "wechat.yaml"
            names.write_text("names:\n  0: avatar_other\n")
            report = root / "report.json"
            base = [sys.executable, str(ROOT / "scripts" / "snap_boxes.py"),
                    "--images", str(images), "--labels", str(labels),
                    "--rules", str(rules), "--dataset-yaml", str(names), "--report", str(report)]
            before = (labels / "a.txt").read_text()
            r = subprocess.run(base, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("[snap]", r.stdout)
            self.assertTrue(report.exists())
            self.assertEqual((labels / "a.txt").read_text(), before)
            data = json.loads(report.read_text())
            self.assertEqual(data["images_scanned"], 1)
            r = subprocess.run(base + ["--apply"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotEqual((labels / "a.txt").read_text(), before)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `cd /Users/mac/projects/wechat-yolo-training && .venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v`
Expected: FAIL — `AttributeError: module 'snap_boxes' has no attribute 'check_band'`

- [ ] **Step 3: 实现 `check_band`、`build_summary`、`main` 并给 items 加 `band`**

`argparse`：`--images`（required）、`--labels`（required）、`--rules`（default `layout_rules.yaml`）、`--dataset-yaml`（default `dataset/wechat.yaml`）、`--apply`（store_true）、`--report`（default None）。`main()` 返回 0；异常时返回 1 并 `print(..., file=sys.stderr)`。
`--report` 写 `json.dumps(report, ensure_ascii=False, indent=2)`。

- [ ] **Step 4: 运行测试确认通过**

Run: `cd /Users/mac/projects/wechat-yolo-training && .venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v`
Expected: PASS（18 tests）

- [ ] **Step 5: Commit**

```bash
cd /Users/mac/projects/wechat-yolo-training
git add scripts/snap_boxes.py tests/test_snap_boxes.py
git commit -m "feat: snap_boxes CLI（dry-run/apply/报告/固定带校验）"
```

---

### Task 4: 端到端验收（v12 对 pool/raw 预标 → dry-run → apply）

**Files:**
- 不新增仓库文件；临时产物放 `/tmp/snap_demo/`

**Interfaces:**
- Consumes: Task 3 的 CLI；v12 权重 `runs/detect/runs/train/wechat-yolo-v12-29imgs/weights/best.pt`

- [ ] **Step 1: 用 v12 模型对 `pool/raw` 生成临时预标 labels**

```bash
cd /Users/mac/projects/wechat-yolo-training
mkdir -p /tmp/snap_demo/labels
.venv/bin/python - <<'EOF'
from pathlib import Path
from ultralytics import YOLO
m = YOLO("runs/detect/runs/train/wechat-yolo-v12-29imgs/weights/best.pt")
out = Path("/tmp/snap_demo/labels")
for img in sorted(Path("pool/raw").glob("*.png")):
    r = m.predict(str(img), imgsz=896, conf=0.55, verbose=False)[0]
    lines = []
    for b in r.boxes:
        cls = int(b.cls[0]); xc, yc, w, h = [float(v) for v in b.xywhn[0].tolist()]
        lines.append(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    (out / (img.stem + ".txt")).write_text("\n".join(lines) + "\n")
print("labels:", len(list(out.glob("*.txt"))))
EOF
```
Expected: `labels: 38`

- [ ] **Step 2: dry-run（不改文件）**

```bash
cd /Users/mac/projects/wechat-yolo-training
.venv/bin/python scripts/snap_boxes.py --images pool/raw --labels /tmp/snap_demo/labels --report /tmp/snap_demo/report_dry.json
```
Expected: 输出 `[snap] images=38 ...`；`report_dry.json` 有 items & 汇总；labels 文件内容未变

- [ ] **Step 3: apply 并验证固定值**

```bash
cd /Users/mac/projects/wechat-yolo-training
.venv/bin/python scripts/snap_boxes.py --images pool/raw --labels /tmp/snap_demo/labels --apply --report /tmp/snap_demo/report_apply.json
```
然后用一段校验脚本确认：`avatar_other` 的 x1=36/x2=162/h=129、`bubble_text` x1=190 且高度 ∈ {131,199,260,330}、`group_announcement` = (17,292,1091,432)（误差 ≤0.5px）

- [ ] **Step 4: 旧 Android 数据不被改动（负向检查）**

```bash
cd /Users/mac/projects/wechat-yolo-training
git status --short dataset/
.venv/bin/python scripts/snap_boxes.py --images dataset/images/train --labels dataset/labels/train --report /tmp/snap_demo/report_android.json
```
Expected: `images_skipped_resolution=264`、`items=0`、`dataset/` 无改动

- [ ] **Step 5: Commit（若有任何修正）**

```bash
cd /Users/mac/projects/wechat-yolo-training
git status --short
# 如无改动，无需提交；如有规则/脚本修正，提交并说明
```
