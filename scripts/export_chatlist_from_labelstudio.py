#!/usr/bin/env python3
"""
从 LabelStudio 导出「微信聊天(列表)」的人工标注 → YOLO 格式。

读 task_completion 表的人工标注（而非 prediction），转 YOLO txt，
图片拷贝到 chatlist/images/{train,val}，按 8:2 拆分。

用法:
    python scripts/export_chatlist_from_labelstudio.py            # 导出+拆分
    python scripts/export_chatlist_from_labelstudio.py --dry-run  # 预览
"""
import argparse
import json
import random
import shutil
import sqlite3
import sys
from pathlib import Path

import cv2

DB = Path.home() / "Library/Application Support/label-studio/label_studio.sqlite3"
PROJECT_ID = 3
CHATLIST = Path(__file__).parent.parent / "chatlist"
MEDIA_DIR = Path.home() / "Library/Application Support/label-studio/media"

CLASS_NAMES = {
    0: "avatar", 1: "avatar_group", 2: "red_dot", 3: "unread_count",
    4: "nickname", 5: "wx_work_icon", 6: "last_message", 7: "time_label",
    8: "pinned_icon", 9: "mute_icon", 10: "title_wechat",
    11: "search_icon", 12: "add_icon", 13: "search_bar",
    14: "wechat_logged_in", 15: "bottom_nav", 16: "collapse_pinned",
}
NAME_TO_ID = {v: k for k, v in CLASS_NAMES.items()}


def ls_result_to_yolo(result: list, img_w: int, img_h: int) -> list[str]:
    """LS annotation result → YOLO 行列表。"""
    lines = []
    for item in result:
        value = item.get("value", {})
        labels = value.get("rectanglelabels")
        if not labels:
            continue
        cls_id = NAME_TO_ID.get(labels[0])
        if cls_id is None:
            print(f"  [WARN] 未知类别 {labels[0]}，跳过")
            continue
        x, y = value.get("x", 0), value.get("y", 0)
        w, h = value.get("width", 0), value.get("height", 0)
        # LS 百分比 → YOLO 归一化 cx cy w h
        cx = (x + w / 2) / 100
        cy = (y + h / 2) / 100
        nw, nh = w / 100, h / 100
        # 钳制
        cx = min(max(cx, nw / 2), 1 - nw / 2)
        cy = min(max(cy, nh / 2), 1 - nh / 2)
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not DB.exists():
        print(f"[ERROR] LS DB 不存在: {DB}")
        sys.exit(1)

    conn = sqlite3.connect(str(DB))
    cursor = conn.cursor()
    # 人工标注（排除 cancelled）
    cursor.execute("""
        SELECT tc.task_id, tc.result, json_extract(t.data, '$.filename')
        FROM task_completion tc JOIN task t ON tc.task_id = t.id
        WHERE tc.project_id = ? AND tc.was_cancelled = 0
        ORDER BY t.data
    """, (PROJECT_ID,))
    rows = cursor.fetchall()
    conn.close()
    print(f"人工标注: {len(rows)} 条")

    if not rows:
        print("[ERROR] 没有人工标注")
        sys.exit(1)

    # 转换
    converted = {}  # filename -> (yolo_lines, media_path)
    skipped = 0
    for task_id, result_str, filename in rows:
        if not filename:
            continue
        results = json.loads(result_str or "[]")
        # 图片路径: task.data.image → media 磁盘路径
        # data.image = /data/upload/3/xxx.png → media/upload/3/xxx.png
        cursor2 = conn.cursor() if False else None
        # 重新查 image url
        conn2 = sqlite3.connect(str(DB))
        img_url = conn2.execute(
            "SELECT json_extract(data,'$.image') FROM task WHERE id=?", (task_id,)
        ).fetchone()[0]
        conn2.close()
        rel = img_url.lstrip("/").replace("data/upload", "upload", 1)
        img_path = MEDIA_DIR / rel
        if not img_path.exists():
            print(f"  [WARN] 图片缺失: {img_path}")
            skipped += 1
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            skipped += 1
            continue
        img_h, img_w = img.shape[:2]
        lines = ls_result_to_yolo(results, img_w, img_h)
        converted[filename] = (lines, img_path)

    print(f"转换成功: {len(converted)}, 跳过: {skipped}")

    # 统计类别分布
    dist = {}
    total_boxes = 0
    for lines, _ in converted.values():
        for l in lines:
            cls = int(l.split()[0])
            dist[CLASS_NAMES[cls]] = dist.get(CLASS_NAMES[cls], 0) + 1
            total_boxes += 1
    print(f"总框数: {total_boxes}")
    for name, n in sorted(dist.items(), key=lambda kv: -kv[1]):
        print(f"  {name:20s}: {n}")

    if args.dry_run:
        return

    # 拆分 train/val
    names = sorted(converted.keys())
    random.seed(args.seed)
    random.shuffle(names)
    n_val = max(1, int(len(names) * args.val_ratio))
    val_set = set(names[:n_val])

    # 清空输出目录并写入
    for d in [CHATLIST / "images/train", CHATLIST / "images/val",
              CHATLIST / "labels/train", CHATLIST / "labels/val"]:
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    for fname in names:
        lines, img_path = converted[fname]
        split = "val" if fname in val_set else "train"
        shutil.copy2(img_path, CHATLIST / "images" / split / fname)
        with open(CHATLIST / "labels" / split / f"{Path(fname).stem}.txt", "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

    n_train = len(names) - n_val
    print(f"\n✅ 导出完成:")
    print(f"  train: {n_train} 张 → chatlist/images/train/")
    print(f"  val:   {n_val} 张 → chatlist/images/val/")
    print(f"\n下一步: python train.py --data chatlist/chatlist.yaml --model yolov8n.pt "
          f"--epochs 150 --name chatlist-v1 --project runs/detect")


if __name__ == "__main__":
    main()
