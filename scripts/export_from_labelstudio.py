#!/usr/bin/env python3
"""
从 LabelStudio 数据库导出标注到 YOLO 格式。

读取 task_completion 表中的标注数据，转换为 YOLO .txt 格式，
覆盖或追加到 dataset/labels/ 目录中。

用法:
    python scripts/export_from_labelstudio.py --dry-run
    python scripts/export_from_labelstudio.py
"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

DB_PATH = Path.home() / "Library/Application Support/label-studio/label_studio.sqlite3"
LABEL_DIR = Path("dataset/labels")

# LabelStudio label name → YOLO class id
CLASS_MAP = {
    "bubble_text": 0, "bubble_text_self": 1, "bubble_image": 2,
    "bubble_voice": 3, "bubble_video": 4, "bubble_quote": 5,
    "bubble_forward": 6, "card_share": 7, "redpacket": 8,
    "transfer": 9, "call_record": 10, "system_notification": 11,
    "avatar_other": 12, "name_label": 13, "timestamp": 14,
    "unread_badge": 15, "sticker": 16, "avatar_self": 17,
    "notification_banner": 18, "group_announcement": 19,
    "bubble_image_self": 20, "bubble_voice_self": 21,
    "bubble_video_self": 22, "bubble_quote_self": 23,
    "bubble_forward_self": 24, "card_share_self": 25,
    "redpacket_self": 26, "transfer_self": 27,
    "call_record_self": 28, "sticker_self": 29,
}


def ls_to_yolo(result_items: list, img_w: int, img_h: int) -> list[str]:
    """将 LabelStudio 标注转为 YOLO 标签行。"""
    lines = []
    for item in result_items:
        if item.get("type") != "rectanglelabels":
            continue
        value = item.get("value", {})
        labels = value.get("rectanglelabels", [])
        if not labels:
            continue
        label_name = labels[0]
        if label_name not in CLASS_MAP:
            print(f"  [WARN] 未知标签: {label_name}", file=sys.stderr)
            continue
        class_id = CLASS_MAP[label_name]
        # LabelStudio 百分比 → YOLO 归一化
        x = value["x"] / 100.0
        y = value["y"] / 100.0
        w = value["width"] / 100.0
        h = value["height"] / 100.0
        cx = x + w / 2
        cy = y + h / 2
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()

    # 获取所有有内容的标注
    cur.execute("""
        SELECT tc.id, tc.task_id, tc.result, tc.result_count
        FROM task_completion tc
        WHERE tc.result IS NOT NULL AND tc.result != '' AND tc.result != '[]'
        AND tc.result_count > 0
        ORDER BY tc.id
    """)
    annotations = cur.fetchall()
    print(f"找到 {len(annotations)} 条有效标注")

    # 建立 task_id → task.data 映射
    cur.execute("SELECT id, data FROM task")
    task_map = {}
    for tid, data_str in cur.fetchall():
        data = json.loads(data_str)
        # filename 字段（带序号），或从 image 路径提取
        filename = data.get("filename", "")
        if not filename:
            img_path = data.get("image", "")
            filename = img_path.split("/")[-1]
        task_map[tid] = filename
    conn.close()

    exported = 0
    skipped = 0
    total_labels = 0

    for ann_id, task_id, result_str, result_count in annotations:
        filename = task_map.get(task_id, "")
        if not filename:
            skipped += 1
            continue

        # 提取 stem（去掉 .png）
        stem = Path(filename).stem

        # 确定目录（train 或 val）
        if "val_" in stem:
            label_dir = LABEL_DIR / "val"
        else:
            label_dir = LABEL_DIR / "train"

        # 解析标注
        result = json.loads(result_str)
        yolo_lines = ls_to_yolo(result, 0, 0)  # img_w/h 不影响百分比转换

        if not yolo_lines:
            skipped += 1
            continue

        label_path = label_dir / f"{stem}.txt"

        if args.dry_run:
            print(f"  {stem}: {len(yolo_lines)} 个框 → {label_path.name}")
            total_labels += len(yolo_lines)
            exported += 1
            continue

        # 写入（覆盖已有标签，因为这是人工修正过的）
        label_path.parent.mkdir(parents=True, exist_ok=True)
        with open(label_path, "w") as f:
            f.write("\n".join(yolo_lines) + "\n")
        exported += 1
        total_labels += len(yolo_lines)

    print(f"\n导出完成: {exported} 张图片, {total_labels} 个标签框")
    print(f"跳过: {skipped} 条")

    if not args.dry_run:
        print(f"已写入 {LABEL_DIR}/train/ 和 {LABEL_DIR}/val/")


if __name__ == "__main__":
    main()
