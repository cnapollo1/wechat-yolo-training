#!/usr/bin/env python3
"""
把 YOLO 标签同步到 LabelStudio 作为预标注。
用法: python scripts/sync_to_labelstudio.py [--dry-run]

在 LabelStudio 项目「微信聊天记录」中创建 predictions，
用户可在 LabelStudio 中微调后导出修正后的标注。
"""
import json
import sqlite3
import sys
from pathlib import Path

DB = Path.home() / "Library/Application Support/label-studio/label_studio.sqlite3"
LABEL_DIR = Path("dataset/labels/train")
CLASS_NAMES = {
    0: "bubble_text", 1: "bubble_text_self", 2: "bubble_image",
    3: "bubble_voice", 4: "bubble_video", 5: "bubble_quote",
    6: "bubble_forward", 7: "card_share", 8: "redpacket",
    9: "transfer", 10: "call_record", 11: "system_notification",
    12: "avatar_other", 13: "name_label", 14: "timestamp",
    15: "unread_badge", 16: "sticker", 17: "avatar_self",
    18: "notification_banner", 19: "group_announcement",
    20: "bubble_image_self", 21: "bubble_voice_self", 22: "bubble_video_self",
    23: "bubble_quote_self", 24: "bubble_forward_self",
    25: "card_share_self", 26: "redpacket_self", 27: "transfer_self",
    28: "call_record_self", 29: "sticker_self",
}


def yolo_to_ls_annotations(label_path: Path, img_w: int, img_h: int) -> list[dict]:
    """把 YOLO .txt 转成 LabelStudio rectanglelabels 格式。"""
    annotations = []
    if not label_path.exists():
        return annotations
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        # YOLO 归一化 → LabelStudio 百分比
        ls_x = (cx - w / 2) * 100
        ls_y = (cy - h / 2) * 100
        ls_w = w * 100
        ls_h = h * 100
        label_name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
        annotations.append({
            "type": "rectanglelabels",
            "value": {
                "x": round(ls_x, 2),
                "y": round(ls_y, 2),
                "width": round(ls_w, 2),
                "height": round(ls_h, 2),
                "rectanglelabels": [label_name],
            },
            "from_name": "label",
            "to_name": "image",
        })
    return annotations


def main():
    dry_run = "--dry-run" in sys.argv

    conn = sqlite3.connect(str(DB))
    cursor = conn.cursor()

    # 获取项目配置
    cursor.execute("SELECT id, label_config FROM project WHERE id=1")
    project_id, label_config = cursor.fetchone()

    # 获取所有 tasks
    cursor.execute("SELECT id, data FROM task ORDER BY id")
    tasks = cursor.fetchall()
    print(f"项目: 微信聊天记录 (id={project_id})")
    print(f"Tasks: {len(tasks)}")

    total_labels = 0
    updated = 0
    for task_id, data_str in tasks:
        data = json.loads(data_str)
        # 从图片路径提取 UID
        img_filename = data["image"].split("/")[-1]
        # UID 格式: train_500x1088_1080x2340_Screenshot_...（去掉 UUID 前缀）
        uid = img_filename.split("-", 1)[-1] if "-" in img_filename else img_filename
        # 去掉扩展名
        uid = Path(uid).stem
        # 去掉 train_ 前缀
        uid = uid.removeprefix("train_")

        label_path = LABEL_DIR / f"{uid}.txt"
        # 也试带 train_ 前缀
        if not label_path.exists():
            label_path = LABEL_DIR / f"train_{uid}.txt"

        if not label_path.exists():
            continue

        # 获取图片尺寸（从 screen_coords 或固定值）
        # 用 YOLO 标签无法直接获取原图尺寸，需要从 screen_coords.json 获取
        # 这里用 images 目录的实际图片
        img_path = Path("dataset/images/train") / f"{img_filename}"
        if not img_path.exists():
            img_path = Path("dataset/images/train") / f"train_{uid}.png"
        if not img_path.exists():
            continue

        import cv2
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]

        annotations = yolo_to_ls_annotations(label_path, img_w, img_h)
        if not annotations:
            continue

        total_labels += len(annotations)

        # 创建 prediction JSON — result 列直接存数组
        prediction = json.dumps(annotations)

        if dry_run:
            if updated < 3:
                print(f"  task {task_id}: {Path(img_filename).name} → {len(annotations)} 个框")
            continue

        # 插入 predictions（用 ON CONFLICT 忽略已存在的）
        try:
            cursor.execute(
                "INSERT INTO prediction (task_id, project_id, result, model_version, mislabeling, created_at, updated_at) "
                "VALUES (?, ?, ?, 'auto_label_text_v1', 0, datetime('now'), datetime('now'))",
                (task_id, project_id, prediction),
            )
            updated += 1
        except Exception as e:
            print(f"  task {task_id} error: {e}")

    if not dry_run:
        conn.commit()
        print(f"\n已导入 {updated} 个 predictions，共 {total_labels} 个框")
        print("在 LabelStudio 中刷新即可看到预标注，可直接微调")

    conn.close()


if __name__ == "__main__":
    main()
