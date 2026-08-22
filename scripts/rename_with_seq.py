#!/usr/bin/env python3
"""
训练图片加序号前缀（方案A）

当前格式: train_500x1088_1080x2340_Screenshot_20260714_193338_212.png
改后格式: 00001_train_500x1088_1080x2340_Screenshot_20260714_193338_212.png

同时同步修改:
  - 标签文件 (labels/train/ 和 labels/val/)
  - screen_coords.json 的键名
  - LabelStudio 数据库 task.data 中的文件名

用法:
    python scripts/rename_with_seq.py --dry-run   # 预览改动
    python scripts/rename_with_seq.py              # 执行
"""
import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

DB_PATH = Path.home() / "Library/Application Support/label-studio/label_studio.sqlite3"


def get_sorted_files(img_dir: Path) -> list[Path]:
    """获取目录下所有 png 文件，按文件名排序。"""
    files = sorted(img_dir.glob("*.png"))
    return files


def rename_pair(img_path: Path, seq: int, label_dir: Path) -> tuple[str, str]:
    """
    返回 (旧stem, 新stem)，不含扩展名。
    旧: train_500x1088_1080x2340_Screenshot_20260714_193338_212
    新: 00001_train_500x1088_1080x2340_Screenshot_20260714_193338_212
    """
    old_stem = img_path.stem
    new_stem = f"{seq:05d}_{old_stem}"
    return old_stem, new_stem


def update_screen_coords(mapping_path: Path, old_to_new: dict[str, str]):
    """更新 screen_coords.json 的键名。"""
    if not mapping_path.exists():
        return
    data = json.loads(mapping_path.read_text(encoding="utf-8"))
    new_data = {}
    updated = 0
    for key, value in data.items():
        if key in old_to_new:
            new_data[old_to_new[key]] = value
            updated += 1
        else:
            new_data[key] = value
    mapping_path.write_text(json.dumps(new_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  screen_coords.json: 更新 {updated} 条键名")


def update_labelstudio(db_path: Path, old_to_new: dict[str, str]):
    """更新 LabelStudio 数据库中 task.data 的文件名。"""
    if not db_path.exists():
        print(f"  LabelStudio 数据库不存在: {db_path}")
        return
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    updated = 0
    cursor.execute("SELECT id, data FROM task")
    for task_id, data_str in cursor.fetchall():
        data = json.loads(data_str)
        img_path = data.get("image", "")
        # /data/upload/1/UUID-old_stem.png → /data/upload/1/UUID-new_stem.png
        for old_stem, new_stem in old_to_new.items():
            if old_stem in img_path:
                new_data_str = data_str.replace(old_stem, new_stem)
                cursor.execute("UPDATE task SET data=? WHERE id=?", (new_data_str, task_id))
                updated += 1
                break
    conn.commit()
    conn.close()
    print(f"  LabelStudio task.data: 更新 {updated} 条")


def main():
    parser = argparse.ArgumentParser(description="训练图片加序号前缀")
    parser.add_argument("--dry-run", action="store_true", help="仅预览，不执行")
    args = parser.parse_args()

    project = Path("/Users/mac/projects/wechat-yolo-training")
    train_img_dir = project / "dataset" / "images" / "train"
    val_img_dir = project / "dataset" / "images" / "val"
    train_label_dir = project / "dataset" / "labels" / "train"
    val_label_dir = project / "dataset" / "labels" / "val"
    screen_coords = project / "dataset" / "screen_coords.json"

    # 收集所有要重命名的文件对
    all_renames = []  # [(img_path, old_stem, new_stem)]

    # 训练集
    train_files = get_sorted_files(train_img_dir)
    for i, f in enumerate(train_files, 1):
        old, new = rename_pair(f, i, train_label_dir)
        all_renames.append((f, old, new))

    # 验证集
    val_files = get_sorted_files(val_img_dir)
    for i, f in enumerate(val_files, len(train_files) + 1):
        old, new = rename_pair(f, i, val_label_dir)
        all_renames.append((f, old, new))

    print(f"共 {len(all_renames)} 对文件要重命名")
    print(f"  训练集: {len(train_files)} 张")
    print(f"  验证集: {len(val_files)} 张")
    print()

    # 显示前5个和后3个示例
    print("示例（前5个）:")
    for _, old, new in all_renames[:5]:
        print(f"  {old}.png → {new}.png")
    if len(all_renames) > 8:
        print("  ...")
    for _, old, new in all_renames[-3:]:
        print(f"  {old}.png → {new}.png")

    if args.dry_run:
        print("\n[dry-run] 未执行任何修改")
        return

    # 执行重命名
    renamed_count = 0
    for img_path, old_stem, new_stem in all_renames:
        # 重命名图片
        new_img = img_path.parent / f"{new_stem}.png"
        img_path.rename(new_img)

        # 重命名标签文件：images/train → labels/train（或 images/val → labels/val）
        # img_path: dataset/images/train/xxx.png → labels/train/xxx.txt
        label_subdir = img_path.parent.parent.parent / "labels" / img_path.parent.name
        old_label = label_subdir / f"{old_stem}.txt"
        new_label = label_subdir / f"{new_stem}.txt"
        if old_label.exists():
            old_label.rename(new_label)

        renamed_count += 1

    print(f"\n已重命名 {renamed_count} 对文件")

    # 更新 screen_coords.json
    old_to_new = {old: new for _, old, new in all_renames}
    print("\n更新关联文件:")
    update_screen_coords(screen_coords, old_to_new)

    # 更新 LabelStudio 数据库
    if DB_PATH.exists():
        update_labelstudio(DB_PATH, old_to_new)

    print("\n完成！")


if __name__ == "__main__":
    main()
