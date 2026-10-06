#!/usr/bin/env python3
"""
把聊天列表 YOLO 预标注同步到 LabelStudio 项目「微信聊天(列表)」(id=3)。

流程:
  1. 把 chatlist/raw/ 图片上传到 LabelStudio（拷贝到 media upload 目录 + 建 task）
  2. 把 prelabel_labels/ 的 YOLO 标签转成 predictions 写入 DB
  3. 用户在 LabelStudio 中修正后用 export_from_labelstudio 导回

用法:
    python scripts/sync_chatlist_to_labelstudio.py --dry-run   # 预览
    python scripts/sync_chatlist_to_labelstudio.py             # 执行
    python scripts/sync_chatlist_to_labelstudio.py --skip-upload  # 只同步标签
"""
import argparse
import json
import shutil
import sqlite3
import sys
import uuid
from pathlib import Path

import cv2

DB = Path.home() / "Library/Application Support/label-studio/label_studio.sqlite3"
PROJECT_ID = 3
RAW_DIR = Path(__file__).parent.parent / "chatlist" / "raw"
LABEL_DIR = Path(__file__).parent.parent / "chatlist" / "prelabel_labels"

CLASS_NAMES = {
    0: "avatar", 1: "avatar_group", 2: "red_dot", 3: "unread_count",
    4: "nickname", 5: "wx_work_icon", 6: "last_message", 7: "time_label",
    8: "pinned_icon", 9: "mute_icon", 10: "title_wechat",
    11: "search_icon", 12: "add_icon", 13: "search_bar",
    14: "wechat_logged_in", 15: "bottom_nav",
}


def yolo_to_ls_result(label_path: Path, img_w: int, img_h: int) -> list[dict]:
    """YOLO txt → LabelStudio rectanglelabels results。"""
    results = []
    if not label_path.exists():
        return results
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, w, h = map(float, parts[1:])
        results.append({
            "id": uuid.uuid4().hex[:16],
            "type": "rectanglelabels",
            "from_name": "label",
            "to_name": "image",
            "original_width": img_w,
            "original_height": img_h,
            "image_rotation": 0,
            "value": {
                "rotation": 0,
                "x": round((cx - w / 2) * 100, 2),
                "y": round((cy - h / 2) * 100, 2),
                "width": round(w * 100, 2),
                "height": round(h * 100, 2),
                "rectanglelabels": [CLASS_NAMES.get(cls_id, f"class_{cls_id}")],
            },
            "score": 0.9,
        })
    return results


def upload_images(conn, dry_run: bool) -> dict:
    """上传 raw/ 图片到 LabelStudio: 拷贝文件 + 创建 task。返回 filename→task_id。"""
    cursor = conn.cursor()
    # 找 LS 的 media upload 目录
    data_dir = None
    for cand in [
        Path.home() / "Library/Application Support/label-studio/media/upload",
    ]:
        if cand.is_dir():
            data_dir = cand
            break
    if data_dir is None:
        print(f"[WARN] 找不到 LS media 目录，跳过文件拷贝（task 用绝对路径引用）")
        data_dir = None

    # 已有 task 的文件名集合
    cursor.execute("SELECT id, data FROM task WHERE project_id=?", (PROJECT_ID,))
    existing = {}
    for tid, data_str in cursor.fetchall():
        try:
            img_path = json.loads(data_str).get("image", "")
            existing[Path(img_path).name] = tid
        except Exception:
            continue

    mapping = {}
    created = 0
    for img_path in sorted(RAW_DIR.glob("*.png")):
        name = img_path.name
        if name in existing:
            mapping[name] = existing[name]
            continue
        if dry_run:
            print(f"  [dry] 将创建 task: {name}")
            mapping[name] = -1
            continue

        # 拷贝到 LS media（项目子目录），命名: {uuid8}-{原名}.png
        import time
        import uuid as uuid_mod
        if data_dir:
            proj_dir = data_dir / f"{PROJECT_ID}"
            proj_dir.mkdir(exist_ok=True)
            new_name = f"{uuid_mod.uuid4().hex[:8]}-{name}"
            dst = proj_dir / new_name
            if not dst.exists():
                shutil.copy2(img_path, dst)
            ls_url = f"/data/upload/{PROJECT_ID}/{new_name}"
            fu_file = f"upload/{PROJECT_ID}/{new_name}"
        else:
            ls_url = f"file://{img_path}"
            fu_file = str(img_path)

        data_json = json.dumps({"image": ls_url, "filename": name})
        created_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        # 先建 file_upload 记录
        cursor.execute(
            "INSERT INTO data_import_fileupload (project_id, user_id, file) "
            " VALUES (?, 1, ?)",
            (PROJECT_ID, fu_file),
        )
        fu_id = cursor.lastrowid
        cursor.execute(
            "INSERT INTO task (project_id, data, is_labeled, created_at, updated_at, "
            " file_upload_id, overlap, inner_id, total_annotations, "
            " cancelled_annotations, total_predictions, comment_count, "
            " unresolved_comment_count) "
            " VALUES (?, ?, 0, ?, ?, ?, 1, "
            " (SELECT COALESCE(MAX(inner_id),0)+1 FROM task WHERE project_id=?), "
            " 0, 0, 0, 0, 0)",
            (PROJECT_ID, data_json, created_at, created_at, fu_id, PROJECT_ID),
        )
        tid = cursor.lastrowid
        mapping[name] = tid
        created += 1
    return mapping, created


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-upload", action="store_true", help="只同步标签，不上传图片")
    args = ap.parse_args()

    if not DB.exists():
        print(f"[ERROR] LS DB 不存在: {DB}")
        sys.exit(1)

    conn = sqlite3.connect(str(DB))
    cursor = conn.cursor()
    cursor.execute("SELECT title, label_config FROM project WHERE id=?", (PROJECT_ID,))
    row = cursor.fetchone()
    if not row:
        print(f"[ERROR] 项目 {PROJECT_ID} 不存在")
        sys.exit(1)
    title, label_config = row
    print(f"项目: {title} (id={PROJECT_ID})")

    # 校验 label_config 含所有类别名
    missing = [n for n in CLASS_NAMES.values() if n not in (label_config or "")]
    if missing:
        print(f"[WARN] label_config 缺少类别: {missing}")
        print("       请先在 LS 项目 Settings → Labeling Interface 更新标签配置")

    if not args.skip_upload:
        mapping, created = upload_images(conn, args.dry_run)
        print(f"图片: 已存在 {len(mapping)-created}, 新建 {created}")
    else:
        cursor.execute("SELECT id, data FROM task WHERE project_id=?", (PROJECT_ID,))
        mapping = {}
        for tid, data_str in cursor.fetchall():
            try:
                d = json.loads(data_str)
                # filename 字段是原始带序号文件名（与 prelabel_labels txt 同名）
                name = d.get("filename") or Path(d["image"]).name
                mapping[name] = tid
            except Exception:
                continue
        print(f"图片: 使用已有 {len(mapping)} 个 task")

    # 同步 predictions
    total_boxes = 0
    synced = 0
    for name, tid in mapping.items():
        if tid < 0:
            continue
        label_path = LABEL_DIR / f"{Path(name).stem}.txt"
        img_path = RAW_DIR / name
        if not label_path.exists() or not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        results = yolo_to_ls_result(label_path, img_w, img_h)
        if not results:
            continue
        total_boxes += len(results)
        if args.dry_run:
            if synced < 3:
                print(f"  [dry] task {tid} ({name}): {len(results)} 个框")
            synced += 1
            continue
        # 覆盖式: 删旧 prediction 再插
        cursor.execute(
            "DELETE FROM prediction WHERE task_id=? AND model_version='chatlist_prelabel_v1'",
            (tid,),
        )
        cursor.execute(
            "INSERT INTO prediction (task_id, project_id, result, model_version, "
            " mislabeling, created_at, updated_at) VALUES (?, ?, ?, "
            " 'chatlist_prelabel_v1', 0, datetime('now'), datetime('now'))",
            (tid, PROJECT_ID, json.dumps(results)),
        )
        synced += 1

    if not args.dry_run:
        conn.commit()
    conn.close()

    print(f"\n完成{'（dry-run）' if args.dry_run else ''}:")
    print(f"  同步 task: {synced}")
    print(f"  预标注框:  {total_boxes}")
    if not args.dry_run:
        print("\n在 LabelStudio 打开「微信聊天(列表)」项目即可看到预标注")


if __name__ == "__main__":
    main()
