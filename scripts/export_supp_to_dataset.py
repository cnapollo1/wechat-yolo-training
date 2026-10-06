#!/usr/bin/env python3
"""把已标注的增补图导出为 YOLO 标签，并把裁剪图加入训练集。"""
import json, shutil, sqlite3, urllib.parse
from pathlib import Path

BASE=Path('/Users/mac/projects/wechat-yolo-training')
DB=Path.home()/'Library/Application Support/label-studio/label_studio.sqlite3'
UPLOAD=Path.home()/'Library/Application Support/label-studio/media/upload/1'
IMG_DIR=BASE/'dataset/images/train'
LBL_DIR=BASE/'dataset/labels/train'
TAGS=('A图-','B卡-','C散-')

CLASS={'bubble_text':0,'bubble_text_self':1,'bubble_image':2,'bubble_voice':3,'bubble_video':4,
 'bubble_quote':5,'bubble_forward':6,'card_share':7,'redpacket':8,'transfer':9,'call_record':10,
 'system_notification':11,'avatar_other':12,'name_label':13,'timestamp':14,'unread_badge':15,
 'sticker':16,'avatar_self':17,'notification_banner':18,'group_announcement':19,
 'bubble_image_self':20,'bubble_voice_self':21,'bubble_video_self':22,'bubble_quote_self':23,
 'bubble_forward_self':24,'card_share_self':25,'redpacket_self':26,'transfer_self':27,
 'call_record_self':28,'sticker_self':29}

conn=sqlite3.connect(str(DB)); cur=conn.cursor()

# 收集已标注的增补任务
q="""SELECT t.id, t.data, tc.result FROM task t JOIN task_completion tc ON tc.task_id=t.id
     WHERE t.project_id=1 AND (t.data LIKE '%A图-%' OR t.data LIKE '%B卡-%' OR t.data LIKE '%C散-%')"""
cur.execute(q)
rows=cur.fetchall()
print(f"已标注的增补任务: {len(rows)}\n")

import collections
cnt=collections.Counter(); imgs=0; boxes_total=0

for tid, tdata, rresult in rows:
    fname=json.loads(tdata)['filename']           # A图-图片已方-01_原名.png
    orig = fname.split('_',1)[1]                  # 原名.png
    newname = 'train_' + orig                     # 套用训练集命名
    src = UPLOAD/json.loads(tdata)['image'].split('/')[-1]   # 已裁剪的图

    dst_img = IMG_DIR/newname
    shutil.copy2(src, dst_img)                    # 加入训练集
    imgs+=1

    # 标注 → YOLO
    lines=[]
    for it in json.loads(rresult):
        if it.get('type')!='rectanglelabels': continue
        v=it['value']; lb=v.get('rectanglelabels',[])
        if not lb: continue
        if lb[0] not in CLASS:
            print(f"  [WARN] 未知标签 {lb[0]}"); continue
        cid=CLASS[lb[0]]
        x=v['x']/100; y=v['y']/100; w=v['width']/100; h=v['height']/100
        cx=x+w/2; cy=y+h/2
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        cnt[lb[0]]+=1; boxes_total+=1

    # 追加/写入标签（去重防重复执行）
    p=LBL_DIR/(Path(newname).stem+'.txt')
    existing = p.read_text().splitlines() if p.exists() else []
    added=[l for l in lines if not any(
        int(l.split()[0])==int(e.split()[0]) and
        abs(float(l.split()[1])-float(e.split()[1]))<0.01 and
        abs(float(l.split()[2])-float(e.split()[2]))<0.01 for e in existing)]
    if added:
        with open(p,'a') as f: f.write('\n'.join(added)+'\n')

print(f"✓ 导入 {imgs} 张图片, {boxes_total} 个标注框 → dataset/")
print()
for k,v in sorted(cnt.items(), key=lambda x:-x[1]):
    print(f"   {k:26s} {v:4d}")
conn.close()
