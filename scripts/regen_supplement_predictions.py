#!/usr/bin/env python3
"""用 margin=0.05 重新生成增补图的预标注（边缘锚定修正）。"""
import cv2, json, sqlite3
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

BASE = Path('/Users/mac/projects/wechat-yolo-training')
DB = Path.home()/'Library/Application Support/label-studio/label_studio.sqlite3'
PROJECT_ID = 1
MARGIN = 0.05

NAMES={0:'bubble_text',1:'bubble_text_self',2:'bubble_image',3:'bubble_voice',4:'bubble_video',
 5:'bubble_quote',6:'bubble_forward',7:'card_share',8:'redpacket',9:'transfer',10:'call_record',
 11:'system_notification',12:'avatar_other',13:'name_label',14:'timestamp',15:'unread_badge',
 16:'sticker',17:'avatar_self',18:'notification_banner',19:'group_announcement',
 20:'bubble_image_self',21:'bubble_voice_self',22:'bubble_video_self',23:'bubble_quote_self',
 24:'bubble_forward_self',25:'card_share_self',26:'redpacket_self',27:'transfer_self',
 28:'call_record_self',29:'sticker_self'}
PAIRS={2:20,3:21,7:25,8:26,10:28,12:17,4:22,16:29,5:23,6:24,9:27}
SELF={v:k for k,v in PAIRS.items()}

def fix_side(cls,x1n,x2n):
    dl,dr = x1n, 1-x2n
    if abs(dl-dr) < MARGIN: return cls
    if cls in PAIRS and dr < dl: return PAIRS[cls]
    if cls in SELF  and dl < dr: return SELF[cls]
    return cls

model = YOLO(str(BASE/'runs/detect/runs/train/wechat-yolo-v8/weights/best.pt'))
conn=sqlite3.connect(str(DB)); cur=conn.cursor()
now=datetime.now().strftime('%Y-%m-%d %H:%M:%S')

# 找到导入的 32 个任务
cur.execute("SELECT id, data FROM task WHERE project_id=? AND (data LIKE '%A图-%' OR data LIKE '%B卡-%' OR data LIKE '%C散-%')", (PROJECT_ID,))
tasks=cur.fetchall()
print(f'找到 {len(tasks)} 个增补任务')

fixed_total=0; boxes_total=0
for tid, data in tasks:
    d=json.loads(data); fname=d['filename']          # A图-图片已方-01_原始名.png
    orig = fname.split('_',1)[1]                     # 原始文件名
    src = None
    for pat in ['图片已方','卡片已方']:
        p = BASE/'增补图/微信对话'/pat
        hits = list(p.glob(f'*{orig}')) if p.exists() else []
        if hits: src=hits[0]; break
    if src is None:
        hits = list((BASE/'增补图/微信对话').glob(f'*{orig}'))
        if hits: src=hits[0]
    if src is None: print(f'  [skip] 找不到原图 {orig}'); continue

    img=cv2.imread(str(src)); H,W=img.shape[:2]
    result=[]
    for b in model(img,conf=0.25,verbose=False)[0].boxes:
        c=int(b.cls[0]); x1,y1,x2,y2=b.xyxy[0].tolist()
        n=fix_side(c,x1/W,x2/W)
        if n!=c: fixed_total+=1
        boxes_total+=1
        result.append({'type':'rectanglelabels','from_name':'label','to_name':'image',
            'value':{'x':x1/W*100,'y':y1/H*100,'width':(x2-x1)/W*100,'height':(y2-y1)/H*100,
                     'rotation':0,'rectanglelabels':[NAMES[n]]}})
    cur.execute("UPDATE prediction SET result=?, updated_at=?, model_version=? WHERE task_id=?",
                (json.dumps(result), now, f'yolo_v8+edge{MARGIN}', tid))
conn.commit(); conn.close()
print(f'重生成完成: {len(tasks)} 张, {boxes_total} 个框, {fixed_total} 个修正 ({fixed_total/boxes_total*100:.1f}%)')
