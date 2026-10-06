#!/usr/bin/env python3
"""重新导入增补图：先按训练集参数裁剪，再导入 + 生成预标注。"""
import cv2, json, shutil, sqlite3, uuid
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

BASE=Path('/Users/mac/projects/wechat-yolo-training')
DB=Path.home()/'Library/Application Support/label-studio/label_studio.sqlite3'
UPLOAD=Path.home()/'Library/Application Support/label-studio/media/upload/1'
PROJECT_ID=1
CL,CT,CR,CB = 12,192,965,2011          # ★ 训练集裁剪参数

NAMES={0:'bubble_text',1:'bubble_text_self',2:'bubble_image',3:'bubble_voice',4:'bubble_video',
 5:'bubble_quote',6:'bubble_forward',7:'card_share',8:'redpacket',9:'transfer',10:'call_record',
 11:'system_notification',12:'avatar_other',13:'name_label',14:'timestamp',15:'unread_badge',
 16:'sticker',17:'avatar_self',18:'notification_banner',19:'group_announcement',
 20:'bubble_image_self',21:'bubble_voice_self',22:'bubble_video_self',23:'bubble_quote_self',
 24:'bubble_forward_self',25:'card_share_self',26:'redpacket_self',27:'transfer_self',
 28:'call_record_self',29:'sticker_self'}
PAIRS={2:20,3:21,7:25,8:26,10:28,12:17,4:22,16:29,5:23,6:24,9:27}
SELF={v:k for k,v in PAIRS.items()}
MARGIN=0.05
def fix_side(c,x1n,x2n):
    dl,dr=x1n,1-x2n
    if abs(dl-dr)<MARGIN: return c
    if c in PAIRS and dr<dl: return PAIRS[c]
    if c in SELF  and dl<dr: return SELF[c]
    return c

conn=sqlite3.connect(str(DB)); cur=conn.cursor()

# 1. 清理旧任务
cur.execute("""SELECT id, file_upload_id, data FROM task WHERE project_id=1
   AND (data LIKE '%A图-%' OR data LIKE '%B卡-%' OR data LIKE '%C散-%')""")
old=cur.fetchall()
print(f"清理旧任务 {len(old)} 个")
for tid, fuid, data in old:
    cur.execute("DELETE FROM prediction WHERE task_id=?", (tid,))
    if fuid: cur.execute("DELETE FROM data_import_fileupload WHERE id=?", (fuid,))
    f=UPLOAD/json.loads(data)['image'].split('/')[-1]
    if f.exists(): f.unlink()
cur.execute("""DELETE FROM task WHERE project_id=1
   AND (data LIKE '%A图-%' OR data LIKE '%B卡-%' OR data LIKE '%C散-%')""")
conn.commit()

# 2. 裁剪 + 导入
model=YOLO(str(BASE/'runs/detect/runs/train/wechat-yolo-v10-flip0-clean/weights/best.pt'))
cur.execute("SELECT COALESCE(MAX(inner_id),0) FROM task WHERE project_id=?", (PROJECT_ID,))
inner=cur.fetchone()[0]
cur.execute("SELECT COALESCE(MAX(id),0) FROM data_import_fileupload")
fid=cur.fetchone()[0]
now=datetime.now().strftime('%Y-%m-%d %H:%M:%S')

SRC=[('图片已方',BASE/'增补图/微信对话/图片已方','A图'),
     ('卡片已方',BASE/'增补图/微信对话/卡片已方','B卡'),
     ('散图',BASE/'增补图/微信对话','C散')]

added=boxes=fixed=0
for label,folder,tag in SRC:
    files=sorted(folder.glob('*.png'))
    if tag=='C散': files=sorted(folder.glob('*.png'))   # 只取根目录
    for i,f in enumerate(files,1):
        im=cv2.imread(str(f))
        if im is None: continue
        crop=im[CT:CB, CL:CR]                      # ★ 裁剪
        newname=f'{tag}-{label}-{i:02d}_{f.name}'
        uid=uuid.uuid4().hex[:8]
        dst=UPLOAD/f'{uid}-{newname}'
        cv2.imwrite(str(dst), crop)

        H,W=crop.shape[:2]
        res=[]
        for b in model(crop,conf=0.25,verbose=False)[0].boxes:
            c=int(b.cls[0]); x1,y1,x2,y2=b.xyxy[0].tolist()
            n=fix_side(c,x1/W,x2/W)
            if n!=c: fixed+=1
            boxes+=1
            res.append({'type':'rectanglelabels','from_name':'label','to_name':'image',
              'value':{'x':x1/W*100,'y':y1/H*100,'width':(x2-x1)/W*100,'height':(y2-y1)/H*100,
                       'rotation':0,'rectanglelabels':[NAMES[n]]}})

        inner+=1; fid+=1
        data=json.dumps({'image':f'/data/upload/1/{uid}-{newname}','filename':newname},ensure_ascii=False)
        cur.execute("""INSERT INTO task (id,data,created_at,updated_at,is_labeled,project_id,meta,
            overlap,inner_id,total_annotations,cancelled_annotations,total_predictions,comment_count,
            unresolved_comment_count,allow_skip,file_upload_id)
            VALUES (?,?,?,?,0,?,?,1,?,0,0,1,0,0,1,?)""",
            (inner,data,now,now,PROJECT_ID,'{}',inner,fid))
        cur.execute("INSERT INTO data_import_fileupload (id,project_id,user_id,file) VALUES (?,?,?,?)",
                    (fid,1,1,f'upload/1/{uid}-{newname}'))
        cur.execute("""INSERT INTO prediction (result,score,model_version,created_at,updated_at,
            task_id,mislabeling,project_id) VALUES (?,?,?,?,?,?,0,?)""",
            (json.dumps(res),1.0,'v10+edge0.05',now,now,inner,PROJECT_ID))
        added+=1
    print(f'  {label}: {len(files)} 张 (已裁剪 {CR-CL}x{CB-CT})')

conn.commit(); conn.close()
print(f'\n✓ 导入 {added} 张, {boxes} 个预标注框, {fixed} 个经边缘修正')
