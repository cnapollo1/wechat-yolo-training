#!/usr/bin/env python3
"""把增补图导入 Label Studio 项目1，并用「YOLO + 边缘锚定修正」生成预标注。"""
import cv2, json, shutil, sqlite3, uuid
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

BASE = Path('/Users/mac/projects/wechat-yolo-training')
DB = Path.home()/'Library/Application Support/label-studio/label_studio.sqlite3'
UPLOAD = Path.home()/'Library/Application Support/label-studio/media/upload/1'
PROJECT_ID = 1

NAMES={0:'bubble_text',1:'bubble_text_self',2:'bubble_image',3:'bubble_voice',4:'bubble_video',
 5:'bubble_quote',6:'bubble_forward',7:'card_share',8:'redpacket',9:'transfer',10:'call_record',
 11:'system_notification',12:'avatar_other',13:'name_label',14:'timestamp',15:'unread_badge',
 16:'sticker',17:'avatar_self',18:'notification_banner',19:'group_announcement',
 20:'bubble_image_self',21:'bubble_voice_self',22:'bubble_video_self',23:'bubble_quote_self',
 24:'bubble_forward_self',25:'card_share_self',26:'redpacket_self',27:'transfer_self',
 28:'call_record_self',29:'sticker_self'}

PAIRS={2:20,3:21,7:25,8:26,10:28,12:17,4:22,16:29,5:23,6:24,9:27}
SELF={v:k for k,v in PAIRS.items()}

def fix_side(cls, x1n, x2n):
    """边缘锚定修正：比较左右边缘各自离屏幕边的距离"""
    dl, dr = x1n, 1-x2n
    if abs(dl-dr) < 0.10: return cls
    if cls in PAIRS and dr < dl: return PAIRS[cls]
    if cls in SELF  and dl < dr: return SELF[cls]
    return cls

SOURCES = [
    ('图片已方', BASE/'增补图/微信对话/图片已方', 'A图'),
    ('卡片已方', BASE/'增补图/微信对话/卡片已方', 'B卡'),
]
loose = sorted((BASE/'增补图/微信对话').glob('*.png'))
SOURCES.append(('散图', None, 'C散'))

model = YOLO(str(BASE/'runs/detect/runs/train/wechat-yolo-v8/weights/best.pt'))
conn = sqlite3.connect(str(DB)); cur = conn.cursor()
cur.execute("SELECT COALESCE(MAX(inner_id),0) FROM task WHERE project_id=?", (PROJECT_ID,))
inner = cur.fetchone()[0]
now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

added = 0; total_boxes = 0; corrected = 0
for label, folder, tag in SOURCES:
    files = sorted(folder.glob('*.png')) if folder else loose
    for i, f in enumerate(files, 1):
        newname = f'{tag}-{label}-{i:02d}_{f.name}'
        uid = uuid.uuid4().hex[:8]
        dst = UPLOAD / f'{uid}-{newname}'
        shutil.copy2(f, dst)

        # 模型推理 + 修正
        img = cv2.imread(str(f)); H, W = img.shape[:2]
        boxes = []
        for b in model(img, conf=0.25, verbose=False)[0].boxes:
            c = int(b.cls[0]); cf = float(b.conf[0])
            x1,y1,x2,y2 = b.xyxy[0].tolist()
            n = fix_side(c, x1/W, x2/W)
            if n != c: corrected += 1
            boxes.append((n, cf, x1, y1, x2, y2))
        total_boxes += len(boxes)

        inner += 1
        data = json.dumps({'image': f'/data/upload/1/{uid}-{newname}', 'filename': newname}, ensure_ascii=False)
        cur.execute("""INSERT INTO task (id,data,created_at,updated_at,is_labeled,project_id,meta,overlap,
            inner_id,total_annotations,cancelled_annotations,total_predictions,comment_count,
            unresolved_comment_count,allow_skip) VALUES (?,?,?,?,0,?,?,1,?,0,0,1,0,0,1)""",
            (inner, data, now, now, PROJECT_ID, '{}', inner))
        tid = inner

        result = [{'type':'rectanglelabels','from_name':'label','to_name':'image',
                   'value':{'x':x1/W*100,'y':y1/H*100,'width':(x2-x1)/W*100,'height':(y2-y1)/H*100,
                            'rotation':0,'rectanglelabels':[NAMES[n]]}} for n,cf,x1,y1,x2,y2 in boxes]
        cur.execute("""INSERT INTO prediction (result,score,model_version,created_at,updated_at,
            task_id,mislabeling,project_id) VALUES (?,?,?,?,?,?,0,?)""",
            (json.dumps(result), 1.0, 'yolo_v8+edge_fix', now, now, tid, PROJECT_ID))
        added += 1
    print(f'  {label}: {len(files)} 张')

conn.commit(); conn.close()
print(f'\n导入 {added} 张，预标注 {total_boxes} 个框（其中 {corrected} 个经边缘锚定修正）')
