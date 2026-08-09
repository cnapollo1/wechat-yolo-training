"""
微信聊天截图合成脚本（适配 macOS）
基于开源项目 convosage-tools 修改

自动生成带 YOLO 标注的仿真微信聊天截图
类别: 0=white_bubble(对方), 1=others(其他), 2=green_bubble(自己)

用法:
    python scripts/light_green_label_producer.py
    python scripts/dark_green_label_producer.py
"""

from PIL import Image, ImageDraw, ImageFont
import random
import os

# ─── 配置 ───
OUTPUT_DIR    = "dataset/images/train"
LABEL_DIR     = "dataset/labels/train"
NUM_IMAGES    = 500
IMAGE_SIZE    = (450, 800)
CLASSES       = {"white_bubble": 0, "others": 1, "green_bubble": 2}
TRANSFER_PROB = 0.05

# macOS 可用中文字体
FONT_PATH = "/System/Library/Fonts/STHeiti Medium.ttc"

# 背景和头像目录
BG_DIR   = "dataset/backgrounds"
AVATAR_DIR = "dataset/avatars"

os.makedirs(OUTPUT_DIR,  exist_ok=True)
os.makedirs(LABEL_DIR,   exist_ok=True)
os.makedirs(BG_DIR,      exist_ok=True)
os.makedirs(AVATAR_DIR,  exist_ok=True)

# ─── 工具 ───
def clamp(v):
    return min(max(v, 0.0), 1.0)

def random_avatar(size):
    """生成纯色圆角矩形头像（与微信实际风格一致）"""
    img = Image.new("RGBA", (size + 4, size + 4), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    color = (random.randint(60, 200), random.randint(60, 200), random.randint(60, 200))
    radius = max(2, size // 6)
    draw.rounded_rectangle([2, 2, size + 2, size + 2], radius=radius, fill=color)
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    draw.text((size//3 + 2, size//4 + 2),
              random.choice(letters),
              fill=(255, 255, 255),
              font=ImageFont.truetype(FONT_PATH, size // 2))
    return img

def save_annotation(path, annotations, img_w, img_h):
    with open(path, 'w') as f:
        lines = []
        for ann in annotations:
            parts = ann.split()
            cls = parts[0]
            coords = list(map(float, parts[1:]))
            coords = [clamp(c) for c in coords]
            lines.append(f"{cls} " + " ".join(f"{c:.6f}" for c in coords))
        f.write("\n".join(lines))

def generate_realistic_chat(idx):
    # 背景
    bg_list = [os.path.join(BG_DIR, f) for f in os.listdir(BG_DIR)
               if f.endswith(('.jpg', '.jpeg', '.png'))]
    if bg_list:
        bg = Image.open(random.choice(bg_list)).resize(IMAGE_SIZE)
    else:
        bg = Image.new("RGB", IMAGE_SIZE, (240, 240, 240))
    img = bg.copy()
    draw = ImageDraw.Draw(img)
    annotations = []

    # 顶部状态栏
    draw.rectangle([0, 0, IMAGE_SIZE[0], 40], fill=(255, 255, 255))
    draw.text((50, 10), "10:20", fill=(100, 100, 100), font=ImageFont.truetype(FONT_PATH, 16))
    draw.text((200, 10), "微信", fill=(0, 0, 0), font=ImageFont.truetype(FONT_PATH, 18))

    last_y = 50
    for _ in range(random.randint(4, 10)):
        is_self = random.choice([True, False])
        avatar_size = random.randint(40, 46)
        avatar_x = 15 if not is_self else IMAGE_SIZE[0] - 15 - avatar_size
        avatar_y = last_y

        # 头像（圆角矩形，与微信风格一致）
        av = random_avatar(avatar_size)
        img.paste(av, (avatar_x - 2, avatar_y - 2), av)

        # 转账卡片
        if random.random() < TRANSFER_PROB:
            cw, ch = random.randint(180, 220), random.randint(70, 90)
            cx = avatar_x + avatar_size + 10 if not is_self else IMAGE_SIZE[0] - avatar_size - 20 - cw
            cy = avatar_y
            cx = max(0, min(cx, IMAGE_SIZE[0] - cw))
            cy = max(45, min(cy, IMAGE_SIZE[1] - ch - 10))
            draw.rectangle([cx, cy, cx + cw, cy + ch], fill=(255, 180, 50), outline=(255, 160, 30), width=2)
            draw.text((cx + 10, cy + 20), f"微信转账 {random.randint(1,500)}",
                      fill=(0, 0, 0), font=ImageFont.truetype(FONT_PATH, 16))
            annotations.append(f"{CLASSES['others']} {clamp((cx+cw/2)/IMAGE_SIZE[0]):.6f} {clamp((cy+ch/2)/IMAGE_SIZE[1]):.6f} {clamp(cw/IMAGE_SIZE[0]):.6f} {clamp(ch/IMAGE_SIZE[1]):.6f}")
            last_y = cy + ch + random.randint(30, 50)
            continue

        # 消息文本
        texts = [
            "你好！", "在吗？", "今天天气怎么样", "收到请回复", "谢谢！",
            "哈哈哈哈哈哈", "我喜欢晴天", "我喜欢下雨天",
            "嗯，好的", "我觉得你说得对", "我也这么认为",
            "我很好，谢谢！", "嗯", "How are you doing",
            "I'm fine, thanks", "这两天有点忙",
            "晚上一起吃饭吗？", "好的，马上到",
            "你这个方案我觉得可以", "明天几点开会？",
            "文件已发，请查收", "收到，谢谢",
            "网址链接: https://example.com/share/abc123",
            "已经处理好了，你看一下",
        ]
        msg = random.choice(texts)
        font_size = random.randint(18, 22)
        font = ImageFont.truetype(FONT_PATH, font_size)
        bbox = draw.textbbox((0, 0), msg, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        pad = 18
        bw = tw + pad * 2
        bh = th + pad * 2
        bx = avatar_x + avatar_size + 12 if not is_self else IMAGE_SIZE[0] - avatar_size - 25 - bw
        by = avatar_y
        bx = max(0, min(bx, IMAGE_SIZE[0] - bw))
        by = max(45, min(by, IMAGE_SIZE[1] - bh - 10))

        # 气泡颜色
        color = (255, 255, 255) if not is_self else (156, 231, 97)
        draw.rounded_rectangle([bx, by, bx + bw, by + bh], radius=10, fill=color)

        # 气泡尾巴
        tail = [(bx, by + 14), (bx - 5, by + 20), (bx, by + 26)] if not is_self else \
               [(bx + bw, by + 14), (bx + bw + 5, by + 20), (bx + bw, by + 26)]
        draw.polygon(tail, fill=color)

        draw.text((bx + pad, by + pad), msg, fill=(0, 0, 0), font=font)

        # 标注（只标绿色气泡 = self）
        cls = CLASSES['green_bubble' if is_self else 'white_bubble']
        annotations.append(
            f"{cls} {clamp((bx+bw/2)/IMAGE_SIZE[0]):.6f} {clamp((by+bh/2)/IMAGE_SIZE[1]):.6f} "
            f"{clamp(bw/IMAGE_SIZE[0]):.6f} {clamp(bh/IMAGE_SIZE[1]):.6f}"
        )

        last_y = max(avatar_y + avatar_size, by + bh) + random.randint(30, 50)
        if last_y > IMAGE_SIZE[1] - 80:
            break

    # 保存
    img.save(os.path.join(OUTPUT_DIR, f"chat_{idx:04d}.jpg"), "JPEG")
    save_annotation(os.path.join(LABEL_DIR, f"chat_{idx:04d}.txt"), annotations,
                    IMAGE_SIZE[0], IMAGE_SIZE[1])
    return idx

# ─── 生成 ───
print(f"开始生成 {NUM_IMAGES} 张带标注的仿真聊天截图...")
for i in range(NUM_IMAGES):
    generate_realistic_chat(i)
    if (i + 1) % 100 == 0:
        print(f"  已生成 {i + 1}/{NUM_IMAGES}")
print(f"\n完成！图片: {OUTPUT_DIR}/  标注: {LABEL_DIR}/")
print(f"生成 {NUM_IMAGES} 张，请复制到 train/ 和 val/")
print(f"   cp -r {OUTPUT_DIR}/*.jpg dataset/images/val/")
print(f"   cp -r {LABEL_DIR}/*.txt dataset/labels/val/")
