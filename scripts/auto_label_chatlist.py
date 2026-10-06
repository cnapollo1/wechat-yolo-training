#!/usr/bin/env python3
"""
聊天列表自动预标注：行扫描头像 + OCR 对齐 + 红色角标检测。

流水线:
  1. 行扫描检测头像: 左侧固定 x 列、近方形头像色块（轮廓检测，不依赖 SAM）
  2. RapidOCR 全图 OCR → 按 avatar 行 + 位置分类:
       nickname(1) / last_message(2) / time_label(3)
  3. HSV 红色掩码 → 头像右上角未读角标 unread_count(4)
  4. pinned_icon / mute_icon / search_bar / wechat_logged_in 需人工标注

输出:
  --label-dir  YOLO 标签 txt
  --vis-dir    可视化图片（画框 + 类别名）

用法:
    python scripts/auto_label_chatlist.py                       # chatlist/raw 全部
    python scripts/auto_label_chatlist.py -n 3                  # 只跑3张看效果
    python scripts/auto_label_chatlist.py --dry-run             # 不写文件
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR
from tqdm import tqdm

PROJECT = Path(__file__).parent.parent

# ── 类别常量（chatlist/chatlist.yaml 17类） ─────────────
CLASS_AVATAR = 0
CLASS_AVATAR_GROUP = 1
CLASS_RED_DOT = 2
CLASS_UNREAD_COUNT = 3
CLASS_NICKNAME = 4
CLASS_WX_WORK_ICON = 5
CLASS_LAST_MESSAGE = 6
CLASS_TIME_LABEL = 7
CLASS_PINNED_ICON = 8
CLASS_MUTE_ICON = 9
CLASS_TITLE_WECHAT = 10
CLASS_SEARCH_ICON = 11
CLASS_ADD_ICON = 12
CLASS_SEARCH_BAR = 13
CLASS_WECHAT_LOGGED_IN = 14
CLASS_BOTTOM_NAV = 15
CLASS_COLLAPSE_PINNED = 16

CLASS_NAMES = {
    CLASS_AVATAR: "avatar",
    CLASS_AVATAR_GROUP: "avatar_grp",
    CLASS_RED_DOT: "red_dot",
    CLASS_UNREAD_COUNT: "unread",
    CLASS_NICKNAME: "nickname",
    CLASS_WX_WORK_ICON: "wxwork",
    CLASS_LAST_MESSAGE: "last_msg",
    CLASS_TIME_LABEL: "time",
    CLASS_PINNED_ICON: "pinned",
    CLASS_MUTE_ICON: "mute",
    CLASS_TITLE_WECHAT: "title",
    CLASS_SEARCH_ICON: "search",
    CLASS_ADD_ICON: "add",
    CLASS_SEARCH_BAR: "search_bar",
    CLASS_WECHAT_LOGGED_IN: "logged_in",
    CLASS_BOTTOM_NAV: "bottom_nav",
    CLASS_COLLAPSE_PINNED: "collapse",
}

# 可视化配色 (BGR)
COLORS = {
    CLASS_AVATAR: (0, 200, 255),      # 橙黄
    CLASS_AVATAR_GROUP: (0, 120, 255), # 深橙
    CLASS_RED_DOT: (0, 0, 255),       # 红
    CLASS_UNREAD_COUNT: (0, 50, 255), # 红偏橙
    CLASS_NICKNAME: (255, 150, 0),    # 蓝橙
    CLASS_WX_WORK_ICON: (255, 0, 200),# 品红
    CLASS_LAST_MESSAGE: (0, 180, 0),  # 绿
    CLASS_TIME_LABEL: (200, 0, 200),  # 紫
    CLASS_MUTE_ICON: (180, 180, 180), # 灰
    CLASS_TITLE_WECHAT: (255, 255, 0),# 青
    CLASS_SEARCH_ICON: (0, 255, 0),   # 黄绿
    CLASS_ADD_ICON: (0, 255, 255),    # 黄
    CLASS_BOTTOM_NAV: (100, 100, 200),# 红棕
    CLASS_COLLAPSE_PINNED: (90, 90, 0),# 深蓝灰
}


# ── 行扫描头像检测 ───────────────────────────────────────
def detect_avatars_rowscan(img: np.ndarray) -> list[dict]:
    """
    行扫描检测头像: 头像在左侧固定列、近方形、垂直等间距。
    用连通域找到候选色块，再按列聚类筛选出头像列。
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 头像区域与背景之间有分隔，用边缘梯度找头像块的上下边界
    # 简化: 对左侧 8%-22% 宽度区域按行求方差，头像行方差大、间隔行方差小
    x1 = int(w * 0.03)
    x2 = int(w * 0.24)
    strip = gray[:, x1:x2]
    row_var = strip.std(axis=1)

    # 平滑
    k = max(3, h // 300)
    kernel = np.ones(k) / k
    row_var_s = np.convolve(row_var, kernel, mode="same")

    # 阈值: 变化大的行是头像内容行
    thr = row_var_s.mean() * 0.8
    active = row_var_s > thr

    # 提取连续 active 段（合并间隔 < 1% 屏高的小断口）
    segments = []
    start = None
    gap = 0
    min_h = int(h * 0.015)
    for y, a in enumerate(active):
        if a:
            if start is None:
                start = y
            gap = 0
        elif start is not None:
            gap += 1
            if gap > int(h * 0.01):  # 断口超过 1% 才算段结束
                if y - gap - start + 1 >= min_h:
                    segments.append((start, y - gap + 1))
                start = None
    if start is not None and h - start >= min_h:
        segments.append((start, h))

    # 过滤: 头像高度应在 2.5%-15% 屏高，且近方形；排除顶部标题栏和底部导航栏
    avatars = []
    av_x2 = int(w * 0.25)  # 头像列搜索只到屏幕左 25%
    top_limit = int(h * 0.085)   # 标题栏下缘
    bottom_limit = int(h * 0.87)  # 底部导航栏上缘
    for (sy, ey) in segments:
        bh = ey - sy
        if not (0.025 * h <= bh <= 0.15 * h):
            continue
        if sy < top_limit or ey > bottom_limit:
            continue
        # 在段内找头像的左右边界: 按列方差（只搜左侧区域）
        col_strip = gray[sy:ey, :av_x2]
        col_var = col_strip.std(axis=0)
        col_active = col_var > col_var.mean() * 0.5
        if not col_active.any():
            continue
        # 从第一个 active 列开始取第一段连续块（gap>=6 列即截断）
        # —— 避免"最长块"误把昵称文字并进来
        started = None
        end = None
        gap = 0
        for x, a in enumerate(col_active):
            if not a:
                if started is not None:
                    gap += 1
                    if gap >= 6:
                        end = x - gap + 1
                        break
            else:
                if started is None:
                    started = x
                gap = 0
                end = x
        if started is None or end is None:
            continue
        bx1, bx2 = started, end + 1
        bw = bx2 - bx1
        # 窄条(<0.55): 列截断失败（如折叠置顶的白边头像），用行高重推方形宽度
        if bw < 0.55 * bh:
            bw = int(bh * 0.95)
            bx2 = bx1 + bw
        # 宽条(>1.3): 行段被部分切断（bh 低估），用 bw 反推方形高度
        elif bw > 1.3 * bh:
            if bw > 2.0 * bh:
                continue  # 太宽是昵称并入，丢弃
            new_bh = int(bw / 0.95)
            cy = (sy + ey) / 2
            sy = max(0, int(cy - new_bh / 2))
            ey = min(h, sy + new_bh)
            bh = ey - sy
        avatars.append({
            "xyxy": (float(bx1), float(sy), float(bx2), float(ey)),
            "conf": 0.95,
        })

    # ── 中位数尺寸回归: 微信头像等大，把异常框修正/剔除 ──
    if len(avatars) >= 4:
        heights = np.array([a["xyxy"][3] - a["xyxy"][1] for a in avatars])
        med_h = float(np.median(heights))
        fixed = []
        for a in avatars:
            x1, y1, x2, y2 = a["xyxy"]
            bh = y2 - y1
            # 高度偏离中位数 >25% → 修正为方形中位数尺寸（以原框顶左为锚，
            # 垂直居中对齐原框中心）
            if abs(bh - med_h) > 0.25 * med_h:
                cy = (y1 + y2) / 2
                half = med_h / 2
                ny1 = max(0.0, cy - half)
                ny2 = min(float(h), cy + half)
                cx = x1 + med_h * 0.475  # 宽度 = 高度 × 0.95（与窄条重推一致）
                fixed.append({
                    "xyxy": (float(max(0.0, cx - med_h * 0.475)), ny1,
                             float(min(float(w), cx + med_h * 0.475)), ny2),
                    "conf": 0.7,  # 修正框降置信度，提示人工重点核对
                })
            else:
                fixed.append(a)
        avatars = fixed

    return avatars


# ── 未读标志检测（红色掩码） ─────────────────────────────
def detect_red_markers(img: np.ndarray, avatar_boxes: list[dict]) -> list[dict]:
    """
    HSV 红色掩码 → 头像右上角的未读标志。
    区分:
      red_dot(2)      小红点/小红圆（内部无文字）
      unread_count(3) 红圆含数字（内部有白色像素 → 数字笔画）
    """
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, (0, 120, 180), (10, 255, 255))
    m2 = cv2.inRange(hsv, (170, 120, 180), (180, 255, 255))
    mask = m1 | m2
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    markers = []
    min_area = 0.00005 * w * h
    max_area = 0.002 * w * h
    for c in contours:
        area = cv2.contourArea(c)
        if not (min_area <= area <= max_area):
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        # 纯红色块校验: 轮廓内红色像素占比 > 55%（含数字角标，数字会占掉一部分）
        roi_mask = mask[y:y+bh, x:x+bw]
        roi_area = bw * bh
        if roi_area == 0 or roi_mask.sum() / 255 < 0.55 * roi_area:
            continue
        # 近方形/圆形
        if not (0.5 <= bw / bh <= 2.0):
            continue
        cx, cy = x + bw / 2, y + bh / 2
        # 必须在某个头像的右上角区域（头像右缘前后、顶缘附近）
        hit = False
        for av in avatar_boxes:
            ax1, ay1, ax2, ay2 = av["xyxy"]
            aw, ah = ax2 - ax1, ay2 - ay1
            # 排除: 红色块占头像面积 >25% → 是红色头像本身（角标只占 <20%）
            if bw * bh > 0.25 * aw * ah:
                continue
            # 排除: 红色块中心与头像中心几乎同心 → 是头像图本身
            acx, acy = (ax1 + ax2) / 2, (ay1 + ay2) / 2
            if abs(cx - acx) < 0.2 * aw and abs(cy - acy) < 0.2 * ah:
                continue
            if (ax2 - 0.45 * aw) <= cx <= (ax2 + 0.55 * aw) and (
                ay1 - 0.35 * ah
            ) <= cy <= (ay1 + 0.55 * ah):
                hit = True
                break
        if not hit:
            continue

        # 区分 red_dot vs unread_count: 内切圆内白色（数字笔画）
        # —— bbox 四角是背景白色会污染测量，必须用内切圆
        roi_hsv = hsv[y:y+bh, x:x+bw]
        white_mask = cv2.inRange(roi_hsv, (0, 0, 200), (180, 60, 255))
        circle_mask = np.zeros_like(white_mask)
        cv2.circle(circle_mask, (bw // 2, bh // 2), min(bw, bh) // 2 - 1, 255, -1)
        inside_white = cv2.bitwise_and(white_mask, circle_mask).sum() / 255
        circle_area = max(circle_mask.sum() / 255, 1)
        white_ratio = inside_white / circle_area
        cls = CLASS_UNREAD_COUNT if white_ratio > 0.03 else CLASS_RED_DOT

        markers.append({
            "xyxy": (float(x), float(y), float(x + bw), float(y + bh)),
            "class_id": cls,
        })
    return markers


# ── 头像单/群分类 ────────────────────────────────────────
def classify_avatar(img: np.ndarray, box: dict) -> int:
    """
    判断头像是单头像还是群头像（2-9宫格）。分层特征:
      L1 深色网格线（宫格分隔线两侧是内容、线上是亮色）≥1 → GROUP
      L2 修正框（conf<0.9, 尺寸回归过的）+ 中央白占比高 → 白底群头像
      否则 → single
    """
    x1, y1, x2, y2 = map(int, box["xyxy"])
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return CLASS_AVATAR
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(float)
    hh, ww = gray.shape

    # L1: 深色内容网格线 — 某行/列 content<0.2 且两侧 content>0.4
    content = gray < 170
    col = content.mean(axis=0)
    row = content.mean(axis=1)
    dw, dh = max(2, int(ww * 0.12)), max(2, int(hh * 0.12))
    for x in range(int(ww * 0.3), int(ww * 0.7)):
        if (col[x] < 0.2 and col[max(0, x - dw)] > 0.4
                and col[min(ww - 1, x + dw)] > 0.4):
            return CLASS_AVATAR_GROUP
    for y in range(int(hh * 0.3), int(hh * 0.7)):
        if (row[y] < 0.2 and row[max(0, y - dh)] > 0.4
                and row[min(hh - 1, y + dh)] > 0.4):
            return CLASS_AVATAR_GROUP

    # L2: 修正框（尺寸回归 conf=0.7）且中央白占比 >0.25 → 白底群
    if box.get("conf", 1.0) < 0.9:
        c = gray[hh // 4: 3 * hh // 4, ww // 4: 3 * ww // 4]
        if (c > 228).mean() > 0.25:
            return CLASS_AVATAR_GROUP

    return CLASS_AVATAR


# ── 固定 UI 元素检测 ─────────────────────────────────────
def detect_top_elements(
    img: np.ndarray, ocr_items: list[dict]
) -> list[dict]:
    """
    顶部标题行（状态栏下方）3 个元素:
      title_wechat(10)  "微信" 或 "微信(N)" — OCR 匹配
      search_icon(11)   放大镜 — 深色环形块
      add_icon(12)      圆中加号 — 深色环形块
    图标在标题行右侧，两个深色小图标按 x 排列: 搜索在左、加号在右。
    """
    h, w = img.shape[:2]
    results = []

    # 标题行 y 范围
    band_y1 = int(h * 0.06)
    band_y2 = int(h * 0.115)

    # 1. OCR 找标题: "微信" / "微信(N)" 在带内
    for item in ocr_items:
        box, text = item["box"], item["text"]
        ys = [p[1] for p in box]
        cy = (min(ys) + max(ys)) / 2
        if not (band_y1 <= cy <= band_y2):
            continue
        t = text.replace(" ", "")
        if t.startswith("微信") and len(t) <= 12:
            xs = [p[0] for p in box]
            results.append({
                "xyxy": (float(min(xs)), float(min(ys)),
                         float(max(xs)), float(max(ys))),
                "class_id": CLASS_TITLE_WECHAT,
            })
            break

    # 2. 深色图标检测: 带内右半区找深色块（图标笔画色 < 110）
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sx1 = int(w * 0.70)
    roi = gray[band_y1:band_y2, sx1:]
    icon_mask = (roi < 110).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    icon_mask = cv2.morphologyEx(icon_mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(icon_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    icons = []
    band_h = band_y2 - band_y1
    for c in contours:
        area = cv2.contourArea(c)
        if area < 60:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        # 图标近方形，尺寸约为带高的 0.2-0.8 倍
        if not (0.35 <= bw / bh <= 2.0):
            continue
        if not (0.2 * band_h <= bh <= 0.8 * band_h):
            continue
        icons.append((sx1 + x, band_y1 + y, bw, bh))

    # 按 x 排序: 左=搜索，右=添加
    icons.sort(key=lambda t: t[0])
    for i, (x, y, bw, bh) in enumerate(icons[:2]):
        cls = CLASS_SEARCH_ICON if i == 0 else CLASS_ADD_ICON
        results.append({
            "xyxy": (float(x), float(y), float(x + bw), float(y + bh)),
            "class_id": cls,
        })
    return results


def detect_bottom_nav(img: np.ndarray) -> dict | None:
    """底部导航栏: 微信/通讯录/发现/我。约在 89%-97% 屏高。"""
    h, w = img.shape[:2]
    y1 = int(h * 0.918)
    y2 = int(h * 0.985)
    return {"xyxy": (0.0, float(y1), float(w), float(y2)), "class_id": CLASS_BOTTOM_NAV}


def detect_collapse_pinned(ocr_items: list[dict], img_h: int, img_w: int) -> list[dict]:
    """
    折叠置顶聊天行: OCR 找「折叠置顶聊天」文本，框取整行
    （左侧图标 + 文字 + 右侧箭头），位于底部导航栏上方。
    """
    results = []
    w_92 = img_w * 0.92
    for item in ocr_items:
        box, text = item["box"], item["text"]
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        cy = (min(ys) + max(ys)) / 2
        if cy < img_h * 0.5:
            continue  # 折叠行总在下半屏
        t = text.replace(" ", "")
        if "折叠置顶" in t or t == "折叠置顶聊天":
            x1 = min(xs)
            x2 = max(xs)
            y1 = min(ys)
            y2 = max(ys)
            row_h = y2 - y1
            # 整行框: 左侧图标（文字左侧 1.4 倍文字宽）到右侧箭头（约 92% 屏宽）
            # 钳制到图像边界内（YOLO 坐标必须 [0, w]）
            bx1 = max(0.0, x1 - (x2 - x1) * 1.4)
            bx2 = min(float(img_w), max(x2 * 1.35, w_92))
            results.append({
                "xyxy": (bx1, y1 - row_h * 0.45, bx2, y2 + row_h * 0.45),
                "class_id": CLASS_COLLAPSE_PINNED,
            })
            break
    return results


def detect_wx_work_icons(
    img: np.ndarray, avatar_boxes: list[dict]
) -> list[dict]:
    """
    企业微信图标: 蓝色圆环气泡 + 彩色尾巴（H 95-135, S>80, V>150），
    出现在昵称右侧。在每行头像右侧、昵称行高度内找蓝色块。
    """
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    results = []
    for av in avatar_boxes:
        ax1, ay1, ax2, ay2 = av["xyxy"]
        aw, ah = ax2 - ax1, ay2 - ay1
        # 搜索区: 昵称行高度内（头像顶部 -10% 到 +75% 高），x 从头像右侧到屏幕 85%
        sy1 = max(0, int(ay1 - 0.1 * ah))
        sy2 = min(h, int(ay1 + 0.75 * ah))
        sx1 = int(ax2 + 0.1 * aw)
        sx2 = min(w, int(w * 0.85))
        if sy2 <= sy1 or sx2 <= sx1:
            continue
        roi = hsv[sy1:sy2, sx1:sx2]
        blue = cv2.inRange(roi, (95, 80, 150), (135, 255, 255))
        kernel = np.ones((3, 3), np.uint8)
        blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in contours:
            area = cv2.contourArea(c)
            # 图标主体约 0.35-0.6 倍头像高
            x, y, bw, bh = cv2.boundingRect(c)
            if not (0.2 * ah <= bh <= 0.75 * ah):
                continue
            if not (0.4 <= bw / bh <= 2.2):
                continue
            if area < 30:
                continue
            if best is None or area > best[0]:
                best = (area, x, y, bw, bh)
        if best:
            _, x, y, bw, bh = best
            results.append({
                "xyxy": (float(sx1 + x), float(sy1 + y),
                         float(sx1 + x + bw), float(sy1 + y + bh)),
                "class_id": CLASS_WX_WORK_ICON,
            })
    return results



def find_row(ocr_cy: float, avatar_boxes: list[dict]) -> dict | None:
    """找到 OCR 文本所属的行: 取 y 中心上方最近的 avatar（允许下探 0.6 倍头像高）。"""
    best = None
    for av in avatar_boxes:
        ax1, ay1, ax2, ay2 = av["xyxy"]
        ah = ay2 - ay1
        if ay1 - 0.2 * ah <= ocr_cy <= ay2 + 0.6 * ah:
            if best is None or ay1 > best["xyxy"][1]:
                best = av
    return best


def classify_ocr_items(
    ocr_items: list[dict], avatar_boxes: list[dict], img_w: int
) -> list[dict]:
    """
    按 avatar 行 + 位置分类 OCR 文本。只保留能归属到 avatar 行的文本。
      时间标签: 行内上部 + x 中心靠右 (>0.76 宽)
      昵称:     行内上部 + 头像右侧
      最后消息: 行内下部 + 头像右侧
    """
    TIME_X_RATIO = 0.76
    TOP_SPLIT = 0.75  # 行内上/下部划分（相对 avatar 高度，昵称行约在上半）

    results = []
    for item in ocr_items:
        box, text, score = item["box"], item["text"], item["score"]
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

        av = find_row(cy, avatar_boxes)
        if av is None:
            continue
        ax1, ay1, ax2, ay2 = av["xyxy"]
        aw, ah = ax2 - ax1, ay2 - ay1

        # 文本须在头像右侧（允许少量噪声）
        if x1 < ax2 - 0.2 * aw:
            continue

        rel_y = (cy - ay1) / ah
        cls = None
        if rel_y < TOP_SPLIT:
            if cx > TIME_X_RATIO * img_w:
                cls = CLASS_TIME_LABEL
            else:
                cls = CLASS_NICKNAME
        else:
            cls = CLASS_LAST_MESSAGE

        results.append({
            "xyxy": (float(x1), float(y1), float(x2), float(y2)),
            "class_id": cls,
            "text": text,
            "conf": float(score),
        })
    return results

# ── 免打扰/置顶图标检测（last_message 行右侧） ───────────
def detect_mute_pinned_icons(
    img: np.ndarray, avatar_boxes: list[dict], time_labels: list[dict]
) -> list[dict]:
    """
    在每行 last_message 右侧区域（时间标签下方）检测:
      mute_icon(9)   灰色铃铛带斜线
      pinned_icon(8) 灰色图钉/置顶条（群待办图标也是灰色小图标，位置相同）
    方法: 在时间标签正下方的方形区域内找非背景色小色块。
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    results = []

    for tl in time_labels:
        tx1, ty1, tx2, ty2 = map(int, tl["xyxy"])
        # 搜索区域: 时间标签正下方，右侧边缘带（x 从 0.86w 到 0.98w）
        sx1 = int(w * 0.86)
        sx2 = int(w * 0.985)
        sy1 = ty2
        sy2 = min(ty2 + (ty2 - ty1) * 2, h)
        if sy2 <= sy1:
            continue
        roi = gray[sy1:sy2, sx1:sx2]
        if roi.size == 0:
            continue

        # 图标是浅灰色铃铛（灰度约 170-215），背景近白（>220）
        icon_mask = ((roi > 168) & (roi < 218)).astype(np.uint8)
        # 形态学闭运算连成块
        kernel = np.ones((3, 3), np.uint8)
        icon_mask = cv2.morphologyEx(icon_mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(icon_mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        th_h = ty2 - ty1
        for c in contours:
            area = cv2.contourArea(c)
            if area < 40:  # 太小是噪声
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            if not (0.4 <= bw / bh <= 2.5):
                continue
            # 图标大小: 铃铛约与时间文字同高到 1.6 倍
            if bh > th_h * 1.8 or bw < icon_mask.shape[1] * 0.1:
                continue
            # 只取区域右侧块（铃铛紧贴右边缘），排除 last_message 尾部文字
            if (x + bw) < icon_mask.shape[1] * 0.5:
                continue
            results.append({
                "xyxy": (float(sx1 + x), float(sy1 + y),
                         float(sx1 + x + bw), float(sy1 + y + bh)),
                "class_id": CLASS_MUTE_ICON,
            })
        # 没找到时不再兜底取最大块，避免误检文字
    return results


# ── 输出 ─────────────────────────────────────────────────
def clamp_xyxy(xyxy: tuple, img_w: int, img_h: int) -> tuple:
    """坐标钳制到图像范围（负值/超界会导致 YOLO 训练异常）。"""
    x1, y1, x2, y2 = xyxy
    return (max(0.0, x1), max(0.0, y1),
            min(float(img_w), x2), min(float(img_h), y2))


def xyxy_to_yolo(xyxy: tuple, class_id: int, img_w: int, img_h: int) -> str:
    """xyxy → YOLO 归一化格式: class_id cx cy w h"""
    x1, y1, x2, y2 = clamp_xyxy(xyxy, img_w, img_h)
    cx = ((x1 + x2) / 2) / img_w
    cy = ((y1 + y2) / 2) / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def draw_vis(img: np.ndarray, boxes: list[dict]) -> np.ndarray:
    """画框 + 类别名。"""
    vis = img.copy()
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = map(int, b["xyxy"])
        cls = b["class_id"]
        color = COLORS.get(cls, (128, 128, 128))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{CLASS_NAMES.get(cls, str(cls))}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = y1 - 6 if y1 - th - 8 > 0 else y2 + th + 6
        cv2.rectangle(vis, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), color, -1)
        cv2.putText(vis, label, (x1 + 2, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return vis


# ── 单图流水线 ───────────────────────────────────────────
def process_image(
    img_path: Path,
    ocr_engine: RapidOCR,
    dry_run: bool,
    label_dir: Path,
    vis_dir: Path,
) -> dict:
    img = cv2.imread(str(img_path))
    if img is None:
        return {"image": img_path.name, "error": "read_failed"}
    img_h, img_w = img.shape[:2]

    # 1. 行扫描头像 → 单/群分类
    avatars = detect_avatars_rowscan(img)
    avatar_boxes = []
    for a in avatars:
        cls = classify_avatar(img, a)
        avatar_boxes.append({"xyxy": a["xyxy"], "class_id": cls})

    # 2. 红点/数字角标
    markers = detect_red_markers(img, avatars)

    # 3. OCR（顶栏元素和文本分类都要用）
    ocr_result, _ = ocr_engine(img)
    ocr_items = [
        {"box": box, "text": text, "score": float(score)}
        for box, text, score in (ocr_result or [])
    ]

    # 4. 固定 UI: 顶栏 3 元素 + 底栏
    fixed = detect_top_elements(img, ocr_items)
    bn = detect_bottom_nav(img)
    if bn:
        fixed.append(bn)

    # 5. 文本分类
    texts = classify_ocr_items(ocr_items, avatars, img_w)

    # 6. 免打扰/置顶图标（时间标签下方右侧）
    time_labels = [t for t in texts if t["class_id"] == CLASS_TIME_LABEL]
    icons = detect_mute_pinned_icons(img, avatars, time_labels)

    # 7. 企业微信图标（昵称右侧蓝色）
    wx_icons = detect_wx_work_icons(img, avatars)

    # 8. 折叠置顶聊天行（OCR 锚定）
    collapse = detect_collapse_pinned(ocr_items, img_h, img_w)

    # 9. 合并 + 写标签
    all_boxes = (
        avatar_boxes
        + markers
        + fixed
        + icons
        + wx_icons
        + collapse
        + [{"xyxy": t["xyxy"], "class_id": t["class_id"]} for t in texts]
    )
    if not dry_run:
        label_path = label_dir / f"{img_path.stem}.txt"
        with open(label_path, "w") as f:
            for b in all_boxes:
                f.write(xyxy_to_yolo(b["xyxy"], b["class_id"], img_w, img_h) + "\n")
        vis = draw_vis(img, all_boxes)
        cv2.imwrite(str(vis_dir / f"pre_{img_path.name}"), vis)

    n_group = sum(1 for a in avatar_boxes if a["class_id"] == CLASS_AVATAR_GROUP)
    return {
        "image": img_path.name,
        "avatars": sum(1 for a in avatar_boxes if a["class_id"] == CLASS_AVATAR),
        "avatar_groups": n_group,
        "red_dot": sum(1 for m in markers if m["class_id"] == CLASS_RED_DOT),
        "unread": sum(1 for m in markers if m["class_id"] == CLASS_UNREAD_COUNT),
        "mute": len(icons),
        "wxwork": len(wx_icons),
        "collapse": len(collapse),
        "title": sum(1 for b in fixed if b["class_id"] == CLASS_TITLE_WECHAT),
        "search": sum(1 for b in fixed if b["class_id"] == CLASS_SEARCH_ICON),
        "add": sum(1 for b in fixed if b["class_id"] == CLASS_ADD_ICON),
        "nickname": sum(1 for t in texts if t["class_id"] == CLASS_NICKNAME),
        "last_msg": sum(1 for t in texts if t["class_id"] == CLASS_LAST_MESSAGE),
        "time": len(time_labels),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="聊天列表自动预标注（行扫描+OCR）")
    p.add_argument("--image-dir", default=str(PROJECT / "chatlist" / "raw"),
                   help="截图目录")
    p.add_argument("--label-dir", default=str(PROJECT / "chatlist" / "prelabel_labels"),
                   help="YOLO 标签输出目录")
    p.add_argument("--vis-dir", default=str(PROJECT / "chatlist" / "prelabel_vis"),
                   help="可视化输出目录")
    p.add_argument("-n", "--max-images", type=int, default=0, help="最多处理几张（0=全部）")
    p.add_argument("--dry-run", action="store_true", help="不写文件")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    image_dir = Path(args.image_dir)
    label_dir = Path(args.label_dir)
    vis_dir = Path(args.vis_dir)

    images = sorted(image_dir.glob("*.png")) + sorted(image_dir.glob("*.jpg"))
    if args.max_images:
        images = images[: args.max_images]
    if not images:
        print(f"错误: {image_dir} 下没有图片", file=sys.stderr)
        sys.exit(1)

    if not args.dry_run:
        label_dir.mkdir(parents=True, exist_ok=True)
        vis_dir.mkdir(parents=True, exist_ok=True)

    print(f"图片数: {len(images)}")
    print("加载 OCR 引擎...")
    ocr_engine = RapidOCR()

    totals = {"avatars": 0, "avatar_groups": 0, "red_dot": 0, "unread": 0,
              "mute": 0, "wxwork": 0, "collapse": 0,
              "title": 0, "search": 0, "add": 0,
              "nickname": 0, "last_msg": 0, "time": 0, "errors": 0}
    for i, img_path in enumerate(tqdm(images, desc="预标注"), 1):
        stats = process_image(img_path, ocr_engine, args.dry_run, label_dir, vis_dir)
        if "error" in stats:
            totals["errors"] += 1
            print(f"  {stats['image']}: {stats['error']}")
            continue
        for k in ("avatars", "avatar_groups", "red_dot", "unread", "mute", "wxwork",
                  "collapse", "title", "search", "add", "nickname", "last_msg", "time"):
            totals[k] += stats[k]

    mode = "（dry-run，未写文件）" if args.dry_run else ""
    print(f"\n完成 {mode}:")
    print(f"  avatar:       {totals['avatars']}")
    print(f"  avatar_group: {totals['avatar_groups']}")
    print(f"  red_dot:      {totals['red_dot']}")
    print(f"  unread_count: {totals['unread']}")
    print(f"  mute_icon:    {totals['mute']}")
    print(f"  wx_work_icon: {totals['wxwork']}")
    print(f"  collapse:     {totals['collapse']}")
    print(f"  title_wechat: {totals['title']}")
    print(f"  search_icon:  {totals['search']}")
    print(f"  add_icon:     {totals['add']}")
    print(f"  nickname:     {totals['nickname']}")
    print(f"  last_message: {totals['last_msg']}")
    print(f"  time_label:   {totals['time']}")
    if totals["errors"]:
        print(f"  错误:         {totals['errors']}")
    if not args.dry_run:
        print(f"\n标签目录: {label_dir}")
        print(f"可视化目录: {vis_dir}")


if __name__ == "__main__":
    main()
