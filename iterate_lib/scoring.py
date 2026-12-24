"""硬图评分纯函数（detections + OCR → signals → score）。"""

from __future__ import annotations

RARE_KEYWORDS = ("转账", "红包", "位置", "名片", "合并转发", "文章", "小程序", "视频号", "音乐", "直播")
DEFAULT_SELECT_CFG = {"conf": 0.25, "low_conf_hi": 0.5}
NEAR_HI = 0.65


def _in_box(x: float, y: float, box, margin: float = 2.0) -> bool:
    x1, y1, x2, y2 = box
    return (x1 - margin) <= x <= (x2 + margin) and (y1 - margin) <= y <= (y2 + margin)


def compute_signals(detections, ocr_items, width: int, height: int, cfg: dict | None = None) -> dict:
    """计算硬图信号：no_detect / n_low_conf / n_near / ocr_miss / rare_hits。"""
    cfg = cfg or DEFAULT_SELECT_CFG
    conf_lo = float(cfg.get("conf", 0.25))
    low_hi = float(cfg.get("low_conf_hi", 0.5))

    n_det = len(detections)
    n_low_conf = 0
    n_near = 0
    for det in detections:
        c = float(det.get("conf", 0.0))
        if conf_lo <= c < low_hi:
            n_low_conf += 1
        elif low_hi <= c < NEAR_HI:
            n_near += 1

    top_band = 0.12 * height
    bottom_band = 0.88 * height
    ocr_miss = 0
    rare_hits = 0
    for item in ocr_items:
        text = str(item.get("text", ""))
        if any(k in text for k in RARE_KEYWORDS):
            rare_hits += 1
        y = float(item.get("y", 0))
        if not (top_band <= y <= bottom_band):
            continue
        x = float(item.get("x", 0))
        if not any(_in_box(x, y, det["box"]) for det in detections):
            ocr_miss += 1

    return {
        "n_det": n_det,
        "no_detect": n_det == 0,
        "n_low_conf": n_low_conf,
        "n_near": n_near,
        "ocr_miss": ocr_miss,
        "rare_hits": rare_hits,
    }


def score_signals(sig: dict) -> float:
    return (
        2.0 * (1.0 if sig.get("no_detect") else 0.0)
        + 1.0 * min(sig.get("n_low_conf", 0), 5) / 5
        + 1.5 * min(sig.get("ocr_miss", 0), 5) / 5
        + 0.5 * min(sig.get("n_near", 0), 5) / 5
    )


def score_image(image_path, model, ocr, cfg: dict | None = None):
    """真实评分包装：YOLO 推理 + RapidOCR → (signals, score)。"""
    c = cfg or DEFAULT_SELECT_CFG
    conf = float(c.get("conf", 0.25))
    result = model.predict(str(image_path), conf=conf, verbose=False)[0]
    height, width = result.orig_shape
    detections = []
    for box in result.boxes:
        detections.append({
            "cls": int(box.cls[0]),
            "conf": float(box.conf[0]),
            "box": tuple(float(v) for v in box.xyxy[0].tolist()),
        })
    ocr_result, _ = ocr(str(image_path))
    ocr_items = []
    for item in (ocr_result or []):
        box = item[0]
        text = item[1]
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        ocr_items.append({"x": sum(xs) / len(xs), "y": sum(ys) / len(ys), "text": str(text)})
    signals = compute_signals(detections, ocr_items, width, height, c)
    return signals, score_signals(signals)
