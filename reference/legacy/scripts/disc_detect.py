"""
基于"颜色掩膜 + 轮廓圆度"定位发光扇叶盘（比 Hough 稳，红/蓝分开处理）。
用法：
    from disc_detect import find_disc
    box = find_disc(img, [x1,y1,x2,y2], is_blue=True)
"""
import cv2
import numpy as np


def led_mask(img, is_blue, v_th=190, s_th=110):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.int16)
    s = hsv[:, :, 1].astype(np.int16)
    v = hsv[:, :, 2].astype(np.int16)
    bright = (v > v_th) & (s > s_th)
    if is_blue:
        m = bright & (h >= 95) & (h <= 150)
    else:
        m = bright & ((h <= 14) | (h >= 165))
    return m.astype(np.uint8) * 255


def find_disc(img, box, is_blue, win=2.4):
    """在 box 周围 win 倍窗口内找发光圆盘，返回正方形外接框 (x1,y1,x2,y2) 或 None。"""
    H, W = img.shape[:2]
    bx1, by1, bx2, by2 = [int(round(t)) for t in box]
    bw, bh = max(8, bx2 - bx1), max(8, by2 - by1)
    cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
    x1 = max(0, int(cx - bw * win / 2))
    x2 = min(W, int(cx + bw * win / 2))
    y1 = max(0, int(cy - bh * win / 2))
    y2 = min(H, int(cy + bh * win / 2))
    if x2 - x1 < 20 or y2 - y1 < 20:
        return None

    patch = img[y1:y2, x1:x2]
    m = led_mask(patch, is_blue)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_score = -1.0
    best_rect = None
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 150:
            continue
        (mx, my), rad = cv2.minEnclosingCircle(c)
        if rad < 8:
            continue
        circ = area / (np.pi * rad * rad + 1e-6)      # 圆度，圆≈1
        if circ < 0.30:
            continue
        d = np.hypot(mx + x1 - cx, my + y1 - cy)       # 到原框中心的距离
        if d > max(bw, bh) * win * 0.45:
            continue
        score = circ * min(1.0, area / 800.0) / (1 + d / max(bw, 1))
        if score > best_score:
            best_score = score
            rx, ry, rw, rh = cv2.boundingRect(c)
            side = max(rw, rh)
            ccx, ccy = rx + rw / 2 + x1, ry + rh / 2 + y1
            best_rect = (ccx - side / 2, ccy - side / 2, ccx + side / 2, ccy + side / 2)
    return best_rect
