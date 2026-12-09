"""
在全部标注框上评估候选修正参数，取与真实发光区域 IoU 最高的一组。
"""
import glob
import os

import cv2
import numpy as np

FRAMES = r"D:\datasets\energy_rune\frames"
LABELS = r"D:\datasets\energy_rune\labels"
BLUE_CLIPS = {"01", "02", "04", "05", "10", "11", "13", "14"}


def load_gt(base, W, H):
    p = os.path.join(LABELS, base + ".txt")
    out = []
    if not os.path.exists(p):
        return out
    for line in open(p):
        t = line.split()
        if len(t) != 5:
            continue
        cx, cy, w, h = [float(v) for v in t[1:]]
        out.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    return out


def glow_mask(img, is_blue):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if is_blue:
        m = cv2.inRange(hsv, (100, 80, 110), (142, 255, 255))
    else:
        m1 = cv2.inRange(hsv, (0, 80, 110), (12, 255, 255))
        m2 = cv2.inRange(hsv, (168, 80, 110), (180, 255, 255))
        m = cv2.bitwise_or(m1, m2)
    k = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2) // 255


def rect_sum(ii, x1, y1, x2, y2):
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = max(0, int(x2)), max(0, int(y2))
    return int(ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1])


CANDS = [(0, 0, 1.0), (40, 15, 1.0), (40, 15, 1.1), (30, 10, 1.0),
         (45, 20, 1.0), (40, 25, 1.1), (50, 20, 1.0), (35, 15, 1.15)]

files = sorted(glob.glob(os.path.join(LABELS, "*.txt")))
files = [f for f in files if os.path.getsize(f) > 0]

acc = {c: [] for c in CANDS}
for lf in files:
    base = os.path.splitext(os.path.basename(lf))[0]
    clip = base.split("_")[1][1:]
    fp = os.path.join(FRAMES, base + ".jpg")
    if not os.path.exists(fp):
        continue
    img = cv2.imread(fp)
    H, W = img.shape[:2]
    ii = cv2.integral(glow_mask(img, clip in BLUE_CLIPS))
    for g in load_gt(base, W, H):
        cx, cy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
        bw, bh = g[2] - g[0], g[3] - g[1]
        local = rect_sum(ii, cx - bw * 1.3, cy - bh * 1.3, cx + bw * 1.3, cy + bh * 1.3)
        if local < 150:
            continue
        for c in CANDS:
            dx, dy, s = c
            ncx, ncy = cx + dx, cy + dy
            nw, nh = bw * s, bh * s
            x1, y1 = ncx - nw / 2, ncy - nh / 2
            inside = rect_sum(ii, x1, y1, x1 + nw, y1 + nh)
            area = max(1, nw * nh)
            prec = inside / area
            rec = min(1.0, inside / local)
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
            acc[c].append(f1)

print(f"{'dx':<6}{'dy':<6}{'scale':<8}{'F1(vs 发光域)':<16}")
print("-" * 38)
for c in CANDS:
    v = np.array(acc[c])
    print(f"{c[0]:<6}{c[1]:<6}{c[2]:<8}{v.mean():<16.3f}")
