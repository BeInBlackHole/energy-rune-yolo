"""
诊断：标注框 vs 真实发光区域。
在标注框附近用 HSV 找出 LED 发光连通域，比较它的中心/尺寸和标注框。
"""
import glob
import os

import cv2
import numpy as np

FRAMES = r"D:\datasets\energy_rune\frames"
LABELS = r"D:\datasets\energy_rune\labels"
OUT = r"D:\yolo-runs\diag_labels"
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
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)


def analyze(clips, tag, save_vis=0):
    files = []
    for c in clips:
        files += sorted(glob.glob(os.path.join(FRAMES, f"*_c{c}_*.jpg")))[:6]
    files = [f for f in files if os.path.exists(os.path.join(
        LABELS, os.path.splitext(os.path.basename(f))[0] + ".txt"))]

    os.makedirs(OUT, exist_ok=True)
    ratios_w, ratios_h, dxs, dys, ious = [], [], [], [], []
    saved = 0
    for f in files:
        base = os.path.splitext(os.path.basename(f))[0]
        clip = base.split("_")[1][1:]
        img = cv2.imread(f)
        H, W = img.shape[:2]
        mask = glow_mask(img, clip in BLUE_CLIPS)
        vis = img.copy()
        for g in load_gt(base, W, H):
            x1, y1, x2, y2 = [int(v) for v in g]
            # 在标注框 1.6 倍范围内找发光连通域
            ex = int((x2 - x1) * 0.3) + 6
            ey = int((y2 - y1) * 0.3) + 6
            rx1, ry1 = max(0, x1 - ex), max(0, y1 - ey)
            rx2, ry2 = min(W, x2 + ex), min(H, y2 + ey)
            sub = mask[ry1:ry2, rx1:rx2]
            n, lab, stats, cents = cv2.connectedComponentsWithStats(sub, 8)
            if n <= 1:
                continue
            # 选面积最大、且质心离标注框中心最近的连通域
            gcx, gcy = (x1 + x2) / 2, (y1 + y2) / 2
            best, bi = None, -1
            for i in range(1, n):
                a = stats[i, cv2.CC_STAT_AREA]
                if a < 300:
                    continue
                c = (cents[i][0] + rx1, cents[i][1] + ry1)
                d = np.hypot(c[0] - gcx, c[1] - gcy)
                score = a / (1 + d)
                if best is None or score > best:
                    best, bi = score, i
            if bi < 0:
                continue
            bx = stats[bi, cv2.CC_STAT_LEFT] + rx1
            by = stats[bi, cv2.CC_STAT_TOP] + ry1
            bw = stats[bi, cv2.CC_STAT_WIDTH]
            bh = stats[bi, cv2.CC_STAT_HEIGHT]
            bcx, bcy = bx + bw / 2, by + bh / 2

            ratios_w.append(bw / (x2 - x1))
            ratios_h.append(bh / (y2 - y1))
            dxs.append(gcx - bcx)
            dys.append(gcy - bcy)
            ix1, iy1 = max(x1, bx), max(y1, by)
            ix2, iy2 = min(x2, bx + bw), min(y2, by + bh)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            uni = (x2 - x1) * (y2 - y1) + bw * bh - inter
            ious.append(inter / uni if uni else 0)

            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 3)
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 0, 255), 2)
        if save_vis and saved < 4:
            cv2.imwrite(os.path.join(OUT, f"{base}_diag.jpg"), vis)
            saved += 1

    a = lambda v: np.array(v)
    print(f"\n=== {tag}  样本 {len(ious)} ===")
    print(f"发光域/标注框 尺寸比 w/h : {a(ratios_w).mean():.2f} / {a(ratios_h).mean():.2f}  (>1 说明标注框偏小)")
    print(f"标注框中心 - 发光域中心 dx: {a(dxs).mean():+.1f} px (std {a(dxs).std():.1f})")
    print(f"标注框中心 - 发光域中心 dy: {a(dys).mean():+.1f} px (std {a(dys).std():.1f})")
    print(f"标注框与发光域 IoU       : {a(ious).mean():.3f}")


analyze(["05"], "clip 05（蓝，已标注）", save_vis=2)
analyze(["06"], "clip 06（红，已标注）", save_vis=2)
