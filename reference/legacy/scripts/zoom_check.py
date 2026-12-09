"""
复核：只用高亮度核心（LED 盘最亮的螺旋）作基准，看标注框是否真的偏。
输出局部放大图，框=黄色，高亮核心=红色描边。
"""
import glob
import os

import cv2
import numpy as np

FRAMES = r"D:\datasets\energy_rune\frames"
LABELS = r"D:\datasets\energy_rune\labels"
OUT = r"D:\yolo-runs\zoom_check"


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


os.makedirs(OUT, exist_ok=True)
files = sorted(glob.glob(os.path.join(LABELS, "*.txt")))[:6]

for lf in files:
    if os.path.getsize(lf) == 0:
        continue
    base = os.path.splitext(os.path.basename(lf))[0]
    fp = os.path.join(FRAMES, base + ".jpg")
    if not os.path.exists(fp):
        continue
    img = cv2.imread(fp)
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    V = hsv[:, :, 2].astype(int)
    S = hsv[:, :, 1].astype(int)
    core = ((V > 215) & (S > 90)).astype(np.uint8)

    gts = load_gt(base, W, H)
    panels = []
    for g in gts:
        x1, y1, x2, y2 = [int(v) for v in g]
        pad = 55
        rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
        rx2, ry2 = min(W, x2 + pad), min(H, y2 + pad)
        crop = img[ry1:ry2, rx1:rx2].copy()
        ccore = core[ry1:ry2, rx1:rx2]
        # 高亮核心的质心（就在这个局部区域里）
        ys, xs = np.nonzero(ccore)
        if len(xs) > 30:
            ccx, ccy = xs.mean() + rx1, ys.mean() + ry1
            cv2.circle(crop, (int(ccx - rx1), int(ccy - ry1)), 3, (0, 0, 255), -1)
        cv2.rectangle(crop, (x1 - rx1, y1 - ry1), (x2 - rx1, y2 - ry1), (0, 255, 255), 2)
        contours, _ = cv2.findContours(ccore, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(crop, contours, -1, (0, 0, 255), 1)
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        panels.append(crop)

    if not panels:
        continue
    hmax = max(p.shape[0] for p in panels)
    panels = [cv2.copyMakeBorder(p, 0, hmax - p.shape[0], 0, 8,
                                 cv2.BORDER_CONSTANT, value=(30, 30, 30)) for p in panels]
    cv2.imwrite(os.path.join(OUT, base + "_zoom.jpg"), np.hstack(panels))
    print("saved", base)
