"""比较不同开运算核大小对吸附框的影响：核越大，细灯臂越容易被去掉。"""
import sys

import cv2
import numpy as np

sys.path.insert(0, r"D:\yolo\scripts")
from ultralytics import YOLO

VID = r"C:\Users\Beinblackhole\Desktop\04_4367154008bcb525fd8309ccd5ff58e0_f000904-001290.mp4"
MODEL = r"D:\yolo-runs\energy_blade_v3\weights\best.pt"
OUT = r"D:\yolo-runs\openk"
KS = [0, 7, 11]


def refine(img, boxes, kopen, v_th=210, s_th=120, grow=1.34, margin=2):
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0].astype(np.int16), hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)
    bright = (v > v_th) & (s > s_th)
    blue = (bright & (h >= 100) & (h <= 142)).astype(np.uint8)
    red = (bright & ((h <= 12) | (h >= 168))).astype(np.uint8)
    out, sizes = [], []
    for (x1, y1, x2, y2) in boxes:
        bw, bh = x2 - x1, y2 - y1
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(W, int(x2)), min(H, int(y2))
        m = blue if int(blue[iy1:iy2, ix1:ix2].sum()) >= int(red[iy1:iy2, ix1:ix2].sum()) else red
        ex, ey = bw * (grow - 1) / 2, bh * (grow - 1) / 2
        rx1, ry1 = int(max(0, x1 - ex)), int(max(0, y1 - ey))
        rx2, ry2 = int(min(W, x2 + ex)), int(min(H, y2 + ey))
        sub = m[ry1:ry2, rx1:rx2].copy()
        if kopen > 0:
            kk = np.ones((kopen, kopen), np.uint8)
            sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, kk)
        sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(sub, 8)
        best = None
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 80:
                continue
            bx, by = stats[i, cv2.CC_STAT_LEFT] + rx1, stats[i, cv2.CC_STAT_TOP] + ry1
            bw2, bh2 = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            ox1, oy1 = max(x1, bx), max(y1, by)
            ox2, oy2 = min(x2, bx + bw2), min(y2, by + bh2)
            inter = max(0, ox2 - ox1) * max(0, oy2 - oy1)
            if best is None or inter > best[0]:
                best = (inter, bx, by, bw2, bh2)
        if best and best[0] > 0.2 * bw * bh:
            _, bx, by, bw2, bh2 = best
            out.append((bx - margin, by - margin, bx + bw2 + margin, by + bh2 + margin))
            sizes.append((bw2, bh2))
        else:
            out.append((x1, y1, x2, y2))
            sizes.append((bw, bh))
    return out, sizes


model = YOLO(MODEL)
cap = cv2.VideoCapture(VID)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
picks = [int(total * t) for t in (0.1, 0.45, 0.8)]

for k in KS:
    tiles, allsizes = [], []
    for p in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, p)
        ok, img = cap.read()
        if not ok:
            continue
        r = model(img, verbose=False, conf=0.3, device=0)[0]
        raw = [tuple(b) for b in r.boxes.xyxy.tolist()]
        ref, sizes = refine(img, raw, k)
        allsizes += sizes
        vis = img.copy()
        for b in raw:
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
        for b in ref:
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 3)
        cv2.putText(vis, f"open k={k}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(cv2.resize(vis, (760, 428)))
    cv2.imwrite(f"{OUT}_{k}.jpg", np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])
    a = np.array(allsizes)
    print(f"k={k}: 框 {len(a)}  平均 {a[:,0].mean():.0f}x{a[:,1].mean():.0f}  最大 {a[:,0].max()}x{a[:,1].max()}")
cap.release()
