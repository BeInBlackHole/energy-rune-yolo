"""在指定视频上比较几组吸附参数，选框最贴合发光盘的一组。"""
import sys

import cv2
import numpy as np

sys.path.insert(0, r"D:\yolo\scripts")
from ultralytics import YOLO

VID = r"C:\Users\Beinblackhole\Desktop\04_4367154008bcb525fd8309ccd5ff58e0_f000904-001290.mp4"
MODEL = r"D:\yolo-runs\energy_blade_v2\weights\best.pt"
OUT = r"D:\yolo-runs\refine_tune"

# (V阈值, S阈值, 搜索放大系数)
CANDS = [
    ("A 当前 V>145 S>85 g1.42", 145, 85, 1.42),
    ("B V>200 S>120 g1.42", 200, 120, 1.42),
    ("C V>200 S>120 g1.25", 200, 120, 1.25),
    ("D V>170 S>140 g1.30", 170, 140, 1.30),
]


def masks(img, v_th, s_th):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0].astype(np.int16), hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)
    bright = (v > v_th) & (s > s_th)
    blue = (bright & (h >= 100) & (h <= 142)).astype(np.uint8)
    red = (bright & ((h <= 12) | (h >= 168))).astype(np.uint8)
    return blue, red


def refine(img, boxes, v_th, s_th, grow, margin=2):
    H, W = img.shape[:2]
    blue, red = masks(img, v_th, s_th)
    k = np.ones((5, 5), np.uint8)
    out = []
    for (x1, y1, x2, y2) in boxes:
        bw, bh = x2 - x1, y2 - y1
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(W, int(x2)), min(H, int(y2))
        m = blue if int(blue[iy1:iy2, ix1:ix2].sum()) >= int(red[iy1:iy2, ix1:ix2].sum()) else red
        ex, ey = bw * (grow - 1) / 2, bh * (grow - 1) / 2
        rx1, ry1 = int(max(0, x1 - ex)), int(max(0, y1 - ey))
        rx2, ry2 = int(min(W, x2 + ex)), int(min(H, y2 + ey))
        sub = cv2.morphologyEx(m[ry1:ry2, rx1:rx2], cv2.MORPH_CLOSE, k, iterations=2)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(sub, 8)
        best = None
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 120:
                continue
            bx, by = stats[i, cv2.CC_STAT_LEFT] + rx1, stats[i, cv2.CC_STAT_TOP] + ry1
            bw2, bh2 = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            ox1, oy1 = max(x1, bx), max(y1, by)
            ox2, oy2 = min(x2, bx + bw2), min(y2, by + bh2)
            inter = max(0, ox2 - ox1) * max(0, oy2 - oy1)
            if best is None or inter > best[0]:
                best = (inter, bx, by, bw2, bh2)
        if best and best[0] > 0.25 * bw * bh:
            _, bx, by, bw2, bh2 = best
            out.append((bx - margin, by - margin, bx + bw2 + margin, by + bh2 + margin))
        else:
            out.append((x1, y1, x2, y2))
    return out


model = YOLO(MODEL)
cap = cv2.VideoCapture(VID)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
picks = [int(total * t) for t in (0.1, 0.4, 0.7)]

for name, v_th, s_th, grow in CANDS:
    tiles = []
    for p in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, p)
        ok, img = cap.read()
        if not ok:
            continue
        r = model(img, verbose=False, conf=0.25, device=0)[0]
        raw = [tuple(b) for b in r.boxes.xyxy.tolist()]
        ref = refine(img, raw, v_th, s_th, grow)
        vis = img.copy()
        for b in raw:
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
        for b in ref:
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 2)
        cv2.putText(vis, name, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
        tiles.append(cv2.resize(vis, (760, 428)))
    cv2.imwrite(f"{OUT}_{name[0]}.jpg", np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved", f"{OUT}_{name[0]}.jpg")
cap.release()
