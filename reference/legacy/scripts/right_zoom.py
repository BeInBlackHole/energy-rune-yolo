"""放大右侧扇叶，同时画 标注 / 原始 / 质心 / 圆拟合 四种框。"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, r"D:\yolo\scripts")
import predict as P
from ultralytics import YOLO

FRAMES = r"D:\datasets\energy_rune\frames"
LABELS = r"D:\datasets\energy_rune\labels"
model = YOLO(r"D:\yolo-runs\energy_blade_v3\weights\best.pt")
OUT = r"D:\yolo-runs\right_zoom.jpg"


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


cands = []
for f in sorted(glob.glob(os.path.join(FRAMES, "*.jpg"))):
    base = os.path.splitext(os.path.basename(f))[0]
    lp = os.path.join(LABELS, base + ".txt")
    if not os.path.exists(lp):
        continue
    for g in load_gt(base, 1280, 720):
        if (g[0] + g[2]) / 2 > 760 and (g[2] - g[0]) > 60:
            cands.append((f, g))
            break

tiles = []
for f, g in cands[::max(1, len(cands) // 4)][:4]:
    base = os.path.splitext(os.path.basename(f))[0]
    img = cv2.imread(f)
    H, W = img.shape[:2]
    r = model(f, verbose=False, conf=0.25, device=0)[0]
    raw = [list(b) for b in r.boxes.xyxy.tolist()]
    cen = P.refine_boxes(img, raw, mode="centroid") if raw else []
    cir = P.refine_boxes(img, raw, mode="circle") if raw else []

    pad = 45
    x1, y1 = int(max(0, g[0] - pad)), int(max(0, g[1] - pad))
    x2, y2 = int(min(W, g[2] + pad)), int(min(H, g[3] + pad))
    crop = img[y1:y2, x1:x2].copy()
    sc = max(2, int(300 / max(1, (y2 - y1))))

    def d(b, col, th):
        cv2.rectangle(crop, (int(b[0]) - x1, int(b[1]) - y1),
                      (int(b[2]) - x1, int(b[3]) - y1), col, th)

    d(g, (0, 255, 255), 1)                       # 黄 标注
    for b in raw:
        if abs((b[0] + b[2]) / 2 - (g[0] + g[2]) / 2) < 120:
            d(b, (0, 0, 255), 1)                 # 红 原始
    for b in cen:
        if abs((b[0] + b[2]) / 2 - (g[0] + g[2]) / 2) < 120:
            d(b, (0, 255, 0), 1)                 # 绿 质心
    for b in cir:
        if abs((b[0] + b[2]) / 2 - (g[0] + g[2]) / 2) < 120:
            d(b, (255, 0, 255), 1)               # 品红 圆

    crop = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(crop, (0, 0), (crop.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(crop, f"{base[:9]} yellow=label red=raw green=centroid magenta=circle",
                (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    tiles.append(crop)

hmax = max(t.shape[0] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 10, cv2.BORDER_CONSTANT, value=(25, 25, 25))
         for t in tiles]
cv2.imwrite(OUT, np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 93])
print("saved", OUT, f"({len(tiles)} 个右侧扇叶)")
