"""三色对比：黄=标注，红=模型原始，绿=吸附后。"""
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
OUT = r"D:\yolo-runs\compare3.jpg"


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


picks = []
for c in ["12", "16", "04"]:
    g = sorted(glob.glob(os.path.join(FRAMES, f"*_c{c}_*.jpg")))
    picks += [x for x in g if os.path.exists(os.path.join(LABELS, os.path.splitext(os.path.basename(x))[0] + ".txt"))][:2]

tiles = []
for f in picks[:6]:
    base = os.path.splitext(os.path.basename(f))[0]
    img = cv2.imread(f)
    H, W = img.shape[:2]
    gt = load_gt(base, W, H)
    r = model(f, verbose=False, conf=0.25, device=0)[0]
    raw = [list(b) for b in r.boxes.xyxy.tolist()]
    ref = P.refine_boxes(img, raw) if raw else []

    vis = img.copy()
    for g in gt:
        cv2.rectangle(vis, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 255, 255), 2)   # 黄=标注
    for b in raw:
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)     # 红=原始
    for b in ref:
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 2)     # 绿=吸附
    cv2.putText(vis, f"{base}  yellow=label red=raw green=refined",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    tiles.append(cv2.resize(vis, (760, 428)))

while len(tiles) % 2:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
cv2.imwrite(OUT, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
print("saved", OUT)
