"""同一帧并排三种输出：原始 / 质心 / 圆环，放大到扇叶级别方便判断。"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, r"D:\yolo\scripts")
import predict as P
from ultralytics import YOLO

FR = r"D:\datasets\energy_rune\frames"
model = YOLO(r"D:\yolo-runs\energy_blade_v3\weights\best.pt")
OUT = r"D:\yolo-runs\mode_compare.jpg"
MODES = [("none", "raw"), ("centroid", "centroid"), ("ring", "ring")]

picks = []
for c in ["04", "12", "15"]:
    g = sorted(glob.glob(os.path.join(FR, f"*_c{c}_*.jpg")))
    picks.append(g[len(g) // 2])

rows = []
for f in picks:
    img = cv2.imread(f)
    r = model(f, verbose=False, conf=0.3, device=0)[0]
    raw = [list(b) for b in r.boxes.xyxy.tolist()]
    if not raw:
        continue
    cells = []
    # 以第一个框为中心裁剪
    b0 = raw[0]
    cx, cy = (b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2
    half = 150
    x1, y1 = int(max(0, cx - half)), int(max(0, cy - half))
    x2, y2 = int(min(img.shape[1], cx + half)), int(min(img.shape[0], cy + half))
    for mode, name in MODES:
        boxes = P.refine_boxes(img, raw, mode=mode) if mode != "none" else raw
        vis = img.copy()
        for b in boxes:
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 2)
        crop = vis[y1:y2, x1:x2]
        crop = cv2.resize(crop, (420, 420), interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(crop, (0, 0), (420, 26), (0, 0, 0), -1)
        cv2.putText(crop, f"{name}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cells.append(crop)
    rows.append(np.hstack(cells))

grid = np.vstack(rows)
cv2.imwrite(OUT, grid, [cv2.IMWRITE_JPEG_QUALITY, 93])
print("saved", OUT, grid.shape)
