import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"D:\yolo\scripts")
import predict as P  # 复用吸附函数
from ultralytics import YOLO

import glob

model = YOLO(r"D:\yolo-runs\energy_blade_v2\weights\best.pt")
frames = []
for c in ["01", "06", "09"]:
    g = sorted(glob.glob(rf"D:\datasets\energy_rune\frames\*_c{c}_*.jpg"))
    if g:
        frames.append(g[0])
tiles = []
for f in frames:
    img = cv2.imread(f)
    r = model(f, verbose=False, conf=0.25, device=0)[0]
    raw = [list(b) for b in r.boxes.xyxy.tolist()]
    ref = P.refine_boxes(img, raw)

    vis = img.copy()
    for b in raw:  # 原框：红
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
    for b in ref:  # 吸附框：绿
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 2)
    cv2.putText(vis, f"{Path(f).name}  红=模型原框  绿=吸附后",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    tiles.append(cv2.resize(vis, (900, 506)))

out = r"D:\yolo-runs\refine_compare.jpg"
cv2.imwrite(out, np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])
print("saved", out)
for f in frames:
    img = cv2.imread(f)
    r = model(f, verbose=False, conf=0.25, device=0)[0]
    raw = [list(b) for b in r.boxes.xyxy.tolist()]
    ref = P.refine_boxes(img, raw)
    for a, b in zip(raw, ref):
        print(f"{Path(f).name}: {(a[2]-a[0]):.0f}x{(a[3]-a[1]):.0f} -> {(b[2]-b[0]):.0f}x{(b[3]-b[1]):.0f}")
