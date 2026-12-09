"""
用 HoughCircles 找出发光扇叶盘的圆心，量检测框相对圆心的偏移，按垂直位置分档。
这个基准不依赖标注，能直接检验"下半部偏移更大"。
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, r"D:\yolo\scripts")
import predict as P
from ultralytics import YOLO

FRAMES = r"D:\datasets\energy_rune\frames"
model = YOLO(r"D:\yolo-runs\energy_blade_v3\weights\best.pt")
BLUE = {"01", "02", "04", "05", "10", "11", "13", "14"}

rows = []
for c in ["04", "11", "12", "16"]:
    for f in sorted(glob.glob(os.path.join(FRAMES, f"*_c{c}_*.jpg")))[:40]:
        img = cv2.imread(f)
        H, W = img.shape[:2]
        r = model(f, verbose=False, conf=0.25, device=0)[0]
        raw = [list(b) for b in r.boxes.xyxy.tolist()]
        if not raw:
            continue
        ref = P.refine_boxes(img, raw)
        for b, rb in zip(raw, ref):
            bw, bh = b[2] - b[0], b[3] - b[1]
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            ex = int(bw * 0.35) + 6
            rx1, ry1 = max(0, int(cx - bw / 2 - ex)), max(0, int(cy - bh / 2 - ex))
            rx2, ry2 = min(W, int(cx + bw / 2 + ex)), min(H, int(cy + bh / 2 + ex))
            patch = img[ry1:ry2, rx1:rx2]
            if patch.shape[0] < 20 or patch.shape[1] < 20:
                continue
            g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            g = cv2.GaussianBlur(g, (7, 7), 1.5)
            circles = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=patch.shape[0] * 0.6,
                                       param1=80, param2=22,
                                       minRadius=int(bw * 0.25), maxRadius=int(bw * 0.75))
            if circles is None:
                continue
            cs = np.round(circles[0]).astype(int)
            # 取离框中心最近的圆
            best = min(cs, key=lambda t: abs(t[0] + rx1 - cx) + abs(t[1] + ry1 - cy))
            gcx, gcy = best[0] + rx1, best[1] + ry1
            rows.append((cy, rb[0] + rb[2] - 2, 0, 0, 0))
            rows[-1] = ((rb[0] + rb[2]) / 2 - gcx, (rb[1] + rb[3]) / 2 - gcy,
                        (b[0] + b[2]) / 2 - gcx, (b[1] + b[3]) / 2 - gcy, cy)

arr = np.array(rows)
print(f"Hough 找到圆心的样本: {len(arr)}\n")
print(f"{'区域':<14}{'框数':<6}{'吸附框 dx':<12}{'dy':<10}{'模长':<10}{'原始框 模长':<12}")
print("-" * 66)
for lo, hi, name in [(0, 180, "上"), (180, 300, "中上"), (300, 420, "中下"), (420, 720, "下")]:
    m = (arr[:, 4] >= lo) & (arr[:, 4] < hi)
    if m.sum() == 0:
        continue
    d1 = np.hypot(arr[m, 0], arr[m, 1])
    d2 = np.hypot(arr[m, 2], arr[m, 3])
    print(f"{name:<14}{int(m.sum()):<6}{arr[m,0].mean():+7.1f}  {arr[m,1].mean():+7.1f}  "
          f"{d1.mean():7.1f}  {d2.mean():9.1f}")
print("-" * 66)
d1 = np.hypot(arr[:, 0], arr[:, 1])
d2 = np.hypot(arr[:, 2], arr[:, 3])
print(f"{'全部':<14}{len(arr):<6}{arr[:,0].mean():+7.1f}  {arr[:,1].mean():+7.1f}  "
      f"{d1.mean():7.1f}  {d2.mean():9.1f}")
