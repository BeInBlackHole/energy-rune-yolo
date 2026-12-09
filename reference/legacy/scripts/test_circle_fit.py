"""对比：质心吸附 vs Hough 圆拟合，看哪个更贴合扇叶盘。"""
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


def circle_box(img, b):
    """在框附近拟合圆，返回圆的外接框；失败返回 None。"""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = b
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    ex = bw * 0.35
    rx1, ry1 = max(0, int(cx - bw / 2 - ex)), max(0, int(cy - bh / 2 - ex))
    rx2, ry2 = min(W, int(cx + bw / 2 + ex)), min(H, int(cy + bh / 2 + ex))
    patch = img[ry1:ry2, rx1:rx2]
    if patch.shape[0] < 30 or patch.shape[1] < 30:
        return None
    g = cv2.GaussianBlur(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), (7, 7), 1.5)
    circles = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2,
                               minDist=patch.shape[0] * 0.5, param1=80, param2=22,
                               minRadius=int(bw * 0.30), maxRadius=int(bw * 0.72))
    if circles is None:
        return None
    cs = np.round(circles[0]).astype(int)
    best = min(cs, key=lambda t: np.hypot(t[0] + rx1 - cx, t[1] + ry1 - cy))
    gcx, gcy, rad = best[0] + rx1, best[1] + ry1, best[2]
    return (gcx - rad, gcy - rad, gcx + rad, gcy + rad)


picks = []
for c in ["12", "16", "04", "11"]:
    g = sorted(glob.glob(os.path.join(FRAMES, f"*_c{c}_*.jpg")))
    picks += g[:2]

tiles = []
ok = tot = 0
for f in picks[:8]:
    img = cv2.imread(f)
    r = model(f, verbose=False, conf=0.25, device=0)[0]
    raw = [list(b) for b in r.boxes.xyxy.tolist()]
    if not raw:
        continue
    ref = P.refine_boxes(img, raw)
    vis = img.copy()
    for b in raw:
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
    for b in ref:
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 2)
    for b in raw:
        tot += 1
        cb = circle_box(img, b)
        if cb:
            ok += 1
            cv2.rectangle(vis, (int(cb[0]), int(cb[1])), (int(cb[2]), int(cb[3])), (255, 0, 255), 3)
    cv2.putText(vis, f"{os.path.basename(f)[:9]} red=raw green=centroid magenta=circle",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    tiles.append(cv2.resize(vis, (760, 428)))

while len(tiles) % 2:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
cv2.imwrite(r"D:\yolo-runs\circle_fit.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
print(f"Hough 成功 {ok}/{tot} = {100*ok/max(tot,1):.0f}%")
print("saved D:\\yolo-runs\\circle_fit.jpg")
