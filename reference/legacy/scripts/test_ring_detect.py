"""
全图检测发光 LED 圆环（不依赖检测框的位置），与模型框对比。
思路：圆环是亮+高饱和的环状结构，半径范围有限，可用 Hough 直接find。
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, r"D:\yolo\scripts")
import config  # noqa: E402
from ultralytics import YOLO  # noqa: E402

FR = r"D:\datasets\energy_rune\frames"
OUT = r"D:\yolo-runs\ring_detect.jpg"
model = YOLO(str(config.BLADE_MODEL))


def find_rings(img, rmin=26, rmax=58):
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0].astype(np.int16), hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)
    # 只在高亮高饱和区域检测，减少背景纹理误检
    mask = ((v > 150) & (s > 100)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    gray = cv2.GaussianBlur(mask, (7, 7), 1.5)
    cs = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=rmin * 2,
                          param1=90, param2=26, minRadius=rmin, maxRadius=rmax)
    if cs is None:
        return []
    out = []
    for x, y, r in np.round(cs[0]).astype(int):
        if not (r <= x < W - r and r <= y < H - r):
            continue
        # 环上采样：环带内应有较多高亮像素
        yy, xx = np.ogrid[max(0, y - r):min(H, y + r), max(0, x - r):min(W, x + r)]
        d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
        band = (d > r * 0.62) & (d < r * 1.02)
        sub = (v[max(0, y - r):min(H, y + r), max(0, x - r):min(W, x + r)] > 150)
        if band.sum() == 0:
            continue
        fill = sub[band].mean()
        if fill < 0.45:
            continue
        out.append((x, y, r, fill))
    out.sort(key=lambda t: -t[3])
    return out[:6]


picks = []
for c in ["04", "11", "12", "15"]:
    g = sorted(glob.glob(os.path.join(FR, f"*_c{c}_*.jpg")))
    picks.append(g[len(g) // 2])

tiles = []
for f in picks:
    img = cv2.imread(f)
    rings = find_rings(img)
    r = model(f, verbose=False, conf=0.3, device=0)[0]
    vis = img.copy()
    for b in r.boxes.xyxy.tolist():
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 2)
    for x, y, rad, fill in rings:
        cv2.circle(vis, (int(x), int(y)), int(rad), (255, 0, 255), 2)
        cv2.drawMarker(vis, (int(x), int(y)), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
    cv2.putText(vis, f"{os.path.basename(f)[:9]} green=model magenta=ring({len(rings)})",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    tiles.append(cv2.resize(vis, (900, 506)))
    print(f"{os.path.basename(f)}: model {len(r.boxes)} 个框, 圆环检测 {len(rings)} 个")
    for x, y, rad, fill in rings:
        print(f"    环 ({x},{y}) r={rad} 环带填充 {fill:.2f}")

cv2.imwrite(OUT, np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])
print("saved", OUT)
