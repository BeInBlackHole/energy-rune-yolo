"""
只对"框内无发光"的离群框做圆环校正，输出前后对比图供人工确认。
不修改原标注。
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, r"D:\yolo\scripts")
import predict as P          # 复用 find_ring_near
from ultralytics import YOLO  # noqa: F401  (predict 模块需要)

FR = r"D:\datasets\energy_rune\frames2"
LB = r"D:\datasets\energy_rune\labels2"
OUT = r"D:\yolo-runs\label_fix_preview.jpg"
TH = 0.05


def glow_frac(img, box, W, H):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 <= x1 or y2 <= y1:
        return 1.0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.int16); v = hsv[:, :, 2].astype(np.int16)
    led = (v > 205) & (s > 135)
    return float(led[y1:y2, x1:x2].mean())


def find_ring_wide(img, box, win=3.2):
    """偏移大时需要更宽的搜索窗口，临时加宽重试。"""
    x1, y1, x2, y2 = box
    bw, bh = x2-x1, y2-y1
    cx, cy = (x1+x2)/2, (y1+y2)/2
    pad = max(bw, bh) * (win-1)/2
    wide = [cx-bw/2-pad, cy-bh/2-pad, cx+bw/2+pad, cy+bh/2+pad]
    return P.find_ring_near(img, wide, win=1.0)


bad = []
for p in sorted(glob.glob(os.path.join(LB, "*.txt"))):
    if os.path.getsize(p) == 0:
        continue
    base = os.path.splitext(os.path.basename(p))[0]
    img = cv2.imread(os.path.join(FR, base + ".jpg"))
    if img is None:
        continue
    H, W = img.shape[:2]
    for li, line in enumerate(open(p)):
        t = line.split()
        if len(t) != 5:
            continue
        c = int(float(t[0])); cx, cy, w, h = map(float, t[1:])
        box = [(cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H]
        if glow_frac(img, box, W, H) < TH:
            bad.append((p, base, li, c, cx, cy, w, h, img, W, H, box))

print(f"待校正框 {len(bad)} 个")

tiles = []
fixed = 0
for p, base, li, c, cx, cy, w, h, img, W, H, box in bad[:8]:
    rb = find_ring_wide(img, box)
    vis = img.copy()
    cv2.rectangle(vis, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 0, 255), 2)  # 红=原框
    if rb is not None:
        fixed += 1
        cv2.rectangle(vis, (int(rb[0]), int(rb[1])), (int(rb[2]), int(rb[3])), (0, 255, 0), 2)  # 绿=校正
        ccx, ccy = (rb[0]+rb[2])/2, (rb[1]+rb[3])/2
    else:
        ccx, ccy = (box[0]+box[2])/2, (box[1]+box[3])/2
    pad = 150
    a, b = int(max(0, ccx-pad)), int(max(0, ccy-pad))
    cc, dd = int(min(W, ccx+pad)), int(min(H, ccy+pad))
    crop = cv2.resize(vis[b:dd, a:cc], (380, 380))
    cv2.rectangle(crop, (0, 0), (380, 22), (0, 0, 0), -1)
    cv2.putText(crop, base[:20] + (" OK" if rb is not None else " 未找到环"),
                (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0) if rb is not None else (0, 0, 255), 1)
    tiles.append(crop)

while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i+4]) for i in range(0, len(tiles), 4)]
cv2.imwrite(OUT, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 93])
print(f"前 8 个中成功找到圆环: {fixed}")
print("预览 ->", OUT)
