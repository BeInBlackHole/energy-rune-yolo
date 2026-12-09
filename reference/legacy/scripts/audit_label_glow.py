"""
检查标注框内是否真的有"发光"。框在暗盘上 = 标错，会教坏模型。
指标：框内 LED 级别高亮像素占比。
"""
import glob
import os
import collections

import cv2
import numpy as np

FR = r"D:\datasets\energy_rune\frames2"
LB = r"D:\datasets\energy_rune\labels2"

rows = []
for p in sorted(glob.glob(os.path.join(LB, "*.txt"))):
    if os.path.getsize(p) == 0:
        continue
    base = os.path.splitext(os.path.basename(p))[0]
    img = cv2.imread(os.path.join(FR, base + ".jpg"))
    if img is None:
        continue
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.int16)
    v = hsv[:, :, 2].astype(np.int16)
    led = ((v > 205) & (s > 135)).astype(np.uint8)
    for line in open(p):
        t = line.split()
        if len(t) != 5:
            continue
        c = int(float(t[0])); cx, cy, w, h = map(float, t[1:])
        x1, y1 = int((cx - w/2)*W), int((cy - h/2)*H)
        x2, y2 = int((cx + w/2)*W), int((cy + h/2)*H)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        area = (x2-x1)*(y2-y1)
        frac = led[y1:y2, x1:x2].sum() / area
        rows.append((base, c, frac, w*W, h*H))

fr = np.array([r[2] for r in rows])
print(f"总框数 {len(rows)}")
print(f"框内 LED 高亮占比：最小 {fr.min():.3f}  p10 {np.percentile(fr,10):.3f}  中位 {np.median(fr):.3f}  p90 {np.percentile(fr,90):.3f}")

th = 0.05
bad = [r for r in rows if r[2] < th]
print(f"\n高亮占比 < {th} 的框（疑似画在暗盘上）：{len(bad)} / {len(rows)} ({100*len(bad)/len(rows):.1f}%)")
per = collections.Counter(r[0].split('_')[1][1:] for r in bad)
if bad:
    print("  按片段:", dict(sorted(per.items())))
    print(f"  {'帧':<26}{'类别':<5}{'高亮占比':<10}")
    for b, c, f_, w, h in sorted(bad, key=lambda t: t[2])[:15]:
        print(f"  {b:<26}{c:<5}{f_:<10.3f}")
    if len(bad) > 15:
        print(f"  ... 还有 {len(bad)-15} 个")
