"""量 标注框中心 -> Hough 圆环中心 的偏移，给出统一修正量建议。"""
import glob
import os

import cv2
import numpy as np

FRAMES = r"D:\datasets\energy_rune\frames"
LABELS = r"D:\datasets\energy_rune\labels"

rows = []
for lf in sorted(glob.glob(os.path.join(LABELS, "*.txt"))):
    base = os.path.splitext(os.path.basename(lf))[0]
    fp = os.path.join(FRAMES, base + ".jpg")
    if not os.path.exists(fp) or os.path.getsize(lf) == 0:
        continue
    img = cv2.imread(fp)
    H, W = img.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (7, 7), 1.5)
    gts = []
    for line in open(lf):
        t = line.split()
        if len(t) != 5:
            continue
        cx, cy, w, h = [float(v) for v in t[1:]]
        gts.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])

    for g in gts:
        bw, bh = g[2] - g[0], g[3] - g[1]
        cx, cy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
        ex, ey = bw * 0.35, bh * 0.35
        rx1 = max(0, int(cx - bw / 2 - ex)); ry1 = max(0, int(cy - bh / 2 - ey))
        rx2 = min(W, int(cx + bw / 2 + ex)); ry2 = min(H, int(cy + bh / 2 + ey))
        patch = gray[ry1:ry2, rx1:rx2]
        if patch.shape[0] < 30 or patch.shape[1] < 30:
            continue
        cs = cv2.HoughCircles(patch, cv2.HOUGH_GRADIENT, dp=1.2,
                              minDist=max(20, patch.shape[0] * 0.5), param1=80, param2=25,
                              minRadius=int(bw * 0.30), maxRadius=int(bw * 0.60))
        if cs is None:
            continue
        cc = np.round(cs[0]).astype(int)
        best = min(cc, key=lambda t: np.hypot(t[0] + rx1 - cx, t[1] + ry1 - cy))
        gcx, gcy, rad = best[0] + rx1, best[1] + ry1, best[2]
        rows.append((cx, cy, gcx - cx, gcy - cy, rad, bw))

a = np.array(rows)
print(f"成功拟合 {len(a)} 个框\n")
print(f"dx = 圆中心 - 标注中心 : 均值 {a[:,2].mean():+.1f}  中位 {np.median(a[:,2]):+.1f}  std {a[:,2].std():.1f}")
print(f"dy                    : 均值 {a[:,3].mean():+.1f}  中位 {np.median(a[:,3]):+.1f}  std {a[:,3].std():.1f}")
print(f"圆半径 / 标注框宽      : {np.median(a[:,4]/a[:,5]):.2f}  (直径 {2*0.5*np.median(a[:,4]/a[:,5]):.2f} x 框宽)")
print(f"圆直径 px             : 中位 {np.median(a[:,4])*2:.0f}   标注框宽 中位 {np.median(a[:,5]):.0f}")

print("\n按 y 分档:")
for lo, hi, nm in [(0, 220, "上"), (220, 340, "中"), (340, 720, "下")]:
    m = (a[:, 1] >= lo) & (a[:, 1] < hi)
    if m.sum():
        print(f"  {nm}: {int(m.sum())} 个  dx {a[m,2].mean():+5.1f}  dy {a[m,3].mean():+5.1f}")
print("\n按 x 分档:")
for lo, hi, nm in [(0, 640, "左"), (640, 1280, "右")]:
    m = (a[:, 0] >= lo) & (a[:, 0] < hi)
    if m.sum():
        print(f"  {nm}: {int(m.sum())} 个  dx {a[m,2].mean():+5.1f}  dy {a[m,3].mean():+5.1f}")
