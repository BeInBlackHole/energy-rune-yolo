"""
按框的垂直位置统计"标注框中心 -> 真实发光质心"的偏移，检验下半部分是否偏得更厉害。
"""
import glob
import os

import cv2
import numpy as np

FRAMES = r"D:\datasets\energy_rune\frames"
LABELS = r"D:\datasets\energy_rune\labels"
OUT = r"D:\yolo-runs\offset_by_y.jpg"
BLUE_CLIPS = {"01", "02", "04", "05", "10", "11", "13", "14"}


def glow_centroid(img, x1, y1, x2, y2, is_blue, win=2.0, v_th=200, s_th=120):
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0].astype(np.int16), hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)
    bright = (v > v_th) & (s > s_th)
    m = (bright & (h >= 100) & (h <= 142)) if is_blue else (bright & ((h <= 12) | (h >= 168)))
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    rx1, ry1 = int(max(0, cx - bw * win / 2)), int(max(0, cy - bh * win / 2))
    rx2, ry2 = int(min(W, cx + bw * win / 2)), int(min(H, cy + bh * win / 2))
    sub = m[ry1:ry2, rx1:rx2]
    if sub.sum() < 60:
        return None
    ys, xs = np.nonzero(sub)
    return xs.mean() + rx1, ys.mean() + ry1


rows = []
for lf in sorted(glob.glob(os.path.join(LABELS, "*.txt"))):
    base = os.path.splitext(os.path.basename(lf))[0]
    fp = os.path.join(FRAMES, base + ".jpg")
    if not os.path.exists(fp) or os.path.getsize(lf) == 0:
        continue
    clip = base.split("_")[1][1:]
    img = cv2.imread(fp)
    H, W = img.shape[:2]
    for line in open(lf):
        t = line.split()
        if len(t) != 5:
            continue
        cx, cy, w, h = [float(v) for v in t[1:]]
        x1, y1 = (cx - w / 2) * W, (cy - h / 2) * H
        x2, y2 = (cx + w / 2) * W, (cy + h / 2) * H
        g = glow_centroid(img, x1, y1, x2, y2, clip in BLUE_CLIPS)
        if g is None:
            continue
        rows.append(((y1 + y2) / 2, g[0] - (x1 + x2) / 2, g[1] - (y1 + y2) / 2, (y2 - y1)))

r = np.array(rows)
print(f"样本 {len(r)} 个框\n")

bins = [(0, 180, "上 (y<180)"), (180, 300, "中上 (180-300)"),
        (300, 420, "中下 (300-420)"), (420, 720, "下 (y>420)")]
print(f"{'区域':<16}{'框数':<6}{'dx 均值':<12}{'dy 均值':<12}{'偏移模长':<12}")
print("-" * 60)
for lo, hi, name in bins:
    m = (r[:, 0] >= lo) & (r[:, 0] < hi)
    if m.sum() == 0:
        continue
    dx, dy = r[m, 1], r[m, 2]
    print(f"{name:<16}{int(m.sum()):<6}{dx.mean():+8.1f} px {dy.mean():+8.1f} px {np.hypot(dx, dy).mean():8.1f} px")

# 画散点：横轴 dy，纵轴 框中心 y
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
axs[0].scatter(r[:, 2], r[:, 0], s=8, alpha=0.6, c=r[:, 0], cmap="viridis")
axs[0].axvline(0, color="r", lw=1)
axs[0].set_xlabel("dy (发光质心 - 标注中心, px)")
axs[0].set_ylabel("框中心 y (px)")
axs[0].set_title("垂直偏移 vs 位置")
axs[0].invert_yaxis()

axs[1].scatter(r[:, 1], r[:, 0], s=8, alpha=0.6, c=r[:, 0], cmap="viridis")
axs[1].axvline(0, color="r", lw=1)
axs[1].set_xlabel("dx (px)")
axs[1].set_ylabel("框中心 y (px)")
axs[1].set_title("水平偏移 vs 位置")
axs[1].invert_yaxis()
plt.tight_layout()
plt.savefig(OUT, dpi=110)
print("\n图 ->", OUT)
