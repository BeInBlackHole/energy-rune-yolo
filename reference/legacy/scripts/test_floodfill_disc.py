"""
借鉴 vision_tutorial 的漫水法思路：
  1) HSV 提取 LED 颜色
  2) 开运算打散粘连
  3) 漫水填充，把"只有一层轮廓"的细长结构（灯臂流光、外圈噪点）填掉
  4) 剩下的连通域 = 扇叶盘，取中心与半径

与现有 Hough 圆检测对比：看谁的中心更贴近标注框（标注是人工标的，可作为参考）。
"""
import glob
import os

import cv2
import numpy as np

FR = r"D:\datasets\energy_rune\frames2"
LB = r"D:\datasets\energy_rune\labels2"
BLUE_CLIPS = {"01", "02", "04", "05", "10", "11", "13", "14"}


def led_mask(img, is_blue):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0].astype(np.int16), hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)
    bright = (v > 150) & (s > 90)
    if is_blue:
        m = bright & (h >= 100) & (h <= 145)
    else:
        m = bright & ((h <= 12) | (h >= 168))
    return (m.astype(np.uint8)) * 255


def remove_thin_blobs(binary, open_k=3, flood_seed_val=128):
    """开运算 + 漫水：把细长/单层轮廓的连通域去掉。"""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    op = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    # 逐连通域判断"细长程度"：用面积 / 最小外接圆面积 判定
    n, lab, stats, cents = cv2.connectedComponentsWithStats(op, 8)
    keep = np.zeros_like(op)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 200:
            continue
        mask_i = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(mask_i, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        (cx, cy), rad = cv2.minEnclosingCircle(cnts[0])
        circle_area = np.pi * rad * rad + 1e-6
        fill = area / circle_area          # 圆的填充率接近 1，细长条很小
        if fill < 0.45:                    # 细长结构（灯臂）丢弃
            continue
        keep[lab == i] = 255
    return keep


def find_discs(img, is_blue):
    m = led_mask(img, is_blue)
    clean = remove_thin_blobs(m)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(clean, 8)
    out = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 400:
            continue
        x, y = cents[i]
        rad = np.sqrt(area / np.pi)
        out.append((x, y, rad, area))
    out.sort(key=lambda t: -t[3])
    return out


def load_gt(base, W, H):
    p = os.path.join(LB, base + ".txt")
    res = []
    if not os.path.exists(p):
        return res
    for line in open(p):
        t = line.split()
        if len(t) != 5:
            continue
        c = int(float(t[0])); cx, cy, w, h = map(float, t[1:])
        res.append(((cx)*W, cy*H, w*W, h*H))
    return res


files = []
for c in ["01", "04", "07", "11", "12", "15", "16"]:
    files += sorted(glob.glob(os.path.join(FR, f"*_c{c}_*.jpg")))[::8]

hit = miss = 0
dists = []
for f in files:
    base = os.path.splitext(os.path.basename(f))[0]
    clip = base.split("_")[1][1:]
    img = cv2.imread(f)
    if img is None:
        continue
    discs = find_discs(img, clip in BLUE_CLIPS)
    for gx, gy, gw, gh in load_gt(base, 1280, 720):
        best = None
        for x, y, r, a in discs:
            d = np.hypot(x - gx, y - gy)
            if best is None or d < best[0]:
                best = (d, x, y, r)
        if best is not None and best[0] < max(gw, gh) * 0.8:
            hit += 1
            dists.append(best[0])
        else:
            miss += 1

d = np.array(dists) if dists else np.array([0])
print(f"测试帧 {len(files)}   标注框 {hit+miss}")
print(f"附近找到扇叶盘: {hit} ({100*hit/max(hit+miss,1):.0f}%)")
print(f"盘中心与标注中心距离: 中位 {np.median(d):.1f} px  均值 {d.mean():.1f}  p90 {np.percentile(d,90):.1f}")
