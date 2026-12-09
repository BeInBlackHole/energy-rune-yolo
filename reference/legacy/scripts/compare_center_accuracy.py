"""
对比三种"框中心"的精度（相对人工标注的中心）：
  1) v11 检测框中心
  2) pose 模型关键点
  3) 二者取平均
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, r"D:\yolo\scripts")
from ultralytics import YOLO

FR = r"D:\datasets\energy_rune\frames2"
LB = r"D:\datasets\energy_rune\labels2"
VAL = {"04", "12", "16"}

v11 = YOLO(r"D:\yolo-runs\energy_blade_v11\weights\best.pt")
pose = YOLO(r"D:\yolo-runs\energy_v16_pose1kpt\weights\best.pt")


def load_gt(base, W, H):
    p = os.path.join(LB, base + ".txt")
    out = []
    if not os.path.exists(p):
        return out
    for line in open(p):
        t = line.split()
        if len(t) != 5:
            continue
        c = int(float(t[0])); cx, cy, w, h = map(float, t[1:])
        out.append((c, cx * W, cy * H, w * W, h * H))
    return out


files = []
for c in VAL:
    files += sorted(glob.glob(os.path.join(FR, f"*_c{c}_*.jpg")))

err_box, err_kpt, err_avg = [], [], []
n_box = n_kpt = 0

for f in files:
    base = os.path.splitext(os.path.basename(f))[0]
    img = cv2.imread(f)
    if img is None:
        continue
    H, W = img.shape[:2]
    gts = load_gt(base, W, H)

    rb = v11(f, verbose=False, conf=0.3, device=0)[0]
    rp = pose(f, verbose=False, conf=0.3, device=0)[0]

    box_pts = [(int(c), float(b[0] + b[2]) / 2, float(b[1] + b[3]) / 2)
               for b, c in zip(rb.boxes.xyxy.tolist(), rb.boxes.cls.tolist())]
    kpt_pts = []
    if rp.keypoints is not None and len(rp.keypoints):
        for i, c in enumerate(rp.boxes.cls.tolist()):
            xy = rp.keypoints.xy[i]
            if len(xy):
                kpt_pts.append((int(c), float(xy[0][0]), float(xy[0][1])))

    used = [False] * len(box_pts)
    for c, gx, gy, gw, gh in gts:
        best, bi = 1e9, -1
        for i, (bc, bx, by) in enumerate(box_pts):
            if used[i] or bc != c:
                continue
            d = np.hypot(bx - gx, by - gy)
            if d < best:
                best, bi = d, i
        if bi >= 0 and best < 60:
            used[bi] = True
            err_box.append(best); n_box += 1
            cand = [(kc, kx, ky) for kc, kx, ky in kpt_pts if kc == c]
            if cand:
                k = min(cand, key=lambda t: np.hypot(t[1] - gx, t[2] - gy))
                dk = np.hypot(k[1] - gx, k[2] - gy)
                if dk < 60:
                    err_kpt.append(dk); n_kpt += 1
                    err_avg.append(np.hypot((box_pts[bi][1] + k[1]) / 2 - gx,
                                            (box_pts[bi][2] + k[2]) / 2 - gy))

eb, ek, ea = np.array(err_box), np.array(err_kpt), np.array(err_avg)
print(f"匹配框数 {n_box}   其中关键点也命中 {n_kpt}")
print(f"{'方式':<16}{'中心误差 中位':<16}{'均值':<10}{'p90'}")
print("-" * 52)
print(f"{'v11 检测框':<16}{np.median(eb):<16.1f}{eb.mean():<10.1f}{np.percentile(eb,90):.1f}")
print(f"{'pose 关键点':<16}{np.median(ek):<16.1f}{ek.mean():<10.1f}{np.percentile(ek,90):.1f}")
print(f"{'两者平均':<16}{np.median(ea):<16.1f}{ea.mean():<10.1f}{np.percentile(ea,90):.1f}")
