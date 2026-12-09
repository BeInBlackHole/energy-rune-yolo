"""
只修正"框内几乎无发光"的离群标注：把框中心对到最近的发光环，尺寸保持。
其余框一律不动。修改前自动备份。
"""
import glob
import os
import shutil
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, r"D:\yolo\scripts")
import predict as P
from ultralytics import YOLO  # noqa: F401

FR = r"D:\datasets\energy_rune\frames2"
LB = r"D:\datasets\energy_rune\labels2"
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
    x1, y1, x2, y2 = box
    bw, bh = x2-x1, y2-y1
    cx, cy = (x1+x2)/2, (y1+y2)/2
    pad = max(bw, bh) * (win-1)/2
    wide = [cx-bw/2-pad, cy-bh/2-pad, cx+bw/2+pad, cy+bh/2+pad]
    return P.find_ring_near(img, wide, win=1.0)


def main():
    dry = "--dry-run" in sys.argv
    changed_files = {}
    n_fix = n_try = 0
    for p in sorted(glob.glob(os.path.join(LB, "*.txt"))):
        if os.path.getsize(p) == 0:
            continue
        base = os.path.splitext(os.path.basename(p))[0]
        img = cv2.imread(os.path.join(FR, base + ".jpg"))
        if img is None:
            continue
        H, W = img.shape[:2]
        lines = [l.split() for l in open(p) if l.strip()]
        out, touched = [], False
        for t in lines:
            if len(t) != 5:
                continue
            c = int(float(t[0])); cx, cy, w, h = map(float, t[1:])
            box = [(cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H]
            if glow_frac(img, box, W, H) < TH:
                n_try += 1
                rb = find_ring_wide(img, box)
                if rb is not None:
                    ncx = (rb[0]+rb[2])/2 / W
                    ncy = (rb[1]+rb[3])/2 / H
                    nw, nh = abs(rb[2]-rb[0])/W, abs(rb[3]-rb[1])/H
                    cx, cy, w, h = ncx, ncy, nw, nh
                    n_fix += 1
                    touched = True
            out.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        if touched:
            changed_files[p] = out

    print(f"检查 {len(changed_files)} 个文件有改动；待校正框 {n_try}，成功 {n_fix}")
    if dry:
        print("dry-run，未写文件")
        return

    stamp = time.strftime("%Y%m%d_%H%M%S")
    bak = f"{LB}_backup_{stamp}"
    shutil.copytree(LB, bak)
    print("备份 ->", bak)
    for p, lines in changed_files.items():
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    print(f"已改写 {len(changed_files)} 个标注文件")


if __name__ == "__main__":
    main()
