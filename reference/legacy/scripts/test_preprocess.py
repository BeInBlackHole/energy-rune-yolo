"""
对比"推理前做图像预处理"对检测效果的影响。
注意：模型是在原始帧上训练的，任何预处理都会造成域偏移。
指标：检出数、平均置信度、F1(框住发光)。
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, r"D:\yolo\scripts")
from ultralytics import YOLO

FR = r"D:\datasets\energy_rune\frames"
model = YOLO(r"D:\yolo-runs\energy_blade_v6\weights\best.pt")


def f_raw(img):
    return img


def f_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def f_tophat(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    th = cv2.normalize(th, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)


def f_sharpen(img):
    blur = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.addWeighted(img, 1.6, blur, -0.6, 0)


def f_open_close(img):
    """形态学开闭：去小噪点 + 补小孔。"""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    out = cv2.morphologyEx(img, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, k)


FUNCS = [("raw", f_raw), ("CLAHE", f_clahe), ("tophat", f_tophat),
         ("sharpen", f_sharpen), ("open+close", f_open_close)]


def bright(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0].astype(np.int16), hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)
    return ((v > 190) & (s > 110)).astype(np.uint8)


def glowf1(mask, box, win=2.6):
    H, W = mask.shape[:2]
    x1, y1, x2, y2 = [int(round(t)) for t in box]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    rx1 = max(0, int(cx - bw * win / 2)); ry1 = max(0, int(cy - bh * win / 2))
    rx2 = min(W, int(cx + bw * win / 2)); ry2 = min(H, int(cy + bh * win / 2))
    local = int(mask[ry1:ry2, rx1:rx2].sum())
    if local < 100:
        return None
    ix1, iy1 = max(0, x1), max(0, y1); ix2, iy2 = min(W, x2), min(H, y2)
    ins = int(mask[iy1:iy2, ix1:ix2].sum())
    pr = ins / max(1, (ix2 - ix1) * (iy2 - iy1)); rc = min(1.0, ins / local)
    return 2 * pr * rc / (pr + rc) if pr + rc else 0


files = []
for c in ["01", "04", "07", "11", "12", "15"]:
    files += sorted(glob.glob(os.path.join(FR, f"*_c{c}_*.jpg")))[::6]
print(f"测试帧 {len(files)}\n")
print(f"{'预处理':<14}{'检出框':<8}{'平均conf':<10}{'F1(发光)'}")
print("-" * 44)
for name, fn in FUNCS:
    n_box = 0; confs = []; f1s = []
    for f in files:
        img = cv2.imread(f)
        if img is None:
            continue
        mask = bright(img)          # 统一用原图的发光区域做真值基准
        proc = fn(img)
        r = model(proc, verbose=False, conf=0.25, device=0)[0]
        for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            n_box += 1; confs.append(float(c))
            s = glowf1(mask, b)
            if s is not None:
                f1s.append(s)
    print(f"{name:<14}{n_box:<8}{np.mean(confs) if confs else 0:<10.3f}{np.mean(f1s) if f1s else 0:.3f}")
