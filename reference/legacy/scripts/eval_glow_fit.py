"""
客观评价三种框（原始/质心/圆拟合）对"发光区域"的贴合程度。

指标（不依赖标注）:
  P = 框内高亮像素 / 框面积          -> 框内有多少是发光（纯度）
  R = 框内高亮像素 / 附近高亮总数     -> 附近发光有多少被框住（覆盖）
  F1 = 2PR/(P+R)
附近 = 以框中心为中心、2.6 倍框大小的区域。
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, r"D:\yolo\scripts")
import predict as P  # noqa: E402
from ultralytics import YOLO  # noqa: E402

FRAMES = r"D:\datasets\energy_rune\frames"
CLIPS = {"01", "02", "04", "05", "10", "11", "13", "14"}  # 蓝方
model = YOLO(r"D:\yolo-runs\energy_blade_v3\weights\best.pt")


def bright(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0].astype(np.int16), hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)
    return ((v > 190) & (s > 110)).astype(np.uint8)


def score(mask, box, win=2.6):
    H, W = mask.shape[:2]
    x1, y1, x2, y2 = [int(round(t)) for t in box]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    rx1 = max(0, int(cx - bw * win / 2)); ry1 = max(0, int(cy - bh * win / 2))
    rx2 = min(W, int(cx + bw * win / 2)); ry2 = min(H, int(cy + bh * win / 2))
    local = int(mask[ry1:ry2, rx1:rx2].sum())
    if local < 100:
        return None
    ix1, iy1 = max(0, x1), max(0, y1)
    ix2, iy2 = min(W, x2), min(H, y2)
    inside = int(mask[iy1:iy2, ix1:ix2].sum())
    prec = inside / max(1, (ix2 - ix1) * (iy2 - iy1))
    rec = min(1.0, inside / local)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f1, prec, rec


files = []
for c in ["01", "04", "07", "11", "12", "15", "16"]:
    files += sorted(glob.glob(os.path.join(FRAMES, f"*_c{c}_*.jpg")))[::5]

res = {m: [] for m in ("none", "centroid", "circle")}
for f in files:
    img = cv2.imread(f)
    if img is None:
        continue
    mask = bright(img)
    r = model(f, verbose=False, conf=0.3, device=0)[0]
    raw = [list(b) for b in r.boxes.xyxy.tolist()]
    if not raw:
        continue
    res["none"] += [s for b in raw if (s := score(mask, b))]
    res["centroid"] += [s for b in P.refine_boxes(img, raw, mode="centroid") if (s := score(mask, b))]
    res["circle"] += [s for b in P.refine_boxes(img, raw, mode="circle") if (s := score(mask, b))]

print(f"样本帧 {len(files)}\n")
print(f"{'方式':<12}{'框数':<8}{'F1':<9}{'纯度P':<9}{'覆盖R'}")
print("-" * 46)
for m in ("none", "centroid", "circle"):
    a = np.array(res[m])
    if len(a) == 0:
        continue
    print(f"{m:<12}{len(a):<8}{a[:,0].mean():<9.3f}{a[:,1].mean():<9.3f}{a[:,2].mean():.3f}")
