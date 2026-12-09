"""按框的水平位置统计输出框相对标注的偏移与 IoU。"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, r"D:\yolo\scripts")
import predict as P
from ultralytics import YOLO

FRAMES = r"D:\datasets\energy_rune\frames"
LABELS = r"D:\datasets\energy_rune\labels"
model = YOLO(r"D:\yolo-runs\energy_blade_v3\weights\best.pt")


def load_gt(base, W, H):
    p = os.path.join(LABELS, base + ".txt")
    out = []
    if not os.path.exists(p):
        return out
    for line in open(p):
        t = line.split()
        if len(t) != 5:
            continue
        cx, cy, w, h = [float(v) for v in t[1:]]
        out.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    return out


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


for tag, mode in (("原始框", "none"), ("质心校正", "centroid")):
    rows = []
    for c in ["01", "04", "07", "11", "12", "16"]:
        for f in sorted(glob.glob(os.path.join(FRAMES, f"*_c{c}_*.jpg"))):
            lp = os.path.join(LABELS, os.path.splitext(os.path.basename(f))[0] + ".txt")
            if not os.path.exists(lp):
                continue
            img = cv2.imread(f)
            H, W = img.shape[:2]
            gt = load_gt(os.path.splitext(os.path.basename(f))[0], W, H)
            r = model(f, verbose=False, conf=0.25, device=0)[0]
            boxes = [list(b) for b in r.boxes.xyxy.tolist()]
            if mode != "none" and boxes:
                boxes = P.refine_boxes(img, boxes, mode=mode)
            used = set()
            for b in boxes:
                best, bi = 0.0, -1
                for i, g in enumerate(gt):
                    if i in used:
                        continue
                    v = iou(b, g)
                    if v > best:
                        best, bi = v, i
                if best >= 0.2 and bi >= 0:
                    used.add(bi)
                    g = gt[bi]
                    rows.append(((g[0] + g[2]) / 2, (b[0] + b[2]) / 2 - (g[0] + g[2]) / 2,
                                 (b[1] + b[3]) / 2 - (g[1] + g[3]) / 2, iou(b, g)))
    a = np.array(rows)
    print(f"\n=== {tag}  匹配 {len(a)} ===")
    print(f"{'x 区间':<16}{'框数':<6}{'dx':<10}{'偏移模长':<10}{'IoU'}")
    print("-" * 52)
    for lo, hi, nm in [(0, 320, "左"), (320, 640, "中左"),
                       (640, 960, "中右"), (960, 1280, "右")]:
        m = (a[:, 0] >= lo) & (a[:, 0] < hi)
        if m.sum() == 0:
            continue
        print(f"{nm} {lo}-{hi:<6}{int(m.sum()):<6}{a[m,1].mean():+7.1f}  "
              f"{np.hypot(a[m,1],a[m,2]).mean():8.1f}  {a[m,3].mean():.3f}")
