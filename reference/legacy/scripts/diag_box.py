"""
诊断：预测框相对标注框到底是"偏了"还是"小了"。
输出平均 IoU、宽高比、中心偏移(dx,dy)。
"""
import glob
import os

import cv2
import numpy as np

from ultralytics import YOLO

FRAMES = r"D:\datasets\energy_rune\frames"
LABELS = r"D:\datasets\energy_rune\labels"
MODEL = r"D:\yolo-runs\energy_blade_v2\weights\best.pt"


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


def run(clips, tag):
    model = YOLO(MODEL)
    files = []
    for c in clips:
        files += sorted(glob.glob(os.path.join(FRAMES, f"*_c{c}_*.jpg")))
    files = [f for f in files if os.path.exists(os.path.join(
        LABELS, os.path.splitext(os.path.basename(f))[0] + ".txt"))]

    ious, dw, dh, dx, dy, gt_w, gt_h, pr_w, pr_h = [], [], [], [], [], [], [], [], []
    for f in files:
        base = os.path.splitext(os.path.basename(f))[0]
        img = cv2.imread(f)
        H, W = img.shape[:2]
        gt = load_gt(base, W, H)
        r = model(f, verbose=False, conf=0.25, device=0)[0]
        preds = [b.xyxy[0].tolist() for b in r.boxes]
        used = set()
        for pr in preds:
            best, bi = 0.0, -1
            for i, g in enumerate(gt):
                if i in used:
                    continue
                v = iou(pr, g)
                if v > best:
                    best, bi = v, i
            if best >= 0.3 and bi >= 0:
                used.add(bi)
                g = gt[bi]
                ious.append(best)
                gwp, ghp = g[2] - g[0], g[3] - g[1]
                pwp, php = pr[2] - pr[0], pr[3] - pr[1]
                gt_w.append(gwp); gt_h.append(ghp)
                pr_w.append(pwp); pr_h.append(php)
                dw.append(pwp / gwp); dh.append(php / ghp)
                dx.append((pr[0] + pr[2]) / 2 - (g[0] + g[2]) / 2)
                dy.append((pr[1] + pr[3]) / 2 - (g[1] + g[3]) / 2)

    if not ious:
        print(f"{tag}: 无匹配")
        return
    a = lambda v: np.array(v)
    print(f"\n=== {tag}  匹配框 {len(ious)} 个 ===")
    print(f"平均 IoU      : {a(ious).mean():.3f}   (中位 {np.median(ious):.3f})")
    print(f"标注框 宽/高  : {a(gt_w).mean():.1f} / {a(gt_h).mean():.1f} px")
    print(f"预测框 宽/高  : {a(pr_w).mean():.1f} / {a(pr_h).mean():.1f} px")
    print(f"尺寸比 w/h    : {a(dw).mean():.3f} / {a(dh).mean():.3f}   (<1 说明框偏小)")
    print(f"中心偏移 dx   : {a(dx).mean():+.1f} px  (std {a(dx).std():.1f})")
    print(f"中心偏移 dy   : {a(dy).mean():+.1f} px  (std {a(dy).std():.1f})")
    print(f"偏移模长      : {np.hypot(a(dx), a(dy)).mean():.1f} px")


run(["05", "06"], "验证片段 05,06（未参与训练）")
run(["01", "02"], "训练片段 01,02（已见过）")
