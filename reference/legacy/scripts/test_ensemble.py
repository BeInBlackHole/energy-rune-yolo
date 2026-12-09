"""
多模型集成（简化 WBF）：合并 v8 / v10 / v11 的检测结果，看能否超过单模型。
不依赖 pycocotools，用 IoU 匹配统计 P/R/F1 与各 IoU 阈值下的召回，作为 mAP50-95 的近似。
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
VAL_CLIPS = {"04", "12", "16"}
MODELS = {
    "v8": r"D:\yolo-runs\energy_blade_v8_2cls\weights\best.pt",
    "v10": r"D:\yolo-runs\energy_blade_v10_2cls\weights\best.pt",
    "v11": r"D:\yolo-runs\energy_blade_v11\weights\best.pt",
}
IOU_MERGE = 0.55


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua > 0 else 0.0


def nms(boxes, thr=0.5):
    """同类别 NMS，boxes: [(cls, conf, xyxy)]"""
    out = []
    for c in {b[0] for b in boxes}:
        cur = sorted([b for b in boxes if b[0] == c], key=lambda t: -t[1])
        keep = []
        for b in cur:
            if all(iou(b[2], k[2]) < thr for k in keep):
                keep.append(b)
        out += keep
    return out


def wbf(boxes, iou_thr=IOU_MERGE):
    """按类别把 IoU 高的框聚成簇，坐标按置信度加权平均，分数取簇内均值×模型数归一。"""
    clusters = []
    for c in {b[0] for b in boxes}:
        cur = sorted([b for b in boxes if b[0] == c], key=lambda t: -t[1])
        used = [False]*len(cur)
        for i, b in enumerate(cur):
            if used[i]:
                continue
            group = [b]; used[i] = True
            for j in range(i+1, len(cur)):
                if not used[j] and iou(b[2], cur[j][2]) >= iou_thr:
                    group.append(cur[j]); used[j] = True
            ws = np.array([g[1] for g in group])
            xy = np.array([g[2] for g in group])
            merged = (xy * ws[:, None]).sum(0) / ws.sum()
            score = float(min(1.0, ws.mean() * (1 + 0.25*(len(group)-1))))
            clusters.append((c, score, merged))
    return clusters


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
        out.append((c, [(cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H]))
    return out


def evaluate(dets_per_img, gts_per_img, thr_conf=0.25):
    tp = fp = fn = 0
    ious = []
    rec_at = {t: [0, 0] for t in (0.5, 0.6, 0.7, 0.8, 0.9)}
    for dets, gts in zip(dets_per_img, gts_per_img):
        dets = [d for d in dets if d[1] >= thr_conf]
        used = [False]*len(gts)
        for c, s, b in sorted(dets, key=lambda t: -t[1]):
            best, bi = 0.0, -1
            for i, (gc, gb) in enumerate(gts):
                if used[i] or gc != c:
                    continue
                v = iou(b, gb)
                if v > best:
                    best, bi = v, i
            if best >= 0.5 and bi >= 0:
                used[bi] = True; tp += 1; ious.append(best)
                for t in rec_at:
                    if best >= t:
                        rec_at[t][0] += 1
            else:
                fp += 1
        fn += used.count(False)
        for t in rec_at:
            rec_at[t][1] += len(gts)
    P = tp/(tp+fp) if tp+fp else 0
    R = tp/(tp+fn) if tp+fn else 0
    F1 = 2*P*R/(P+R) if P+R else 0
    approx = np.mean([rec_at[t][0]/max(rec_at[t][1], 1) for t in rec_at])
    return P, R, F1, (np.mean(ious) if ious else 0), approx


files = []
for c in VAL_CLIPS:
    files += sorted(glob.glob(os.path.join(FR, f"*_c{c}_*.jpg")))
print(f"验证帧 {len(files)}")

models = {k: YOLO(v) for k, v in MODELS.items()}
all_dets = {k: [] for k in MODELS}
all_dets["ensemble"] = []
gts_all = []

for f in files:
    base = os.path.splitext(os.path.basename(f))[0]
    img = cv2.imread(f)
    if img is None:
        continue
    H, W = img.shape[:2]
    gts_all.append(load_gt(base, W, H))
    pooled = []
    for k, m in models.items():
        r = m(f, verbose=False, conf=0.15, device=0)[0]
        dets = [(int(c), float(s), list(b)) for b, s, c in
                zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
        all_dets[k].append(nms(dets, 0.5))
        pooled += dets
    all_dets["ensemble"].append(wbf(pooled))

print(f"\n{'方案':<12}{'P':<8}{'R':<8}{'F1':<8}{'匹配IoU':<10}{'多阈值召回'}")
print("-" * 56)
for k in list(MODELS) + ["ensemble"]:
    P, R, F1, miou, ap = evaluate(all_dets[k], gts_all)
    print(f"{k:<12}{P:<8.3f}{R:<8.3f}{F1:<8.3f}{miou:<10.3f}{ap:.3f}")
