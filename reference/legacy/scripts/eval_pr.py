"""
在已标注的帧上算真正的 TP/FP/FN，并画出对错。

mAP 只是间接指标；这个脚本按 IoU>=0.5 把预测和标签一对一匹配，
直接告诉你：命中多少、多框了多少、漏了多少。

用法:
    python scripts\\eval_pr.py --clips "05,06"          # 验证片段
    python scripts\\eval_pr.py --clips "01,02,03,04"    # 训练片段（对比过拟合）
    python scripts\\eval_pr.py --clips "05,06" --conf 0.4 --save-vis
"""
import argparse
import glob
import os

import cv2
import numpy as np

from ultralytics import YOLO

FRAMES = r"D:\datasets\energy_rune\frames"
LABELS = r"D:\datasets\energy_rune\labels"
DEFAULT_MODEL = r"D:\yolo-runs\energy_blade_v2\weights\best.pt"
OUT = r"D:\yolo-runs\eval_pr"


def load_gt(base, W, H):
    p = os.path.join(LABELS, base + ".txt")
    out = []
    if not os.path.exists(p):
        return out
    with open(p) as f:
        for line in f:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--clips", default="05,06")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--save-vis", action="store_true")
    args = ap.parse_args()

    clips = [c.strip() for c in args.clips.split(",") if c.strip()]
    files = []
    for c in clips:
        files += sorted(glob.glob(os.path.join(FRAMES, f"*_c{c}_*.jpg")))
    labeled = []
    for f in files:
        lp = os.path.join(LABELS, os.path.splitext(os.path.basename(f))[0] + ".txt")
        if os.path.exists(lp) and os.path.getsize(lp) > 0:
            labeled.append(f)
    files = labeled

    model = YOLO(args.model)
    TP = FP = FN = 0
    per_clip = {}
    frames_with_miss = 0
    vis_dir = os.path.join(OUT, "vis")
    if args.save_vis:
        os.makedirs(vis_dir, exist_ok=True)
        saved = 0

    for f in files:
        base = os.path.splitext(os.path.basename(f))[0]
        clip = base.split("_")[1][1:]
        img = cv2.imread(f)
        H, W = img.shape[:2]
        gt = load_gt(base, W, H)
        r = model(f, verbose=False, conf=args.conf, device=0)[0]
        preds = [b.xyxy[0].tolist() for b in r.boxes]

        matched_gt = [False] * len(gt)
        tps = []
        fps = []
        for pr in sorted(preds, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
            best, bi = 0.0, -1
            for i, g in enumerate(gt):
                if matched_gt[i]:
                    continue
                v = iou(pr, g)
                if v > best:
                    best, bi = v, i
            if best >= args.iou and bi >= 0:
                matched_gt[bi] = True
                tps.append(pr)
            else:
                fps.append(pr)
        fns = [gt[i] for i, m in enumerate(matched_gt) if not m]

        TP += len(tps); FP += len(fps); FN += len(fns)
        d = per_clip.setdefault(clip, [0, 0, 0, 0])
        d[0] += len(tps); d[1] += len(fps); d[2] += len(fns); d[3] += 1
        if fns:
            frames_with_miss += 1

        if args.save_vis and (fps or fns) and saved < 6:
            for g in gt:
                cv2.rectangle(img, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 255, 255), 2)
            for b in tps:
                cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 3)
            for b in fps:
                cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 3)
            for g in fns:
                cv2.rectangle(img, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (255, 0, 255), 3)
            cv2.imwrite(os.path.join(vis_dir, f"{base}.jpg"), img)
            saved += 1

    P = TP / (TP + FP) if TP + FP else 0
    R = TP / (TP + FN) if TP + FN else 0
    F1 = 2 * P * R / (P + R) if P + R else 0

    print(f"model : {args.model}")
    print(f"clips : {clips}   frames: {len(files)}   conf: {args.conf}   IoU: {args.iou}\n")
    print(f"{'clip':<6}{'帧':<6}{'TP':<6}{'FP':<6}{'FN':<6}{'P':<8}{'R':<8}")
    print("-" * 46)
    for c in sorted(per_clip):
        tp, fp, fn, n = per_clip[c]
        p = tp / (tp + fp) if tp + fp else 0
        rr = tp / (tp + fn) if tp + fn else 0
        print(f"{c:<6}{n:<6}{tp:<6}{fp:<6}{fn:<6}{p:<8.3f}{rr:<8.3f}")
    print("-" * 46)
    print(f"\n总计 TP={TP}  FP={FP}  FN={FN}")
    print(f"Precision {P:.3f}   Recall {R:.3f}   F1 {F1:.3f}")
    print(f"漏检帧数 {frames_with_miss}/{len(files)}  ({100*frames_with_miss/len(files):.0f}%)")
    if args.save_vis:
        print(f"\n对错可视化（绿=命中 黄=标签 红=多框 品红=漏检） -> {vis_dir}")


if __name__ == "__main__":
    main()
