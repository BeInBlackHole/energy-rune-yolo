"""统计某段视频的检出/漏检情况，并把漏检帧拼图输出，用于判断是真漏还是本来就没目标。"""
import argparse

import cv2
import numpy as np
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--model", default=r"D:\yolo-runs\energy_blade_v3\weights\best.pt")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--out", default=r"D:\yolo-runs\missed_check.jpg")
args = ap.parse_args()

model = YOLO(args.model)
cap = cv2.VideoCapture(args.video)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

missed, maxconfs, tiles = [], [], []
i = 0
while True:
    ok, img = cap.read()
    if not ok:
        break
    r = model(img, verbose=False, conf=args.conf, device=0)[0]
    n = len(r.boxes)
    maxconfs.append(max([float(c) for c in r.boxes.conf], default=0.0))
    if n == 0:
        missed.append(i)
        if len(tiles) < 3:
            v = img.copy()
            cv2.putText(v, f"f{i} no det", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            tiles.append(cv2.resize(v, (760, 428)))
    i += 1
cap.release()

print(f"总帧 {i}  有检出 {i-len(missed)} ({100*(i-len(missed))/max(i,1):.0f}%)  无检出 {len(missed)}")
if missed:
    runs, s, prev = [], missed[0], missed[0]
    for m in missed[1:]:
        if m != prev + 1:
            runs.append((s, prev))
            s = m
        prev = m
    runs.append((s, prev))
    print("无检出连续段:", runs)
mc = np.array(maxconfs)
print(f"逐帧最高置信度: 中位 {np.median(mc):.2f}  最小 {mc.min():.2f}  平均 {mc.mean():.2f}")

if tiles:
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(args.out, np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("无检出示例 ->", args.out)
