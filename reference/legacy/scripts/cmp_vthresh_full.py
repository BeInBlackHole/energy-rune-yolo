import sys

import cv2
import numpy as np

sys.path.insert(0, r"D:\yolo\scripts")
from ultralytics import YOLO
import predict as P

VID = r"C:\Users\Beinblackhole\Desktop\04_4367154008bcb525fd8309ccd5ff58e0_f000904-001290.mp4"
model = YOLO(r"D:\yolo-runs\energy_blade_v2\weights\best.pt")

cap = cv2.VideoCapture(VID)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
picks = list(range(0, total, max(1, total // 40)))

sizes = {200: [], 210: [], 220: []}
for p in picks:
    cap.set(cv2.CAP_PROP_POS_FRAMES, p)
    ok, img = cap.read()
    if not ok:
        continue
    r = model(img, verbose=False, conf=0.3, device=0)[0]
    raw = [list(b) for b in r.boxes.xyxy.tolist()]
    if not raw:
        continue
    for v in sizes:
        ref = P.refine_boxes(img, raw, v_th=v, s_th=120)
        for b in ref:
            sizes[v].append(((b[2] - b[0]), (b[3] - b[1])))
cap.release()

for v, arr in sizes.items():
    a = np.array(arr)
    if len(a) == 0:
        print(f"v>{v}: 无样本")
        continue
    print(f"v>{v}: 框数 {len(a)}  平均 {a[:,0].mean():.1f}x{a[:,1].mean():.1f}  "
          f"中位 {np.median(a[:,0]):.0f}x{np.median(a[:,1]):.0f}  最大 {a[:,0].max():.0f}x{a[:,1].max():.0f}")

a, b, c = np.array(sizes[200]), np.array(sizes[210]), np.array(sizes[220])
if len(a) == len(c) and len(a):
    d = np.abs(a - c)
    print(f"\n200 vs 220: 平均面积差 {d.mean():.1f} px, 最大 {d.max():.1f} px, "
          f"有差异的框 {int((d.sum(1) > 0).sum())}/{len(d)}")
