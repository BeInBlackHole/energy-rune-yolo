import cv2
import numpy as np
from ultralytics import YOLO

VID = r"C:\Users\Beinblackhole\AppData\Local\Temp\11_c4ad4cce8031e80b83fc01cd853ef32e_f000000-000397 (1).mp4"
model = YOLO(r"D:\yolo-runs\energy_blade_v3\weights\best.pt")

cap = cv2.VideoCapture(VID)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
missed = []
best_maxconf = []
tiles = []
i = 0
while True:
    ok, img = cap.read()
    if not ok:
        break
    r = model(img, verbose=False, conf=0.25, device=0)[0]
    n = len(r.boxes)
    mc = max([float(c) for c in r.boxes.conf], default=0.0)
    best_maxconf.append(mc)
    if n == 0:
        missed.append(i)
        if len(tiles) < 3:
            v = img.copy()
            cv2.putText(v, f"f{i} no det", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            tiles.append(cv2.resize(v, (760, 428)))
    i += 1
cap.release()

print(f"总帧 {i}  漏检帧 {len(missed)}  比例 {100*len(missed)/max(i,1):.1f}%")
print("漏检帧号:", missed[:40], "..." if len(missed) > 40 else "")
# 连续段
if missed:
    runs, s = [], missed[0]
    prev = missed[0]
    for m in missed[1:]:
        if m != prev + 1:
            runs.append((s, prev))
            s = m
        prev = m
    runs.append((s, prev))
    print("连续漏检段:", runs)

mc = np.array(best_maxconf)
print(f"最高置信度分布: 中位 {np.median(mc):.2f}  <0.25 的帧 {int((mc < 0.25).sum())}  0 的帧 {int((mc == 0).sum())}")

if tiles:
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(r"D:\yolo-runs\clip11_missed.jpg", np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("漏检示例图 -> D:\\yolo-runs\\clip11_missed.jpg")
