import cv2
import numpy as np
from ultralytics import YOLO

VID = r"C:\Users\Beinblackhole\AppData\Local\Temp\12_cd80affdc66820687ba39969ce596740_f000801-001143 (1).mp4"
model = YOLO(r"D:\yolo-runs\energy_blade_v3\weights\best.pt")
check = [49, 50, 88, 191, 250, 342]

cap = cv2.VideoCapture(VID)
tiles = []
for f in check:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    if not ok:
        continue
    r = model(img, verbose=False, conf=0.05, device=0)[0]
    confs = [round(float(c), 3) for c in r.boxes.conf]
    print(f"f{f}: conf=0.05 时检出 {len(confs)} 个, 置信度 {confs[:5]}")
    vis = img.copy()
    for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
        col = (0, 255, 0) if c >= 0.25 else (0, 165, 255)
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
        cv2.putText(vis, f"{c:.2f}", (int(b[0]), int(b[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    cv2.putText(vis, f"f{f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    tiles.append(cv2.resize(vis, (760, 428)))
cap.release()

while len(tiles) % 3:
    tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(r"D:\yolo-runs\clip12_lowconf.jpg", np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])
print("saved D:\\yolo-runs\\clip12_lowconf.jpg")
