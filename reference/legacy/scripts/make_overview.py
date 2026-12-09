"""从 16 个结果视频各取一帧，拼成 4x4 总览图。"""
import glob
import os

import cv2
import numpy as np

ROOT = r"D:\yolo-runs\all_clips"
STATS = {
    "01": (204, 100, 410), "02": (212, 93, 332), "03": (186, 99, 185), "04": (387, 100, 389),
    "05": (291, 100, 299), "06": (182, 100, 364), "07": (425, 100, 860), "08": (228, 99, 225),
    "09": (293, 100, 294), "10": (208, 98, 203), "11": (398, 95, 647), "12": (343, 95, 564),
    "13": (215, 100, 431), "14": (204, 99, 201), "15": (377, 100, 383), "16": (102, 99, 104),
}
tiles = []
for d in sorted(glob.glob(os.path.join(ROOT, "clip*"))):
    clip = os.path.basename(d)[-2:]
    v = os.path.join(d, "annotated.mp4")
    if not os.path.exists(v):
        continue
    cap = cv2.VideoCapture(v)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * 0.45))
    ok, img = cap.read()
    cap.release()
    if not ok:
        continue
    img = cv2.resize(img, (480, 270))
    cv2.rectangle(img, (0, 0), (480, 28), (0, 0, 0), -1)
    fr, rate, obj = STATS.get(clip, (0, 0, 0))
    cv2.putText(img, f"clip{clip}  {fr}f  {rate}%  {obj}obj", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    tiles.append(img)

while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
grid = np.vstack(rows)
out = os.path.join(ROOT, "overview.jpg")
cv2.imwrite(out, grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
print("saved", out, grid.shape)
