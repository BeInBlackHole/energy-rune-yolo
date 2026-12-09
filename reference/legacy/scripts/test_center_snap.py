"""把框中心对到局部发光质心（保持大小），解决框整体偏左上。"""
import sys

import cv2
import numpy as np

sys.path.insert(0, r"D:\yolo\scripts")
from ultralytics import YOLO

VID = r"C:\Users\Beinblackhole\Desktop\04_4367154008bcb525fd8309ccd5ff58e0_f000904-001290.mp4"
MODEL = r"D:\yolo-runs\energy_blade_v3\weights\best.pt"
OUT = r"D:\yolo-runs\center_snap.jpg"


def snap(img, boxes, win=2.0, v_th=200, s_th=120, scale=1.15):
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0].astype(np.int16), hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)
    bright = (v > v_th) & (s > s_th)
    blue = (bright & (h >= 100) & (h <= 142))
    red = (bright & ((h <= 12) | (h >= 168)))
    out = []
    for (x1, y1, x2, y2) in boxes:
        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(W, int(x2)), min(H, int(y2))
        use_blue = blue[iy1:iy2, ix1:ix2].sum() >= red[iy1:iy2, ix1:ix2].sum()
        m = blue if use_blue else red
        rx1, ry1 = int(max(0, cx - bw * win / 2)), int(max(0, cy - bh * win / 2))
        rx2, ry2 = int(min(W, cx + bw * win / 2)), int(min(H, cy + bh * win / 2))
        sub = m[ry1:ry2, rx1:rx2]
        if sub.sum() < 60:
            out.append((x1, y1, x2, y2))
            continue
        ys, xs = np.nonzero(sub)
        ncx, ncy = xs.mean() + rx1, ys.mean() + ry1
        nw, nh = bw * scale, bh * scale
        out.append((ncx - nw / 2, ncy - nh / 2, ncx + nw / 2, ncy + nh / 2))
    return out


model = YOLO(MODEL)
cap = cv2.VideoCapture(VID)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
picks = [int(total * t) for t in (0.05, 0.35, 0.65, 0.9)]
tiles = []
for p in picks:
    cap.set(cv2.CAP_PROP_POS_FRAMES, p)
    ok, img = cap.read()
    if not ok:
        continue
    r = model(img, verbose=False, conf=0.3, device=0)[0]
    raw = [tuple(b) for b in r.boxes.xyxy.tolist()]
    snapped = snap(img, raw)
    vis = img.copy()
    for b in raw:
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
    for b in snapped:
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 3)
    cv2.putText(vis, f"f{p}  red=model  green=center-snap", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    tiles.append(cv2.resize(vis, (860, 484)))
cap.release()
cv2.imwrite(OUT, np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])
print("saved", OUT)
