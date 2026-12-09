import glob, os, cv2, numpy as np
from ultralytics import YOLO

FR = r"D:\datasets\energy_rune\frames"
OUT = r"D:\yolo-runs\demo_glow"
os.makedirs(OUT, exist_ok=True)
model = YOLO(r"D:\yolo-runs\energy_blade\weights\best.pt")

cases = [("01", "good 93%+"), ("12", "weak 63%"), ("15", "weak 81%")]
tiles = []
for clip, tag in cases:
    fs = sorted(glob.glob(os.path.join(FR, f"*_c{clip}_*.jpg")))
    p = fs[len(fs) // 2]
    r = model(p, verbose=False, conf=0.25, device=0)[0]
    img = cv2.imread(p)
    for b in r.boxes:
        x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 4)
        cv2.putText(img, f"{float(b.conf):.2f}", (x1, max(22, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.rectangle(img, (0, 0), (img.shape[1], 46), (0, 0, 0), -1)
    cv2.putText(img, f"clip {clip}  ({tag})  det={len(r.boxes)}", (12, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    tiles.append(cv2.resize(img, (900, 506)))
    print(f"clip {clip}: {len(r.boxes)} boxes on {os.path.basename(p)}")

cv2.imwrite(os.path.join(OUT, "demo.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])
print("saved", os.path.join(OUT, "demo.jpg"))
