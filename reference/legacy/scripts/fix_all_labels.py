"""
把全部标注框的中心对齐到最近的发光环（尺寸保持）。
限制最大位移，避免跳到相邻扇叶。

    python scripts\fix_all_labels.py --dry-run --preview   # 只看效果
    python scripts\fix_all_labels.py                        # 实际改写（自动备份）
"""
import glob
import os
import shutil
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, r"D:\yolo\scripts")
import predict as P
from ultralytics import YOLO  # noqa: F401

FR = r"D:\datasets\energy_rune\frames2"
LB = r"D:\datasets\energy_rune\labels2"
MAX_SHIFT_RATIO = 0.65   # 最大位移 = 0.65 × 框宽，超过就认为锁错了环，保持原样


def find_ring_wide(img, box, win=2.8):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    pad = max(bw, bh) * (win - 1) / 2
    wide = [cx - bw/2 - pad, cy - bh/2 - pad, cx + bw/2 + pad, cy + bh/2 + pad]
    return P.find_ring_near(img, wide, win=1.0)


def main():
    dry = "--dry-run" in sys.argv
    preview = "--preview" in sys.argv
    changed, n_ok, n_skip_shift, n_skip_none = {}, 0, 0, 0
    tiles = []

    for p in sorted(glob.glob(os.path.join(LB, "*.txt"))):
        if os.path.getsize(p) == 0:
            continue
        base = os.path.splitext(os.path.basename(p))[0]
        img = cv2.imread(os.path.join(FR, base + ".jpg"))
        if img is None:
            continue
        H, W = img.shape[:2]
        out, touched = [], False
        lines = [l.split() for l in open(p) if l.strip()]
        vis = img.copy() if (preview and len(tiles) < 8) else None
        for t in lines:
            if len(t) != 5:
                continue
            c = int(float(t[0])); cx, cy, w, h = map(float, t[1:])
            box = [(cx - w/2)*W, (cy - h/2)*H, (cx + w/2)*W, (cy + h/2)*H]
            rb = find_ring_wide(img, box)
            if rb is None:
                n_skip_none += 1
            else:
                ncx = (rb[0] + rb[2]) / 2
                ncy = (rb[1] + rb[3]) / 2
                shift = np.hypot(ncx - (box[0]+box[2])/2, ncy - (box[1]+box[3])/2)
                if shift > w * W * MAX_SHIFT_RATIO:
                    n_skip_shift += 1
                else:
                    if vis is not None:
                        cv2.rectangle(vis, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 0, 255), 2)
                        cv2.rectangle(vis, (int(rb[0]), int(rb[1])), (int(rb[2]), int(rb[3])), (0, 255, 0), 2)
                    cx, cy = ncx / W, ncy / H
                    w, h = abs(rb[2]-rb[0])/W, abs(rb[3]-rb[1])/H
                    n_ok += 1
                    touched = True
            out.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        if touched:
            changed[p] = out
        if vis is not None:
            x = int(min(W-1, max(0, cx*W))); y = int(min(H-1, max(0, cy*H)))
            pad = 150
            a, b = int(max(0, x-pad)), int(max(0, y-pad))
            cc, dd = int(min(W, x+pad)), int(min(H, y+pad))
            crop = cv2.resize(vis[b:dd, a:cc], (380, 380))
            cv2.putText(crop, base[:18], (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
            tiles.append(crop)

    print(f"成功对齐 {n_ok}  未找到环 {n_skip_none}  位移过大跳过 {n_skip_shift}")
    print(f"涉及 {len(changed)} 个标注文件")

    if preview and tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i+4]) for i in range(0, len(tiles), 4)]
        cv2.imwrite(r"D:\yolo-runs\fixall_preview.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 93])
        print("预览 -> D:\\yolo-runs\\fixall_preview.jpg")

    if dry:
        print("dry-run，未写文件")
        return
    stamp = time.strftime("%Y%m%d_%H%M%S")
    bak = f"{LB}_backup_{stamp}"
    shutil.copytree(LB, bak)
    print("备份 ->", bak)
    for p, lines in changed.items():
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    print(f"已改写 {len(changed)} 个文件")


if __name__ == "__main__":
    main()
