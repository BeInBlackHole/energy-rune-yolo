"""
网格搜索：找一个统一的 (dx, dy, scale) 变换，把标注框对齐到真实发光区域。
如果最优参数在样本间稳定，就能一次性纠正全部标注。
"""
import glob
import os

import cv2
import numpy as np

FRAMES = r"D:\datasets\energy_rune\frames"
LABELS = r"D:\datasets\energy_rune\labels"
BLUE_CLIPS = {"01", "02", "04", "05", "10", "11", "13", "14"}


def load_gt(base, W, H):
    p = os.path.join(LABELS, base + ".txt")
    out = []
    if not os.path.exists(p):
        return out
    for line in open(p):
        t = line.split()
        if len(t) != 5:
            continue
        cx, cy, w, h = [float(v) for v in t[1:]]
        out.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    return out


def glow_mask(img, is_blue):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if is_blue:
        m = cv2.inRange(hsv, (100, 80, 110), (142, 255, 255))
    else:
        m1 = cv2.inRange(hsv, (0, 80, 110), (12, 255, 255))
        m2 = cv2.inRange(hsv, (168, 80, 110), (180, 255, 255))
        m = cv2.bitwise_or(m1, m2)
    k = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2) // 255


def rect_sum(ii, x1, y1, x2, y2):
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = max(0, int(x2)), max(0, int(y2))
    return int(ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1])


def main():
    files = []
    for c in ["05", "06", "01", "03"]:
        files += sorted(glob.glob(os.path.join(FRAMES, f"*_c{c}_*.jpg")))[:5]
    files = [f for f in files if os.path.exists(os.path.join(
        LABELS, os.path.splitext(os.path.basename(f))[0] + ".txt"))]

    scales = np.arange(1.0, 1.85, 0.1)
    shifts = np.arange(-48, 49, 8)
    results = []

    for f in files:
        base = os.path.splitext(os.path.basename(f))[0]
        clip = base.split("_")[1][1:]
        img = cv2.imread(f)
        H, W = img.shape[:2]
        m = glow_mask(img, clip in BLUE_CLIPS)
        ii = cv2.integral(m)
        for g in load_gt(base, W, H):
            cx, cy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
            bw, bh = g[2] - g[0], g[3] - g[1]
            # 局部发光总量（2.6 倍框范围）
            lx1, ly1 = cx - bw * 1.3, cy - bh * 1.3
            lx2, ly2 = cx + bw * 1.3, cy + bh * 1.3
            local = rect_sum(ii, lx1, ly1, lx2, ly2)
            if local < 200:
                continue
            best = (-1, None)
            for s in scales:
                for dx in shifts:
                    for dy in shifts:
                        ncx, ncy = cx + dx, cy + dy
                        nw, nh = bw * s, bh * s
                        x1, y1, x2, y2 = ncx - nw / 2, ncy - nh / 2, ncx + nw / 2, ncy + nh / 2
                        inside = rect_sum(ii, x1, y1, x2, y2)
                        area = max(1, (x2 - x1) * (y2 - y1))
                        prec = inside / area
                        rec = min(1.0, inside / local)
                        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
                        if f1 > best[0]:
                            best = (f1, (s, dx, dy, prec, rec))
            if best[1]:
                results.append(best[1])

    r = np.array(results)
    print(f"样本 {len(r)} 个框\n")
    print(f"最优 scale : 中位 {np.median(r[:,0]):.2f}  均值 {r[:,0].mean():.2f}  std {r[:,0].std():.2f}")
    print(f"最优 dx    : 中位 {np.median(r[:,1]):+.0f}  均值 {r[:,1].mean():+.1f}  std {r[:,1].std():.1f}")
    print(f"最优 dy    : 中位 {np.median(r[:,2]):+.0f}  均值 {r[:,2].mean():+.1f}  std {r[:,2].std():.1f}")
    print(f"对齐后 precision : {r[:,3].mean():.2f}   recall : {r[:,4].mean():.2f}")


if __name__ == "__main__":
    main()
