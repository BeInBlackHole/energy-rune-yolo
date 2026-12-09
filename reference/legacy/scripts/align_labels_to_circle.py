r"""
用标定圆把标注框中心投影到圆上（即真实的扇叶中心），生成一份"对齐版"标注。

    labels2            原始标注（偏左上）
    labels2_aligned    修正后标注（框中心落在基准圆上）

用法：
    python scripts\align_labels_to_circle.py --dry-run
    python scripts\align_labels_to_circle.py
"""
import glob
import json
import os
import shutil
import sys
import time

import numpy as np

SRC = r"D:\datasets\energy_rune\labels2"
DST = r"D:\datasets\energy_rune\labels2_aligned"
CENTER_JSON = r"D:\datasets\energy_rune\rune_circle_per_clip.json"
W, H = 1280, 720


def main():
    dry = "--dry-run" in sys.argv
    info = json.load(open(CENTER_JSON, encoding="utf-8"))
    os.makedirs(DST, exist_ok=True)

    n_box = n_moved = 0
    shifts = []
    missing_clip = 0
    for p in sorted(glob.glob(os.path.join(SRC, "*.txt"))):
        if os.path.getsize(p) == 0:
            continue
        base = os.path.splitext(os.path.basename(p))[0]
        clip = base.split("_")[1][1:]
        ci = info.get(clip)
        if not ci:
            missing_clip += 1
            continue
        cx, cy = ci["center"]
        R = ci["radius"]

        out = []
        for line in open(p):
            t = line.split()
            if len(t) != 5:
                continue
            c = t[0]
            x, y, w, h = map(float, t[1:])
            px, py = x * W, y * H
            vx, vy = px - cx, py - cy
            d = np.hypot(vx, vy)
            if d > 1e-6:
                nx, ny = cx + R * vx / d, cy + R * vy / d
                shift = np.hypot(nx - px, ny - py)
                shifts.append(shift)
                if shift > 2:
                    n_moved += 1
                px, py = nx, ny
            out.append(f"{c} {px / W:.6f} {py / H:.6f} {w:.6f} {h:.6f}")
            n_box += 1
        if not dry:
            with open(os.path.join(DST, base + ".txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(out) + "\n")

    s = np.array(shifts) if shifts else np.array([0])
    print(f"{'[dry-run] ' if dry else ''}处理 {n_box} 个框（跳过 {missing_clip} 个无圆心片段）")
    print(f"  被移动的框: {n_moved} ({100 * n_moved / max(n_box, 1):.0f}%)")
    print(f"  位移: 中位 {np.median(s):.1f} px  均值 {s.mean():.1f}  p90 {np.percentile(s, 90):.1f}  最大 {s.max():.1f}")
    if not dry:
        print(f"输出 -> {DST}")


if __name__ == "__main__":
    main()
