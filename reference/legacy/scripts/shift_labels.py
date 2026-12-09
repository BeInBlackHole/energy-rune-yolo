"""
把所有标注整体平移，使框中心对齐到发光环（消除系统性偏差）。
偏移量由实测得出：dx = +0.209 * 框宽, dy = +0.263 * 框宽

    python scripts\shift_labels.py --dry-run
    python scripts\shift_labels.py
"""
import glob
import os
import shutil
import sys
import time

LB = r"D:\datasets\energy_rune\labels2"
DX_RATIO = 0.209
DY_RATIO = 0.263


def main():
    dry = "--dry-run" in sys.argv
    out = {}
    n = 0
    for p in sorted(glob.glob(os.path.join(LB, "*.txt"))):
        if os.path.getsize(p) == 0:
            continue
        lines = []
        for line in open(p):
            t = line.split()
            if len(t) != 5:
                continue
            c = t[0]
            cx, cy, w, h = map(float, t[1:])
            cx += DX_RATIO * w
            cy += DY_RATIO * h
            # 边界裁剪，保证框不出画
            cx = min(max(cx, w / 2), 1 - w / 2)
            cy = min(max(cy, h / 2), 1 - h / 2)
            lines.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            n += 1
        out[p] = lines
    print(f"待处理 {len(out)} 个文件，{n} 个框；平移量 dx={DX_RATIO:.3f}w  dy={DY_RATIO:.3f}h")
    if dry:
        print("dry-run，未写文件")
        return
    stamp = time.strftime("%Y%m%d_%H%M%S")
    bak = f"{LB}_backup_{stamp}"
    shutil.copytree(LB, bak)
    print("备份 ->", bak)
    for p, lines in out.items():
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    print(f"已改写 {len(out)} 个文件")


if __name__ == "__main__":
    main()
