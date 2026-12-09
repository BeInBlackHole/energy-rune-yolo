"""
把标注框按中心放大 N 倍（默认 1.8），用于修正"框画小了"的问题。

    python scripts\\fix_labels.py --dry-run --viz     # 只出对比图，不改文件
    python scripts\\fix_labels.py --scale 1.8         # 实际改写（自动备份）
"""
import argparse
import glob
import os
import shutil
import time

import cv2

FRAMES = r"D:\datasets\energy_rune\frames"
LABELS = r"D:\datasets\energy_rune\labels"
VIZ = r"D:\yolo-runs\fix_preview"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.8)
    ap.add_argument("--dx", type=float, default=0.0, help="水平平移（像素，正值向右）")
    ap.add_argument("--dy", type=float, default=0.0, help="垂直平移（像素，正值向下）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--viz", action="store_true", help="输出前后对比图")
    ap.add_argument("--viz-count", type=int, default=6)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(LABELS, "*.txt")))
    files = [f for f in files if os.path.getsize(f) > 0]
    print(f"标注文件 {len(files)} 个，缩放 {args.scale}x")

    if args.viz:
        os.makedirs(VIZ, exist_ok=True)
    saved = 0
    total_boxes = 0
    changed = []

    for lf in files:
        base = os.path.splitext(os.path.basename(lf))[0]
        lines = []
        ok = True
        for line in open(lf):
            t = line.split()
            if len(t) != 5:
                ok = False
                continue
            c = int(float(t[0]))
            cx, cy, w, h = [float(v) for v in t[1:]]
            nw, nh = min(1.0, w * args.scale), min(1.0, h * args.scale)
            ncx = cx + args.dx / 1280.0
            ncy = cy + args.dy / 720.0
            ncx = min(max(ncx, nw / 2), 1 - nw / 2)
            ncy = min(max(ncy, nh / 2), 1 - nh / 2)
            lines.append(f"{c} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")
            total_boxes += 1
        if not ok:
            print(f"  [!] {base} 有格式问题，跳过")
            continue

        if args.viz and saved < args.viz_count:
            img = cv2.imread(os.path.join(FRAMES, base + ".jpg"))
            if img is not None:
                H, W = img.shape[:2]
                for line in open(lf):
                    t = line.split()
                    if len(t) != 5:
                        continue
                    cx, cy, w, h = [float(v) for v in t[1:]]
                    cv2.rectangle(img, (int((cx - w / 2) * W), int((cy - h / 2) * H)),
                                  (int((cx + w / 2) * W), int((cy + h / 2) * H)), (0, 255, 255), 2)
                for line in lines:
                    t = line.split()
                    cx, cy, w, h = [float(v) for v in t[1:]]
                    cv2.rectangle(img, (int((cx - w / 2) * W), int((cy - h / 2) * H)),
                                  (int((cx + w / 2) * W), int((cy + h / 2) * H)), (0, 255, 0), 3)
                cv2.imwrite(os.path.join(VIZ, base + "_fix.jpg"), img)
                saved += 1

        changed.append((lf, lines))

    print(f"共 {total_boxes} 个框")
    if args.dry_run:
        print("dry-run：未修改任何文件")
        if args.viz:
            print(f"对比图（黄=原框 绿=放大后） -> {VIZ}")
        return

    stamp = time.strftime("%Y%m%d_%H%M%S")
    bak = f"{LABELS}_backup_{stamp}"
    shutil.copytree(LABELS, bak)
    print(f"已备份 -> {bak}")
    for lf, lines in changed:
        with open(lf, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    print(f"已改写 {len(changed)} 个标注文件")


if __name__ == "__main__":
    main()
