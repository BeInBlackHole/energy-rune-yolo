r"""
构建双关键点 pose 数据集：
    每个实例（一片发光扇叶）带 2 个关键点
        kpt0 = 该扇叶中心
        kpt1 = 机关中心（旋转中心）

机关中心取自 rune_circle_per_clip.json（人工标注优先，未标的用拟合+偏差推算）。

    python scripts\make_pose2_dataset.py
"""
import csv
import glob
import json
import os
import shutil
import collections

SRC = r"D:\datasets\energy_rune\labels2_aligned"
FRAMES = r"D:\datasets\energy_rune\frames2"
OUT = r"D:\datasets\energy_rune\yolo_pose2_aligned"
CENTER_JSON = r"D:\datasets\energy_rune\rune_circle_per_clip.json"
VAL_CLIPS = {"04", "12", "16"}
NAMES = {0: "blue", 1: "red"}


def main():
    centers = json.load(open(CENTER_JSON, encoding="utf-8"))
    clip_of = {}
    mf = os.path.join(FRAMES, "manifest.csv")
    if os.path.exists(mf):
        with open(mf, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                clip_of[os.path.splitext(r["file"])[0]] = r["clip"]

    pairs = []
    skipped = 0
    for p in sorted(glob.glob(os.path.join(SRC, "*.txt"))):
        if os.path.getsize(p) == 0:
            continue
        base = os.path.splitext(os.path.basename(p))[0]
        jpg = os.path.join(FRAMES, base + ".jpg")
        if not os.path.exists(jpg):
            continue
        clip = clip_of.get(base) or base.split("_")[1][1:]
        ci = centers.get(clip)
        if not ci:
            skipped += 1
            continue
        cx, cy = ci["center"]
        kx, ky = cx / 1280.0, cy / 720.0          # 机关中心（归一化）

        lines, ok = [], True
        for line in open(p):
            t = line.split()
            if len(t) != 5:
                ok = False
                break
            c = int(float(t[0]))
            x, y, w, h = map(float, t[1:])
            # cls cx cy w h  px py vis  px2 py2 vis
            lines.append(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f} "
                         f"{x:.6f} {y:.6f} 2  {kx:.6f} {ky:.6f} 2")
        if ok and lines:
            pairs.append((base, clip, jpg, lines))

    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(OUT, split, sub), exist_ok=True)

    cnt = collections.Counter()
    for base, clip, jpg, lines in pairs:
        split = "val" if clip in VAL_CLIPS else "train"
        shutil.copy2(jpg, os.path.join(OUT, split, "images", base + ".jpg"))
        with open(os.path.join(OUT, split, "labels", base + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        cnt[split] += 1

    with open(os.path.join(OUT, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {OUT}\ntrain: train/images\nval: val/images\n")
        f.write("kpt_shape: [2, 3]\nflip_idx: [0, 1]\n\nnames:\n")
        for i, n in NAMES.items():
            f.write(f"  {i}: {n}\n")

    print(f"双关键点数据集: train {cnt['train']} / val {cnt['val']}  (跳过 {skipped} 个无圆心的帧)")
    print(f"输出 -> {OUT}")


if __name__ == "__main__":
    main()
