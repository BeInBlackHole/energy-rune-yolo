"""
把现有框标注转成"单关键点"标签（关键点 = 框中心），用于训练 pose 模型。
输出：labels_pose/ + pose 数据集，kpt_shape = [1,3]
"""
import glob
import os
import shutil
import csv
import collections

SRC = r"D:\datasets\energy_rune\labels2"
FRAMES = r"D:\datasets\energy_rune\frames2"
OUT = r"D:\datasets\energy_rune\yolo_pose"
LAB = r"D:\datasets\energy_rune\labels_pose"
VAL_CLIPS = {"04", "12", "16"}
NAMES = {0: "blue", 1: "red"}


def main():
    os.makedirs(LAB, exist_ok=True)
    # manifest 提供 clip 信息
    clip_of = {}
    mf = os.path.join(FRAMES, "manifest.csv")
    with open(mf, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            clip_of[os.path.splitext(r["file"])[0]] = r["clip"]

    pairs = []
    for p in sorted(glob.glob(os.path.join(SRC, "*.txt"))):
        if os.path.getsize(p) == 0:
            continue
        base = os.path.splitext(os.path.basename(p))[0]
        jpg = os.path.join(FRAMES, base + ".jpg")
        if not os.path.exists(jpg):
            continue
        lines, ok = [], True
        for line in open(p):
            t = line.split()
            if len(t) != 5:
                ok = False
                break
            c = int(float(t[0])); x, y, w, h = map(float, t[1:])
            # pose 标签: cls cx cy w h px py v
            lines.append(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f} {x:.6f} {y:.6f} 2")
        if ok and lines:
            with open(os.path.join(LAB, base + ".txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            pairs.append((base, clip_of.get(base, "??"), lines))

    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(OUT, split, sub), exist_ok=True)

    cnt = collections.Counter()
    for base, clip, lines in pairs:
        split = "val" if clip in VAL_CLIPS else "train"
        shutil.copy2(os.path.join(FRAMES, base + ".jpg"),
                     os.path.join(OUT, split, "images", base + ".jpg"))
        with open(os.path.join(OUT, split, "labels", base + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        cnt[split] += 1

    with open(os.path.join(OUT, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {OUT}\ntrain: train/images\nval: val/images\n")
        f.write("kpt_shape: [1, 3]\nflip_idx: [0]\n\nnames:\n")
        for i, n in NAMES.items():
            f.write(f"  {i}: {n}\n")
    print(f"pose 数据集: train {cnt['train']} / val {cnt['val']}")


if __name__ == "__main__":
    main()
