"""
把单类标注(blade)按片段所属队伍改写成两类：
    0 = blade_blue  蓝方
    1 = blade_red   红方

每个片段整体属于一方，所以可以直接按片段号映射，不需要看图。
"""
import glob
import os
import sys

LABELS = r"D:\datasets\energy_rune\labels2"
BLUE_CLIPS = {"01", "02", "04", "05", "10", "11", "13", "14"}
OLD_CLASSES = {"blade"}


def clip_of(base):
    parts = base.split("_")
    return parts[1][1:] if len(parts) > 1 else "?"


def main():
    dry = "--dry-run" in sys.argv
    files = sorted(glob.glob(os.path.join(LABELS, "*.txt")))
    files = [f for f in files if os.path.getsize(f) > 0]
    stat = {"blue": 0, "red": 0, "boxes": 0, "missing": 0}
    for p in files:
        base = os.path.splitext(os.path.basename(p))[0]
        clip = clip_of(base)
        if clip == "?":
            stat["missing"] += 1
            continue
        new_cls = 0 if clip in BLUE_CLIPS else 1
        out = []
        with open(p) as f:
            for line in f:
                t = line.split()
                if len(t) != 5:
                    continue
                out.append(f"{new_cls} {t[1]} {t[2]} {t[3]} {t[4]}")
                stat["boxes"] += 1
        stat["blue" if new_cls == 0 else "red"] += 1
        if not dry:
            with open(p, "w", encoding="utf-8") as f:
                f.write("\n".join(out) + "\n")

    print(f"{'[dry-run] ' if dry else ''}处理 {len(files)} 个标注文件")
    print(f"  蓝方帧 {stat['blue']}   红方帧 {stat['red']}   框 {stat['boxes']}")
    if stat["missing"]:
        print(f"  无法识别片段: {stat['missing']}")


if __name__ == "__main__":
    main()
