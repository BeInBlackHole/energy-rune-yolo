"""
从 16 段原始视频按 --step 抽帧，生成更密的图片集，并把已有标注按 (clip, 帧号) 搬过来。

输出:
    D:\\datasets\\energy_rune\\frames2\\     图片 + manifest2.csv
    D:\\datasets\\energy_rune\\labels2\\     搬过来的标注
"""
import argparse
import csv
import glob
import os
import shutil

import cv2

RAW = r"D:\datasets\energy_rune\raw"
OLD_FRAMES = r"D:\datasets\energy_rune\frames"
OLD_LABELS = r"D:\datasets\energy_rune\labels"
NEW_FRAMES = r"D:\datasets\energy_rune\frames2"
NEW_LABELS = r"D:\datasets\energy_rune\labels2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=2, help="每 N 帧取 1（默认 2）")
    ap.add_argument("--quality", type=int, default=92)
    args = ap.parse_args()

    os.makedirs(NEW_FRAMES, exist_ok=True)
    os.makedirs(NEW_LABELS, exist_ok=True)

    # 旧标注索引: (clip, src_frame) -> 标签文件
    old_map = {}
    mf = os.path.join(OLD_FRAMES, "manifest.csv")
    if os.path.exists(mf):
        with open(mf, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                base = os.path.splitext(r["file"])[0]
                lp = os.path.join(OLD_LABELS, base + ".txt")
                if os.path.exists(lp) and os.path.getsize(lp) > 0:
                    old_map[(r["clip"], int(r["src_frame"]))] = lp
    print(f"旧标注 {len(old_map)} 个")

    rows = []
    idx = 0
    copied = 0
    for f in sorted(glob.glob(os.path.join(RAW, "*.mp4"))):
        clip = os.path.basename(f)[:2]
        cap = cv2.VideoCapture(f)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        k = 0
        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, img = cap.read()
            if not ok:
                break
            name = f"{idx:05d}_c{clip}_f{k:04d}.jpg"
            cv2.imwrite(os.path.join(NEW_FRAMES, name), img,
                        [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            rows.append((name, clip, k))
            src = old_map.get((clip, k))
            if src:
                shutil.copy2(src, os.path.join(NEW_LABELS, os.path.splitext(name)[0] + ".txt"))
                copied += 1
            idx += 1
            k += args.step
        cap.release()
        print(f"clip {clip}: {total} 帧 -> {idx} 张累计", flush=True)

    with open(os.path.join(NEW_FRAMES, "manifest.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "clip", "src_frame"])
        w.writerows(rows)

    print(f"\n新图片 {idx} 张 -> {NEW_FRAMES}")
    print(f"已搬标注 {copied} 个 -> {NEW_LABELS}")
    print(f"待标 {idx - copied} 张")


if __name__ == "__main__":
    main()
