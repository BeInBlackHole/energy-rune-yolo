"""
统计模型在全部抽帧上的检出覆盖率（每个片段多少帧能框出发光扇叶）。

用法:
    python scripts\\eval_coverage.py
    python scripts\\eval_coverage.py --model D:\\yolo-runs\\energy_blade_1280\\weights\\best.pt
"""
import argparse
import collections
import glob
import os

from ultralytics import YOLO

FR = r"D:\datasets\energy_rune\frames"
DEFAULT = r"D:\yolo-runs\energy_blade\weights\best.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    model = YOLO(args.model)
    files = sorted(glob.glob(os.path.join(FR, "*.jpg")))
    per_clip = collections.defaultdict(lambda: {"frames": 0, "with_det": 0, "boxes": 0, "confs": []})

    for p in files:
        clip = os.path.basename(p).split("_")[1][1:]
        r = model(p, verbose=False, conf=args.conf, imgsz=args.imgsz, device=0)[0]
        n = len(r.boxes)
        d = per_clip[clip]
        d["frames"] += 1
        d["boxes"] += n
        if n > 0:
            d["with_det"] += 1
        d["confs"].extend(float(c) for c in r.boxes.conf)

    print(f"model: {args.model}  conf={args.conf} imgsz={args.imgsz}\n")
    print(f"{'clip':<6}{'frames':<8}{'有检出':<8}{'覆盖率':<9}{'总框数':<8}{'框/帧':<8}{'平均conf'}")
    print("-" * 56)
    tot_f = tot_d = tot_b = 0
    for clip in sorted(per_clip):
        d = per_clip[clip]
        cov = 100 * d["with_det"] / d["frames"]
        avgc = sum(d["confs"]) / len(d["confs"]) if d["confs"] else 0
        print(f"{clip:<6}{d['frames']:<8}{d['with_det']:<8}{cov:<9.0f}{d['boxes']:<8}{d['boxes']/d['frames']:<8.2f}{avgc:.2f}")
        tot_f += d["frames"]
        tot_d += d["with_det"]
        tot_b += d["boxes"]
    print("-" * 56)
    print(f"{'合计':<5}{tot_f:<8}{tot_d:<8}{100*tot_d/tot_f:<9.0f}{tot_b:<8}{tot_b/tot_f:<8.2f}")


if __name__ == "__main__":
    main()
