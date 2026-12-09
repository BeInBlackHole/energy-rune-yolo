"""统计模型在全部抽帧上的置信度分布。"""
import glob

import numpy as np
from ultralytics import YOLO

FR = r"D:\datasets\energy_rune\frames"
model = YOLO(r"D:\yolo-runs\energy_blade_v3\weights\best.pt")

confs, per_frame_max = [], []
files = sorted(glob.glob(FR + r"\*.jpg"))
for f in files:
    r = model(f, verbose=False, conf=0.05, device=0)[0]
    cs = [float(c) for c in r.boxes.conf]
    confs += cs
    per_frame_max.append(max(cs) if cs else 0.0)

a = np.array(confs)
m = np.array(per_frame_max)
print(f"总框数 {len(a)}   有检出的帧 {int((m > 0).sum())}")
print("\n所有框的置信度:")
for p in (5, 10, 25, 50, 75, 90, 95):
    print(f"  p{p:<3} {np.percentile(a, p):.3f}")
print(f"  均值 {a.mean():.3f}   最小 {a.min():.3f}   最大 {a.max():.3f}")
print("\n分档:")
for lo, hi in [(0.05, 0.25), (0.25, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.0)]:
    n = int(((a >= lo) & (a < hi)).sum())
    print(f"  {lo:.2f}~{hi:.2f}: {n:4d} 个 ({100*n/len(a):.0f}%)")

print(f"\n每帧最高置信度: 中位 {np.median(m[m>0]):.3f}  最低(有检出帧) {m[m>0].min():.3f}")
print(f"置信度 <0.5 的框: {int((a<0.5).sum())} 个 ({100*(a<0.5).sum()/len(a):.0f}%)")
