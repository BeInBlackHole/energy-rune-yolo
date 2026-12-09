"""找标注里的尺寸离群框：同一片段内宽度/高度偏离中位数过多，可能是标错。"""
import glob
import os
import collections

import numpy as np

LB = r"D:\datasets\energy_rune\labels2"
W, H = 1280, 720

per_clip = collections.defaultdict(list)
recs = []
for p in sorted(glob.glob(os.path.join(LB, "*.txt"))):
    if os.path.getsize(p) == 0:
        continue
    base = os.path.splitext(os.path.basename(p))[0]
    clip = base.split("_")[1][1:]
    for i, line in enumerate(open(p)):
        t = line.split()
        if len(t) != 5:
            continue
        c = int(float(t[0])); cx, cy, w, h = map(float, t[1:])
        bw, bh = w * W, h * H
        per_clip[clip].append(bw)
        recs.append((base, clip, c, bw, bh, cx, cy))

med = {k: float(np.median(v)) for k, v in per_clip.items()}
title = {k: float(np.percentile(v, 90)) for k, v in per_clip.items()}
print(f"{'clip':<6}{'框数':<7}{'宽中位':<9}{'p90':<8}")
print("-" * 30)
for k in sorted(med):
    print(f"{k:<6}{len(per_clip[k]):<7}{med[k]:<9.0f}{title[k]:<8.0f}")

out = []
for base, clip, c, bw, bh, cx, cy in recs:
    m = med[clip]
    if bw > m * 1.9 or bw < m * 0.55 or bh > m * 2.1 or bh < m * 0.5:
        out.append((base, clip, c, bw, bh))

print(f"\n可疑框 {len(out)} / {len(recs)} 个 ({100*len(out)/len(recs):.1f}%)")
print(f"{'帧':<24}{'类别':<5}{'宽':<7}{'高'}")
for b, c_, c, bw, bh in out[:30]:
    print(f"{b:<24}{c:<5}{bw:<7.0f}{bh:<7.0f}")
if len(out) > 30:
    print(f"... 还有 {len(out)-30} 个")
