import os, glob, collections
import numpy as np

LB = r"D:\datasets\energy_rune\labels"
W, H = 1280, 720

rows = []
bad = 0
for f in sorted(glob.glob(os.path.join(LB, "*.txt"))):
    with open(f) as fh:
        lines = [l.split() for l in fh if l.strip()]
    if not lines:
        continue
    base = os.path.splitext(os.path.basename(f))[0]
    clip = base.split("_")[1][1:]
    for t in lines:
        if len(t) != 5:
            bad += 1
            continue
        c = int(float(t[0]))
        w = float(t[3]) * W
        h = float(t[4]) * H
        rows.append((clip, c, w, h, max(w, h)))

print(f"frames with labels: {len(set(os.path.basename(f) for f in glob.glob(os.path.join(LB,'*.txt')) if os.path.getsize(f)>0))}")
print(f"total boxes: {len(rows)}   malformed lines: {bad}")

ws = np.array([r[2] for r in rows]); hs = np.array([r[3] for r in rows])
print(f"\nbox width px : min {ws.min():.0f}  p25 {np.percentile(ws,25):.0f}  median {np.median(ws):.0f}  p75 {np.percentile(ws,75):.0f}  max {ws.max():.0f}")
print(f"box height px: min {hs.min():.0f}  p25 {np.percentile(hs,25):.0f}  median {np.median(hs):.0f}  p75 {np.percentile(hs,75):.0f}  max {hs.max():.0f}")

# 用尺寸分桶：<120px 的当“发光扇叶”，>200px 的当“整个机关”
small = [r for r in rows if r[4] < 120]
mid = [r for r in rows if 120 <= r[4] <= 200]
big = [r for r in rows if r[4] > 200]
print(f"\n小框 (<120px, 像发光扇叶): {len(small)}")
print(f"中框 (120~200px)        : {len(mid)}")
print(f"大框 (>200px, 像整个机关): {len(big)}")

print("\n按片段统计 大/中/小:")
per = collections.defaultdict(lambda: [0, 0, 0, 0])
for clip, c, w, h, m in rows:
    per[clip][0] += 1
    if m < 120: per[clip][1] += 1
    elif m <= 200: per[clip][2] += 1
    else: per[clip][3] += 1
print(f"{'clip':<6}{'总框':<7}{'小':<6}{'中':<6}{'大'}")
for clip in sorted(per):
    t, s, m, b = per[clip]
    print(f"{clip:<6}{t:<7}{s:<6}{m:<6}{b}")
