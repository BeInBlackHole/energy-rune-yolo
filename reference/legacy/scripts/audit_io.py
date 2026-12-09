"""对输入（图片/标签/数据集）和输出（视频）做一次完整体检。"""
import collections
import csv
import glob
import os

import cv2

ROOT = r"D:\datasets\energy_rune"
F2 = os.path.join(ROOT, "frames2")
L2 = os.path.join(ROOT, "labels2")
Y2 = os.path.join(ROOT, "yolo2")
RAW = os.path.join(ROOT, "raw")
OUT = r"D:\yolo-runs\all_clips"

problems = []
info = []

# ---------- 1. manifest vs 图片 ----------
man = {}
with open(os.path.join(F2, "manifest.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        man[r["file"]] = (r["clip"], int(r["src_frame"]))
imgs = {os.path.basename(p) for p in glob.glob(os.path.join(F2, "*.jpg"))}
info.append(f"manifest 行数 {len(man)}   实际图片 {len(imgs)}")
miss = set(man) - imgs
extra = imgs - set(man)
if miss:
    problems.append(f"{len(miss)} 个 manifest 条目没有对应图片，例: {list(miss)[:3]}")
if extra:
    problems.append(f"{len(extra)} 张图片不在 manifest 里，例: {list(extra)[:3]}")

# 重复 (clip, frame)
dup = [k for k, v in collections.Counter(man.values()).items() if v > 1]
if dup:
    problems.append(f"{len(dup)} 个 (clip,帧号) 重复，例: {dup[:3]}")

# ---------- 2. 标签合法性 ----------
lab_files = [p for p in glob.glob(os.path.join(L2, "*.txt"))]
lab_files = [p for p in lab_files if os.path.getsize(p) > 0]
bad_range = bad_cls = out_of_img = 0
orphan_lab = 0
total_boxes = 0
for p in lab_files:
    base = os.path.splitext(os.path.basename(p))[0]
    if base + ".jpg" not in imgs:
        orphan_lab += 1
        continue
    for line in open(p):
        t = line.split()
        if len(t) != 5:
            problems.append(f"标签行格式错: {base}")
            continue
        total_boxes += 1
        c = int(float(t[0]))
        cx, cy, w, h = map(float, t[1:])
        if c != 0:
            bad_cls += 1
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
            bad_range += 1
        if cx - w / 2 < -0.02 or cy - h / 2 < -0.02 or cx + w / 2 > 1.02 or cy + h / 2 > 1.02:
            out_of_img += 1
info.append(f"标注文件 {len(lab_files)}   总框数 {total_boxes}")
if orphan_lab:
    problems.append(f"{orphan_lab} 个标签找不到对应图片")
if bad_cls:
    problems.append(f"{bad_cls} 个框类别号不为 0")
if bad_range:
    problems.append(f"{bad_range} 个框坐标越界")
if out_of_img:
    problems.append(f"{out_of_img} 个框超出图像边界")

# ---------- 3. 数据集完整性 + 片段泄漏 ----------
def clip_of(name):
    return name.split("_")[1][1:]

for split in ("train", "val"):
    ids = os.path.join(Y2, split, "images")
    lbs = os.path.join(Y2, split, "labels")
    im = {os.path.splitext(f)[0] for f in os.listdir(ids)} if os.path.isdir(ids) else set()
    lb = {os.path.splitext(f)[0] for f in os.listdir(lbs)} if os.path.isdir(lbs) else set()
    info.append(f"yolo2/{split}: images {len(im)}  labels {len(lb)}")
    if im != lb:
        problems.append(f"yolo2/{split} 图片与标签不一一对应: 缺标签 {len(im-lb)}，缺图片 {len(lb-im)}")
    if split == "val":
        val_clips = {clip_of(b) for b in im}
    else:
        train_clips = {clip_of(b) for b in im}

overlap = train_clips & val_clips
info.append(f"train 片段 {sorted(train_clips)}")
info.append(f"val   片段 {sorted(val_clips)}")
if overlap:
    problems.append(f"训练/验证片段重叠（数据泄漏）: {sorted(overlap)}")

yaml_p = os.path.join(Y2, "data.yaml")
if os.path.exists(yaml_p):
    txt = open(yaml_p, encoding="utf-8").read()
    if str(Y2) not in txt:
        problems.append("data.yaml 的 path 与实际目录不一致")
    info.append("data.yaml 存在且路径正确")
else:
    problems.append("data.yaml 缺失")

# ---------- 4. 输出视频属性 ----------
vids = sorted(glob.glob(os.path.join(OUT, "clip*", "annotated.mp4")))
info.append(f"输出视频 {len(vids)} 个")
for v in vids:
    clip = os.path.basename(os.path.dirname(v))[-2:]
    src = glob.glob(os.path.join(RAW, f"{clip}_*.mp4"))
    if not src:
        problems.append(f"clip{clip} 找不到源视频")
        continue
    c1 = cv2.VideoCapture(v)
    c2 = cv2.VideoCapture(src[0])
    n1, n2 = int(c1.get(cv2.CAP_PROP_FRAME_COUNT)), int(c2.get(cv2.CAP_PROP_FRAME_COUNT))
    f1, f2 = c1.get(cv2.CAP_PROP_FPS), c2.get(cv2.CAP_PROP_FPS)
    a1 = (int(c1.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c1.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    a2 = (int(c2.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c2.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    c1.release(); c2.release()
    if n1 != n2 or abs(f1 - f2) > 0.5 or a1 != a2:
        problems.append(f"clip{clip} 视频不一致: 帧 {n1}/{n2}, fps {f1:.1f}/{f2:.1f}, 尺寸 {a1}/{a2}")

print("\n".join(info))
print("\n" + "=" * 56)
if problems:
    print(f"发现 {len(problems)} 个问题:")
    for p in problems:
        print("  [X]", p)
else:
    print("未发现问题")
