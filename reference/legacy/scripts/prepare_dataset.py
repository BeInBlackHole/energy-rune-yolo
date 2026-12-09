"""
标注 -> YOLO 训练集
--------------------
用法（在 Windows 上）:
    D:\\envs\\yolo\\Scripts\\python.exe prepare_dataset.py
    D:\\envs\\yolo\\Scripts\\python.exe prepare_dataset.py --classes rune,hub
    D:\\envs\\yolo\\Scripts\\python.exe prepare_dataset.py --val-clips 03,08,16

输出:
    D:\\datasets\\energy_rune\\yolo\\{train,val}\\{images,labels}
    D:\\datasets\\energy_rune\\yolo\\data.yaml
"""
import os, csv, shutil, random, argparse, collections

ROOT = r"D:\datasets\energy_rune"
FRAMES = os.path.join(ROOT, "frames")
LABELS = os.path.join(ROOT, "labels")
OUT = os.path.join(ROOT, "yolo")


def main():
    global FRAMES, LABELS, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", default="rune", help="逗号分隔，如 rune 或 rune,hub")
    ap.add_argument("--val-clips", default="", help="逗号分隔，如 03,08,16；留空自动选")
    # 注意：发光扇叶框只有 50~115 px（归一化面积 0.003~0.014），
    # 阈值设 0.005 会把真实小框当噪点丢掉，这里放到 0.0005。
    ap.add_argument("--min-box", type=float, default=0.0005, help="过小的框（归一化面积）丢弃")
    ap.add_argument("--frames", default=FRAMES, help="图片目录（默认 frames，密集集用 frames2）")
    ap.add_argument("--labels", default=LABELS, help="标注目录（默认 labels，密集集用 labels2）")
    ap.add_argument("--out", default=OUT, help="输出目录（默认 yolo）")
    args = ap.parse_args()

    FRAMES, LABELS, OUT = args.frames, args.labels, args.out

    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    ncls = len(classes)

    clip_of = {}
    mf = os.path.join(FRAMES, "manifest.csv")
    if os.path.exists(mf):
        with open(mf, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                clip_of[os.path.splitext(r["file"])[0]] = r["clip"]

    pairs, cls_count = [], collections.Counter()
    bad = 0
    for n in sorted(os.listdir(LABELS)):
        if not n.endswith(".txt"):
            continue
        base = os.path.splitext(n)[0]
        jpg = os.path.join(FRAMES, base + ".jpg")
        if not os.path.exists(jpg):
            continue
        lp = os.path.join(LABELS, n)
        if os.path.getsize(lp) == 0:
            continue
        kept = []
        with open(lp, encoding="utf-8") as f:
            for line in f:
                t = line.split()
                if len(t) != 5:
                    bad += 1
                    continue
                c = int(float(t[0]))
                x, y, w, h = map(float, t[1:])
                if c >= ncls:
                    bad += 1
                    continue
                if w <= 0 or h <= 0 or w * h < args.min_box:
                    bad += 1
                    continue
                kept.append(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
                cls_count[classes[c]] += 1
        if kept:
            pairs.append((base, clip_of.get(base, "??"), kept))

    if not pairs:
        print("!! 没有任何可用的标注（labels/*.txt 为空或不存在）")
        print("!! 先启动 server.py 标注，再跑本脚本")
        return

    clips = sorted({c for _, c, _ in pairs})
    print(f"有效标注帧: {len(pairs)}   涉及片段: {len(clips)}  {clips}")
    print(f"类别统计  : {dict(cls_count)}")
    if bad:
        print(f"跳过的非法行: {bad}")

    if args.val_clips:
        val_clips = {x.strip() for x in args.val_clips.split(",") if x.strip()}
        missing = val_clips - set(clips)
        if missing:
            print(f"!! 指定了未标注的片段: {sorted(missing)}（已忽略）")
            val_clips -= missing
    else:
        random.seed(0)
        k = max(1, min(3, len(clips) // 5)) if len(clips) >= 2 else 0
        val_clips = set(random.sample(clips, k)) if k else set()

    print(f"训练片段  : {sorted(set(clips) - val_clips)}")
    print(f"验证片段  : {sorted(val_clips)}")

    # 不用 rmtree 整棵删：Windows 上文件常被 VS Code/索引器占用，
    # 删一半失败会把数据集留在残缺状态（曾导致训练跑在 24 张图上）。
    # 改为逐文件清理 + 重试，清不掉的就跳过并告警。
    import time

    def clean_dir(d):
        os.makedirs(d, exist_ok=True)
        stuck = 0
        for n in os.listdir(d):
            p = os.path.join(d, n)
            for attempt in range(6):
                try:
                    shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
                    break
                except PermissionError:
                    time.sleep(0.4)
                except FileNotFoundError:
                    break
            else:
                stuck += 1
        return stuck

    stuck_total = 0
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            stuck_total += clean_dir(os.path.join(OUT, split, sub))
    # 训练缓存必须删掉，否则 ultralytics 会用旧的样本清单
    for split in ("train", "val"):
        for cache in (f"{split}\\labels.cache", f"{split}\\labels.cache.npy"):
            cp = os.path.join(OUT, cache)
            if os.path.exists(cp):
                try:
                    os.remove(cp)
                except PermissionError:
                    stuck_total += 1
    if stuck_total:
        print(f"!! 有 {stuck_total} 个旧文件被占用无法删除，数据集可能混入旧样本")
        print("!! 关掉 VS Code 的图片预览 / 暂停实时扫描后重跑本脚本")
        shutil.rmtree(OUT, ignore_errors=True)
        raise SystemExit(1)

    counts = collections.Counter()
    for base, clip, kept in pairs:
        split = "val" if clip in val_clips else "train"
        shutil.copy2(os.path.join(FRAMES, base + ".jpg"),
                     os.path.join(OUT, split, "images", base + ".jpg"))
        with open(os.path.join(OUT, split, "labels", base + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(kept) + "\n")
        counts[split] += 1

    with open(os.path.join(OUT, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {OUT}\ntrain: train/images\nval: val/images\n\nnames:\n")
        for i, c in enumerate(classes):
            f.write(f"  {i}: {c}\n")

    print(f"\ntrain {counts['train']} 帧   val {counts['val']} 帧")
    print(f"data.yaml -> {os.path.join(OUT, 'data.yaml')}")
    if counts["val"] == 0:
        print("!! 验证集为空：至少标 1 个片段做验证，否则训完无法评估")


if __name__ == "__main__":
    main()
