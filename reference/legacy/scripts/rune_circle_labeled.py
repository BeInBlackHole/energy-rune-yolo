r"""
用人工标注的机关中心 + 自动拟合的半径，生成基准圆视频。

半径由模型框中心拟合得到（平移不改变半径），
圆心采用 labels_center 里人工标注的中位数。

    python scripts\rune_circle_labeled.py --clip 01
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import predict as P
from ultralytics import YOLO
import rune_circle as RC

FONT = cv2.FONT_HERSHEY_SIMPLEX
FR = r"D:\datasets\energy_rune\frames2"
LC = r"D:\datasets\energy_rune\labels_center"
RAW = r"D:\datasets\energy_rune\raw"


def labeled_center(clip):
    pts = []
    for p in glob.glob(os.path.join(LC, f"*_c{clip}_*.txt")):
        lines = [l.split() for l in open(p) if l.strip()]
        if lines:
            pts.append([float(lines[0][0]) * 1280, float(lines[0][1]) * 720])
    if not pts:
        return None
    return np.median(np.array(pts), axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--model", default=str(config.BLADE_MODEL))
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--name", default="")
    args = ap.parse_args()
    clip = args.clip.zfill(2)

    c = labeled_center(clip)
    if c is None:
        print(f"[!] clip{clip} 没有人工标注的圆心")
        return
    cx, cy = float(c[0]), float(c[1])

    vids = glob.glob(os.path.join(RAW, f"{clip}_*.mp4"))
    if not vids:
        print("[!] 找不到视频")
        return
    video = vids[0]

    model = YOLO(args.model)
    # 半径：用框中心拟合（前 40 帧）
    pts = []
    cap = cv2.VideoCapture(video)
    for _ in range(40):
        ok, fr = cap.read()
        if not ok:
            break
        r = model(fr, verbose=False, conf=0.5, device=0)[0]
        for b in r.boxes.xyxy.tolist():
            pts.append([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    cap.release()
    fit = RC.robust_fit(np.array(pts, dtype=np.float32)) if pts else None
    if fit is None:
        print("[!] 半径拟合失败")
        return
    R = fit[2]
    print(f"clip{clip}: 圆心 ({cx:.1f}, {cy:.1f}) [人工]   半径 {R:.1f} px [拟合]   "
          f"内点 {fit[3]}/{len(pts)}")

    out_dir = config.RUNS / (args.name or f"rune_labeled_c{clip}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    import subprocess
    import imageio_ffmpeg
    vpath = str(out_dir / "annotated.mp4")
    ff = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
         "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{W}x{H}",
         "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-",
         "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", vpath],
        stdin=subprocess.PIPE)

    idx = 0
    devs = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        r = model(fr, verbose=False, conf=args.conf, device=0)[0]
        vis = fr.copy()
        cv2.circle(vis, (int(cx), int(cy)), int(R), (60, 220, 255), 2)
        cv2.drawMarker(vis, (int(cx), int(cy)), (60, 220, 255), cv2.MARKER_CROSS, 22, 2)
        cv2.putText(vis, f"center=({cx:.0f},{cy:.0f})  R={R:.0f}px",
                    (int(cx - 100), int(cy - R - 14)), FONT, 0.55, (60, 220, 255), 2)
        for b, nm, cf in zip(r.boxes.xyxy.tolist(),
                             [r.names[int(cc)] for cc in r.boxes.cls],
                             [float(cc) for cc in r.boxes.conf]):
            bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            half = max(b[2] - b[0], b[3] - b[1]) / 2
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (170, 170, 170), 1)
            pr = RC.project_onto_circle((bx, by), cx, cy, R)
            if pr is None:
                continue
            nx, ny = pr
            devs.append(float(np.hypot(nx - bx, ny - by)))
            col = (255, 190, 40) if nm == "blue" else (60, 60, 255)
            cv2.line(vis, (int(bx), int(by)), (int(nx), int(ny)), (0, 255, 255), 1)
            cv2.circle(vis, (int(nx), int(ny)), int(half), col, 2)
            cv2.drawMarker(vis, (int(nx), int(ny)), col, cv2.MARKER_CROSS, 12, 2)
            cv2.putText(vis, f"{nm} {cf:.2f}", (int(nx - half), max(16, int(ny - half) - 5)),
                        FONT, 0.5, (80, 230, 80), 2)
        ff.stdin.write(np.ascontiguousarray(vis).tobytes())
        idx += 1
    cap.release()
    try:
        ff.stdin.close(); ff.wait(timeout=120)
    except Exception:
        pass

    if devs:
        d = np.array(devs)
        print(f"  径向修正量: 中位 {np.median(d):.1f} px  均值 {d.mean():.1f}  "
              f"p90 {np.percentile(d, 90):.1f}  最大 {d.max():.1f}")
    print(f"  输出 -> {vpath}  ({idx} 帧)")


if __name__ == "__main__":
    main()
