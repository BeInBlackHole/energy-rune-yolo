r"""
用双关键点 pose 模型输出「机关中心 + 半径」的基准圆。

关键点定义：
    kpt0 = 扇叶中心
    kpt1 = 机关中心

流程（与需求一致）：
   1. 前 N 帧收集预测的机关中心与半径
   2. 取中位数作为【基准圆】，固定下来
   3. 后续所有帧都画这个固定的圆，并把扇叶中心投影到圆上

    python scripts\pose2_circle.py --clip 12
"""
import argparse
import glob
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import imageio_ffmpeg
from ultralytics import YOLO

FONT = cv2.FONT_HERSHEY_SIMPLEX
RAW = r"D:\datasets\energy_rune\raw"
MODEL = r"D:\yolo-runs\energy_v17_pose2\weights\best.pt"


def read_clip(clip):
    v = glob.glob(os.path.join(RAW, f"{clip}_*.mp4"))
    return v[0] if v else None


def predict_kpts(model, frame, conf):
    r = model(frame, verbose=False, conf=conf, device=0)[0]
    if r.keypoints is None or not len(r.keypoints):
        return [], r
    k = r.keypoints.xy.cpu().numpy()
    return k, r


def establish_baseline(model, path, n_frames, conf):
    cap = cv2.VideoCapture(path)
    cs, rs = [], []
    for _ in range(n_frames):
        ok, fr = cap.read()
        if not ok:
            break
        k, _ = predict_kpts(model, fr, conf)
        if len(k) == 0:
            continue
        cx = float(np.median(k[:, 1, 0]))
        cy = float(np.median(k[:, 1, 1]))
        for i in range(len(k)):
            d = float(np.hypot(k[i, 0, 0] - cx, k[i, 0, 1] - cy))
            if 100 < d < 260:           # 合理范围过滤
                rs.append(d)
        cs.append((cx, cy))
    cap.release()
    if not cs or not rs:
        return None
    cx = float(np.median([c[0] for c in cs]))
    cy = float(np.median([c[1] for c in cs]))
    R = float(np.median(rs))
    return cx, cy, R, len(cs), len(rs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--fit-frames", type=int, default=40)
    ap.add_argument("--radius-table", default=r"D:\datasets\energy_rune\rune_circle_per_clip.json",
                    help="优先用这张表里的半径（更稳）")
    args = ap.parse_args()
    clip = args.clip.zfill(2)

    path = read_clip(clip)
    if not path:
        print("[!] 找不到视频")
        return
    model = YOLO(args.model)
    base = establish_baseline(model, path, args.fit_frames, args.conf)
    if base is None:
        print("[!] 基准圆建立失败")
        return
    cx, cy, R, nc, nr = base

    # 半径优先用标定表（模型的关键点半径偶尔会飘）
    import json
    R_src = f"模型 {R:.1f}"
    try:
        tbl = json.load(open(args.radius_table, encoding="utf-8"))
        if clip in tbl and tbl[clip]:
            R = float(tbl[clip]["radius"])
            R_src = f"标定表 {R:.1f}"
    except Exception:
        pass
    print(f"clip{clip} 基准圆: 圆心 ({cx:.1f}, {cy:.1f}) [模型]  半径 {R_src} px  "
          f"（{nc} 帧中心样本）")

    out_dir = config.RUNS / f"pose2fix_c{clip}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(path)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ff = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
         "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{W}x{H}",
         "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-",
         "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_dir / "annotated.mp4")],
        stdin=subprocess.PIPE)

    n = 0
    devs = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        k, r = predict_kpts(model, fr, args.conf)
        vis = fr.copy()
        cv2.circle(vis, (int(cx), int(cy)), int(R), (0, 255, 255), 2)
        cv2.drawMarker(vis, (int(cx), int(cy)), (0, 255, 255), cv2.MARKER_CROSS, 22, 2)
        cv2.putText(vis, f"center=({cx:.0f},{cy:.0f})  R={R:.0f}px  [fixed]",
                    (int(cx - 110), int(cy - R - 12)), FONT, 0.55, (0, 255, 255), 2)
        if len(k):
            cl = r.boxes.cls.cpu().numpy().astype(int)
            cf = r.boxes.conf.cpu().numpy()
            for i in range(len(k)):
                bx, by = k[i, 0]
                nm = r.names[int(cl[i])]
                col = (255, 190, 40) if nm == "blue" else (60, 60, 255)
                # 原始预测的中心
                cv2.circle(vis, (int(bx), int(by)), 4, col, -1)
                # 投影到基准圆
                vx, vy = bx - cx, by - cy
                d = np.hypot(vx, vy)
                if d > 1e-6:
                    nx, ny = cx + R * vx / d, cy + R * vy / d
                    devs.append(abs(d - R))
                    cv2.line(vis, (int(bx), int(by)), (int(nx), int(ny)), (0, 255, 255), 1)
                    cv2.circle(vis, (int(nx), int(ny)), 30, col, 2)
                    cv2.drawMarker(vis, (int(nx), int(ny)), col, cv2.MARKER_CROSS, 12, 2)
                    cv2.putText(vis, f"{nm} {cf[i]:.2f}", (int(nx - 30), int(ny - 38)),
                                FONT, 0.55, (80, 230, 80), 2)
        ff.stdin.write(np.ascontiguousarray(vis).tobytes())
        n += 1
    cap.release()
    ff.stdin.close(); ff.wait(timeout=120)

    if devs:
        d = np.array(devs)
        print(f"  径向偏差: 中位 {np.median(d):.1f} px  均值 {d.mean():.1f}  p90 {np.percentile(d,90):.1f}")
    print(f"  {n} 帧 -> {out_dir / 'annotated.mp4'}")


if __name__ == "__main__":
    main()
