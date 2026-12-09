r"""
以"圆心 + 半径"为基准：对每个检测到的发光扇叶拟合圆，记录圆心/半径，
画出参考圆，并让输出框内接于该圆。

    python scripts\circle_baseline.py --source xxx.mp4 --name clip12_circle
    python scripts\circle_baseline.py --source D:\datasets\energy_rune\raw\12_*.mp4 --csv-only

输出：
    runs\<name>\annotated.mp4   画了圆和内接框的视频
    runs\<name>\circles.csv     逐帧记录的圆心/半径
    runs\<name>\summary.txt     半径统计
"""
import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predict as P
from ultralytics import YOLO
import config

FONT = cv2.FONT_HERSHEY_SIMPLEX


def led_mask(img, v_th=190, s_th=110):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.int16)
    s = hsv[:, :, 1].astype(np.int16)
    v = hsv[:, :, 2].astype(np.int16)
    return ((v > v_th) & (s > s_th)).astype(np.uint8) * 255


def fit_disc_circle(img, box):
    """在框周围找发光圆环，返回 (cx, cy, r)。找不到返回 None。"""
    rb = P.find_ring_near(img, box, win=2.6)
    if rb is None:
        return None
    cx, cy = (rb[0] + rb[2]) / 2, (rb[1] + rb[3]) / 2
    r = max(rb[2] - rb[0], rb[3] - rb[1]) / 2
    return cx, cy, r


def refine_radius(img, cx, cy, r):
    """用圆环上的发光点做最小二乘圆拟合，得到更准的半径。"""
    H, W = img.shape[:2]
    R = int(r * 1.35) + 4
    x1, y1 = max(0, int(cx - R)), max(0, int(cy - R))
    x2, y2 = min(W, int(cx + R)), min(H, int(cy + R))
    if x2 - x1 < 10 or y2 - y1 < 10:
        return cx, cy, r
    sub = led_mask(img[y1:y2, x1:x2])
    ys, xs = np.nonzero(sub)
    if len(xs) < 40:
        return cx, cy, r
    xs = xs + x1 - cx
    ys = ys + y1 - cy
    d = np.hypot(xs, ys)
    # 只保留接近圆周的点（环带）
    ring = (d > r * 0.55) & (d < r * 1.45)
    if ring.sum() < 30:
        return cx, cy, r
    xr, yr = xs[ring], ys[ring]
    # 最小二乘拟合 x^2+y^2+Dx+Ey+F=0
    A = np.c_[xr, yr, np.ones(len(xr))]
    b = -(xr ** 2 + yr ** 2)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return cx, cy, r
    D, E, F = sol
    ncx, ncy = -D / 2, -E / 2
    rr2 = ncx ** 2 + ncy ** 2 - F
    if rr2 <= 0:
        return cx, cy, r
    nr = float(np.sqrt(rr2))
    if not (0.6 * r <= nr <= 1.5 * r):
        return cx, cy, r
    return cx + ncx, cy + ncy, nr


def draw_circle_out(img, dets):
    """dets: [(cls_name, conf, cx, cy, r)]  画圆 + 内接方框"""
    vis = img.copy()
    for name, conf, cx, cy, r in dets:
        col = (255, 190, 40) if name == "blue" else (60, 60, 255)
        cv2.circle(vis, (int(cx), int(cy)), int(r), col, 2)
        cv2.drawMarker(vis, (int(cx), int(cy)), col, cv2.MARKER_CROSS, 12, 2)
        half = int(round(r))
        cv2.rectangle(vis, (int(cx) - half, int(cy) - half),
                      (int(cx) + half, int(cy) + half), (80, 230, 80), 1)
        label = f"{name} {conf:.2f} r={r:.0f}"
        cv2.putText(vis, label, (int(cx - half), max(16, int(cy - half) - 6)),
                    FONT, 0.55, (80, 230, 80), 2)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--model", default=str(config.BLADE_MODEL))
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--name", default="circle_baseline")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    out_dir = config.RUNS / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)

    src = args.source
    files = sorted(glob.glob(src)) if any(c in src for c in "*?[") else [src]
    rows = []

    for vi, path in enumerate(files):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print(f"[!] 打不开 {path}")
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        clip = os.path.basename(path).split("_")[0]

        ff = None
        vpath = None
        if not args.no_video:
            vpath = str(out_dir / (f"annotated.mp4" if len(files) == 1 else f"clip{clip}.mp4"))
            # 用 predict 的写法：ffmpeg 管 H.264
            try:
                import subprocess
                import imageio_ffmpeg
                ff = subprocess.Popen(
                    [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                     "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{W}x{H}",
                     "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-",
                     "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                     "-pix_fmt", "yuv420p", "-movflags", "+faststart", vpath],
                    stdin=subprocess.PIPE)
            except Exception:
                ff = None

        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            r = model(frame, verbose=False, conf=args.conf, device=0)[0]
            names = [r.names[int(c)] for c in r.boxes.cls]
            confs = [float(c) for c in r.boxes.conf]
            dets = []
            for (b, nm, cf) in zip(r.boxes.xyxy.tolist(), names, confs):
                c = fit_disc_circle(frame, list(b))
                if c is None:
                    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                    rad = max(b[2] - b[0], b[3] - b[1]) / 2
                else:
                    cx, cy, rad = c
                    cx, cy, rad = refine_radius(frame, cx, cy, rad)
                dets.append((nm, cf, cx, cy, rad))
                rows.append((os.path.basename(path), idx, nm, round(cf, 4),
                             round(cx, 1), round(cy, 1), round(rad, 1),
                             round(cx / W, 4), round(cy / H, 4), round(rad / min(W, H), 4)))
            vis = draw_circle_out(frame, dets)
            if ff is not None:
                ff.stdin.write(np.ascontiguousarray(vis).tobytes())
            idx += 1
            if idx % 100 == 0:
                print(f"  clip{clip} {idx}/{total}", flush=True)
        cap.release()
        if ff is not None:
            try:
                ff.stdin.close(); ff.wait(timeout=120)
            except Exception:
                pass
        print(f"clip{clip}: {idx} 帧")

    csv_path = out_dir / "circles.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "frame", "cls", "conf", "cx", "cy", "r_px",
                    "cx_norm", "cy_norm", "r_norm"])
        w.writerows(rows)

    if rows:
        rs = np.array([x[6] for x in rows])
        with open(out_dir / "summary.txt", "w", encoding="utf-8") as f:
            f.write(f"图片/视频: {len(files)}\n")
            f.write(f"检测圆数量: {len(rows)}\n")
            f.write(f"半径 px: 中位 {np.median(rs):.1f}  均值 {rs.mean():.1f} "
                    f"最小 {rs.min():.1f}  最大 {rs.max():.1f}  p90 {np.percentile(rs, 90):.1f}\n")
        print(f"\n圆记录: {csv_path}  ({len(rows)} 个)")
        print(f"半径统计: 中位 {np.median(rs):.1f} px  均值 {rs.mean():.1f}  "
              f"范围 {rs.min():.1f}~{rs.max():.1f}")


if __name__ == "__main__":
    main()
