r"""
以机关中心为圆心、到发光扇叶中心的距离为半径，拟合基准圆。

流程：
  1. 前 N 帧收集所有检测到的扇叶中心
  2. 鲁棒最小二乘拟合圆（剔除离群点）
  3. 得到一个基准圆 (cx, cy, R)
  4. 后续帧把每片扇叶的检测中心沿径向投影到该圆上，作为"标准位置"
  5. 画大圆 + 投影后的框，并把基准存成 JSON

    python scripts\rune_circle.py --source <video> --name rune_c12
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import predict as P
from ultralytics import YOLO

FONT = cv2.FONT_HERSHEY_SIMPLEX


def fit_circle_kasa(pts):
    """代数最小二乘圆拟合。pts: Nx2"""
    x, y = pts[:, 0], pts[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x ** 2 + y ** 2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    r2 = c + cx ** 2 + cy ** 2
    if r2 <= 0:
        return None
    return float(cx), float(cy), float(np.sqrt(r2))


def robust_fit(pts, iters=8):
    """迭代剔除离群点后拟合圆。"""
    p = pts.copy()
    best = None
    for _ in range(iters):
        if len(p) < 3:
            break
        c = fit_circle_kasa(p)
        if c is None:
            break
        cx, cy, r = c
        d = np.abs(np.hypot(p[:, 0] - cx, p[:, 1] - cy) - r)
        keep = d < max(6.0, 2.2 * d.std() if d.std() > 0 else 6.0)
        best = (cx, cy, r, len(p), float(d.mean()), float(d.max()))
        if keep.sum() == len(p) or keep.sum() < 3:
            break
        p = p[keep]
    return best


def collect_centers(model, video, n_frames, conf=0.5):
    """收集扇叶中心。

    经验：模型框中心一致性极高（残差 ~0.3px），适合做几何拟合；
    但相对真实发光环有系统性偏差。所以这里同时返回两者的偏移量，
    用于拟合后校准圆心。
    """
    cap = cv2.VideoCapture(video)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pts = []
    offs = []
    i = 0
    while i < n_frames:
        ok, fr = cap.read()
        if not ok:
            break
        r = model(fr, verbose=False, conf=conf, device=0)[0]
        for b in r.boxes.xyxy.tolist():
            bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            pts.append([bx, by])
            rb = P.find_ring_near(fr, list(b))
            if rb is not None:
                offs.append([(rb[0] + rb[2]) / 2 - bx, (rb[1] + rb[3]) / 2 - by])
        i += 1
    cap.release()
    off = np.array(offs, dtype=np.float32) if offs else np.zeros((0, 2), np.float32)
    return np.array(pts, dtype=np.float32), (W, H, fps, total), off


def project_onto_circle(pt, cx, cy, R):
    vx, vy = pt[0] - cx, pt[1] - cy
    n = np.hypot(vx, vy)
    if n < 1e-6:
        return None
    return cx + R * vx / n, cy + R * vy / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--model", default=str(config.BLADE_MODEL))
    ap.add_argument("--fit-frames", type=int, default=40, help="用前多少帧拟合基准圆")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--name", default="rune_circle")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    out_dir = config.RUNS / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)

    pts, (W, H, fps, total), offs = collect_centers(model, args.source, args.fit_frames, args.conf)
    print(f"前 {args.fit_frames} 帧共收集 {len(pts)} 个扇叶中心")
    fit = robust_fit(pts)
    if fit is None:
        print("[!] 拟合失败，样本不足")
        return
    cx, cy, R, ninl, mean_err, max_err = fit
    dx_off = dy_off = 0.0
    # 用"发光环中心 - 框中心"的中位偏移校准圆心
    if len(offs):
        dx, dy = float(np.median(offs[:, 0])), float(np.median(offs[:, 1]))
        print(f"偏移校准: dx={dx:+.1f} dy={dy:+.1f}（{len(offs)} 个环中心样本）")
        cx += dx
        cy += dy
        dx_off, dy_off = dx, dy
    print(f"基准圆: 圆心 ({cx:.1f}, {cy:.1f})  半径 {R:.1f} px  "
          f"内点 {ninl}/{len(pts)}  平均残差 {mean_err:.1f}  最大 {max_err:.1f}")

    json.dump({"center": [round(cx, 2), round(cy, 2)], "radius": round(R, 2),
               "image_size": [W, H], "fit_frames": args.fit_frames,
               "inliers": ninl, "mean_residual": round(mean_err, 2),
               "source": os.path.basename(args.source)},
              open(out_dir / "baseline_circle.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # 全片应用：投影到基准圆
    cap = cv2.VideoCapture(args.source)
    ff = None
    vpath = None
    if not args.no_video:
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

    residuals = []
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        r = model(fr, verbose=False, conf=args.conf, device=0)[0]
        vis = fr.copy()
        # 基准圆
        cv2.circle(vis, (int(cx), int(cy)), int(R), (60, 220, 255), 2)
        cv2.drawMarker(vis, (int(cx), int(cy)), (60, 220, 255), cv2.MARKER_CROSS, 18, 2)
        cv2.putText(vis, f"rune center  R={R:.0f}px", (int(cx - 90), int(cy - R - 12)),
                    FONT, 0.55, (60, 220, 255), 2)
        for b, nm, cf in zip(r.boxes.xyxy.tolist(),
                             [r.names[int(c)] for c in r.boxes.cls],
                             [float(c) for c in r.boxes.conf]):
            bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            bx += dx_off
            by += dy_off
            bw, bh = b[2] - b[0], b[3] - b[1]
            # 原始检测（细灰框）
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (170, 170, 170), 1)
            pr = project_onto_circle((bx, by), cx, cy, R)
            if pr is None:
                continue
            nx, ny = pr
            residuals.append(float(np.hypot(nx - bx, ny - by)))
            col = (255, 190, 40) if nm == "blue" else (60, 60, 255)
            cv2.line(vis, (int(bx), int(by)), (int(nx), int(ny)), (0, 255, 255), 1)
            cv2.circle(vis, (int(nx), int(ny)), int(max(bw, bh) / 2), col, 2)
            cv2.drawMarker(vis, (int(nx), int(ny)), col, cv2.MARKER_CROSS, 10, 2)
            half = max(bw, bh) / 2
            cv2.rectangle(vis, (int(nx - half), int(ny - half)),
                          (int(nx + half), int(ny + half)), (80, 230, 80), 1)
            cv2.putText(vis, f"{nm} {cf:.2f}", (int(nx - half), max(16, int(ny - half) - 5)),
                        FONT, 0.5, (80, 230, 80), 2)
        if ff is not None:
            ff.stdin.write(np.ascontiguousarray(vis).tobytes())
        idx += 1
        if idx % 100 == 0:
            print(f"  {idx}/{total}", flush=True)
    cap.release()
    if ff is not None:
        try:
            ff.stdin.close(); ff.wait(timeout=120)
        except Exception:
            pass

    if residuals:
        rr = np.array(residuals)
        print(f"\n径向修正量: 中位 {np.median(rr):.1f} px  均值 {rr.mean():.1f}  "
              f"p90 {np.percentile(rr, 90):.1f}  最大 {rr.max():.1f}")
    print(f"输出 -> {out_dir}")
    print(f"基准圆 -> {out_dir / 'baseline_circle.json'}")


if __name__ == "__main__":
    main()
