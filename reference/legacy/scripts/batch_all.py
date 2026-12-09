"""
批量跑完 raw 目录下全部原始视频，每段输出一份带框 mp4，并汇总统计。

用法:
    python scripts\\batch_all.py
    python scripts\\batch_all.py --conf 0.3 --no-video
"""
import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import predict as P  # noqa: E402

from ultralytics import YOLO  # noqa: E402

RAW = r"D:\datasets\energy_rune\raw"
OUT_ROOT = r"D:\yolo-runs\all_clips"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.BLADE_MODEL))
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--grow", type=float, default=1.15)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT_ROOT, exist_ok=True)
    model = YOLO(args.model)
    vids = sorted(glob.glob(os.path.join(RAW, "*.mp4")))
    print(f"共 {len(vids)} 段视频，模型 {os.path.basename(args.model)}\n")

    summary = []
    t_all = time.time()

    for vi, v in enumerate(vids, 1):
        clip = os.path.basename(v)[:2]
        out_dir = os.path.join(OUT_ROOT, f"clip{clip}")
        os.makedirs(out_dir, exist_ok=True)

        cap = cv2.VideoCapture(v)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 优先 ffmpeg 写 H.264（浏览器可播），否则退回 cv2 mp4v
        writer = None
        ffw = None
        if not args.no_video:
            vpath = os.path.join(out_dir, "annotated.mp4")
            try:
                import imageio_ffmpeg, subprocess
                ffw = subprocess.Popen(
                    [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                     "-f", "rawvideo", "-vcodec", "rawvideo",
                     "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-",
                     "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                     "-pix_fmt", "yuv420p", "-movflags", "+faststart", vpath],
                    stdin=subprocess.PIPE)
            except Exception:
                ffw = None
                writer = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

        n_frames = n_det = n_obj = 0
        confs = []
        t0 = time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            r = model(frame, verbose=False, conf=args.conf, imgsz=args.imgsz, device=0)[0]
            names = [r.names[int(c)] for c in r.boxes.cls]
            cf = [float(c) for c in r.boxes.conf]
            boxes = [list(b) for b in r.boxes.xyxy.tolist()]
            if boxes:
                boxes = P.refine_boxes(frame, boxes, grow=args.grow)
                n_det += 1
                n_obj += len(boxes)
                confs += cf
            vis = P.draw(frame, boxes, names, cf)
            if ffw is not None:
                ffw.stdin.write(np.ascontiguousarray(vis).tobytes())
            elif writer is not None:
                writer.write(vis)
            n_frames += 1
            if n_frames % 100 == 0:
                print(f"  clip{clip} {n_frames}/{total}", flush=True)
        cap.release()
        if ffw is not None:
            try:
                ffw.stdin.close(); ffw.wait(timeout=120)
            except Exception:
                pass
        if writer is not None:
            writer.release()

        dt = time.time() - t0
        summary.append({
            "clip": clip, "frames": n_frames, "det": n_det,
            "obj": n_obj, "conf": (sum(confs) / len(confs)) if confs else 0.0,
            "sec": dt,
        })
        print(f"[{vi}/{len(vids)}] clip{clip}: {n_frames} 帧, 检出 {n_det} "
              f"({100*n_det/max(n_frames,1):.0f}%), {n_obj} 目标, {dt:.0f}s", flush=True)

    tf = sum(s["frames"] for s in summary)
    td = sum(s["det"] for s in summary)
    to = sum(s["obj"] for s in summary)
    print(f"\n{'='*58}")
    print(f"{'clip':<6}{'帧数':<8}{'有检出':<9}{'检出率':<9}{'目标数':<8}{'平均conf'}")
    print("-" * 58)
    for s in summary:
        print(f"{s['clip']:<6}{s['frames']:<8}{s['det']:<9}"
              f"{100*s['det']/max(s['frames'],1):<9.0f}{s['obj']:<8}{s['conf']:.2f}")
    print("-" * 58)
    print(f"{'合计':<5}{tf:<8}{td:<9}{100*td/max(tf,1):<9.0f}{to:<8}")
    print(f"\n总耗时 {time.time()-t_all:.0f}s   输出 {OUT_ROOT}")

    md = os.path.join(OUT_ROOT, "summary.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write("# 全片段检测汇总\n\n")
        f.write(f"- 模型: `{args.model}`\n- conf: {args.conf}\n- 校正: 质心 grow={args.grow}\n\n")
        f.write("| clip | 帧数 | 有检出 | 检出率 | 目标数 | 平均conf |\n|---|---|---|---|---|---|\n")
        for s in summary:
            f.write(f"| {s['clip']} | {s['frames']} | {s['det']} | "
                    f"{100*s['det']/max(s['frames'],1):.0f}% | {s['obj']} | {s['conf']:.2f} |\n")
        f.write(f"| **合计** | **{tf}** | **{td}** | **{100*td/max(tf,1):.0f}%** | **{to}** | — |\n")
    print("汇总 ->", md)


if __name__ == "__main__":
    main()
