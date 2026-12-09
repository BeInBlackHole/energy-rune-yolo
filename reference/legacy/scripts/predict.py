"""
推理脚本：检测发光扇叶，可选把框"吸附"到真实发光区域，并在 VS Code 里直接打开结果。

- 单张图片   -> 打开标注后的图
- 目录 / 视频 -> 采样若干帧拼成一张图打开（VS Code 不能播 .avi）

用法:
    python scripts\\predict.py --source datasets\\frames\\0013_c01_f0104.jpg
    python scripts\\predict.py --source datasets\\raw\\15_xxx.mp4 --sheet 16
    python scripts\\predict.py --source <路径> --no-refine     # 关掉框吸附
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import config  # noqa: E402

from ultralytics import YOLO  # noqa: E402

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def is_video(p):
    return Path(p).suffix.lower() in VIDEO_EXT


def video_frames(p):
    cap = cv2.VideoCapture(str(p))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return max(n, 1)


def expect_count(source):
    s = Path(source)
    if s.is_dir():
        return max(1, sum(1 for e in s.rglob("*") if e.suffix.lower() in IMG_EXT | VIDEO_EXT))
    if is_video(s):
        return video_frames(s)
    return 1


def _color_masks(img, v_th=210, s_th=120):
    """取最亮的盘心部分。阈值太松会把灯臂和光晕一起并进连通域，框就过大。

    注意：LED 亮度接近饱和（V 常在 250 以上），阈值抬到 200 以上后连通域
    形状基本不再变化，此时限制框大小要靠 --grow 或圆拟合，而不是继续抬阈值。
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0].astype(np.int16), hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)
    bright = (v > v_th) & (s > s_th)
    blue = (bright & (h >= 100) & (h <= 142)).astype(np.uint8)
    red = (bright & ((h <= 12) | (h >= 168))).astype(np.uint8)
    return blue, red


def fit_circle_box(img, box):
    """在检测框附近用 Hough 拟合扇叶圆，返回圆的外接框。

    比"质心吸附"稳：圆拟合直接锁定 LED 环本身，不会被灯臂的亮带把中心拉偏。
    """
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    ex, ey = bw * 0.35, bh * 0.35
    rx1 = max(0, int(cx - bw / 2 - ex))
    ry1 = max(0, int(cy - bh / 2 - ey))
    rx2 = min(W, int(cx + bw / 2 + ex))
    ry2 = min(H, int(cy + bh / 2 + ey))
    patch = img[ry1:ry2, rx1:rx2]
    if patch.shape[0] < 30 or patch.shape[1] < 30:
        return None
    gray = cv2.GaussianBlur(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), (7, 7), 1.5)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(20, patch.shape[0] * 0.5),
        param1=80, param2=22,
        minRadius=int(bw * 0.30), maxRadius=int(bw * 0.60),
    )
    if circles is None:
        return None
    cs = np.round(circles[0]).astype(int)
    best = min(cs, key=lambda t: np.hypot(t[0] + rx1 - cx, t[1] + ry1 - cy))
    gcx, gcy, rad = int(best[0]) + rx1, int(best[1]) + ry1, int(best[2])
    return [gcx - rad, gcy - rad, gcx + rad, gcy + rad]


def find_ring_near(img, box, win=2.6):
    """在检测框附近找一个"发光的圆环"，返回其外接框。

    与 fit_circle_box 的区别：用颜色掩膜而非灰度做 Hough，并校验环带填充率，
    只接受"环上确实是高亮像素"的圆，避免锁到暗盘的蚀刻纹路。
    """
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    rx1 = max(0, int(cx - bw * win / 2)); ry1 = max(0, int(cy - bh * win / 2))
    rx2 = min(W, int(cx + bw * win / 2)); ry2 = min(H, int(cy + bh * win / 2))
    if rx2 - rx1 < 40 or ry2 - ry1 < 40:
        return None
    patch = img[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.int16)
    v = hsv[:, :, 2].astype(np.int16)
    # 只认 LED 级别的高亮高饱和；阈值低了会锁到暗盘上的蚀刻圆纹
    m = ((v > 205) & (s > 135)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.GaussianBlur(m, (7, 7), 1.5)
    # 半径固定搜索 15~78 px。不能按画框大小推：画小了真实环会超上限被排除。
    rmin, rmax = 15, 78
    cs = cv2.HoughCircles(m, cv2.HOUGH_GRADIENT, dp=1.2, minDist=rmin,
                          param1=90, param2=22, minRadius=rmin, maxRadius=rmax)
    if cs is None:
        return None
    ph, pw = m.shape
    best = None
    for x, y, r in np.round(cs[0]).astype(int):
        if not (r <= x < pw - r and r <= y < ph - r):
            continue
        yy, xx = np.ogrid[max(0, y - r):min(ph, y + r), max(0, x - r):min(pw, x + r)]
        d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
        band = (d > r * 0.62) & (d < r * 1.02)
        if band.sum() == 0:
            continue
        vv = v[max(0, y - r):min(ph, y + r), max(0, x - r):min(pw, x + r)]
        fill = float((vv > 200)[band].mean())
        if fill < 0.38:
            continue
        gcx, gcy = x + rx1, y + ry1
        dist = np.hypot(gcx - cx, gcy - cy)
        if dist > max(bw, bh) * 1.3:
            continue
        score = fill - dist / (max(bw, bh) * 4)
        if best is None or score > best[0]:
            best = (score, gcx, gcy, r)
    if best is None:
        return None
    _, gcx, gcy, r = best
    return [gcx - r, gcy - r, gcx + r, gcy + r]


def refine_boxes(img, boxes, margin=0, grow=1.15, v_th=200, s_th=120, win=2.0, mode="adaptive"):
    """把检测框校正到真实发光扇叶盘上。

    mode:
        "centroid" —— 发光质心对齐（默认，实测视觉更稳）
        "circle"   —— Hough 圆拟合（个别帧会锁到更大的圆，把灯臂框进去）
        "none"     —— 不校正，直接用模型原始框
    """
    if mode == "none":
        return [list(b) for b in boxes]

    H, W = img.shape[:2]
    blue, red = _color_masks(img, v_th, s_th)
    out = []
    for (x1, y1, x2, y2) in boxes:
        if mode in ("ring", "auto", "adaptive"):
            rb = find_ring_near(img, (x1, y1, x2, y2))
            # auto/adaptive 模式：吸附到的圆尺寸必须和框接近，否则认为锁错了圆
            if rb is not None and mode in ("auto", "adaptive"):
                bm = max(x2 - x1, y2 - y1)
                rm = max(rb[2] - rb[0], rb[3] - rb[1])
                if not (0.55 * bm <= rm <= 1.6 * bm):
                    rb = None
            # adaptive：框已经贴近圆环（偏差小）就不动，避免把对的框推歪
            if rb is not None and mode == "adaptive":
                d = np.hypot((rb[0] + rb[2]) / 2 - (x1 + x2) / 2,
                             (rb[1] + rb[3]) / 2 - (y1 + y2) / 2)
                bm2 = max(x2 - x1, y2 - y1)
                if d < max(8.0, 0.12 * bm2):
                    out.append([x1, y1, x2, y2])
                    continue
            if rb is not None:
                if grow != 1.0:
                    rcx, rcy = (rb[0] + rb[2]) / 2, (rb[1] + rb[3]) / 2
                    hw, hh = (rb[2] - rb[0]) * grow / 2, (rb[3] - rb[1]) * grow / 2
                    rb = [rcx - hw, rcy - hh, rcx + hw, rcy + hh]
                out.append([rb[0] - margin, rb[1] - margin, rb[2] + margin, rb[3] + margin])
                continue
        if mode == "circle":
            cb = fit_circle_box(img, (x1, y1, x2, y2))
            if cb is not None:
                if grow != 1.0:
                    ccx, ccy = (cb[0] + cb[2]) / 2, (cb[1] + cb[3]) / 2
                    hw, hh = (cb[2] - cb[0]) * grow / 2, (cb[3] - cb[1]) * grow / 2
                    cb = [ccx - hw, ccy - hh, ccx + hw, ccy + hh]
                out.append([cb[0] - margin, cb[1] - margin, cb[2] + margin, cb[3] + margin])
                continue

        if mode == "auto":
            # 没找到可信圆环：按实测的系统性偏差平移（dx=0.209w, dy=0.263h）
            bw0, bh0 = x2 - x1, y2 - y1
            sx = x1 + 0.209 * bw0
            sy = y1 + 0.263 * bh0
            out.append([sx - margin, sy - margin,
                        sx + bw0 + margin, sy + bh0 + margin])
            continue

        if mode == "adaptive":
            # 没有圆环可参考：用框内发光质心估计偏移，只有偏差够大才修正
            bw0, bh0 = x2 - x1, y2 - y1
            cx0, cy0 = (x1 + x2) / 2, (y1 + y2) / 2
            ix1, iy1 = max(0, int(x1)), max(0, int(y1))
            ix2, iy2 = min(W, int(x2)), min(H, int(y2))
            est = None
            if ix2 > ix1 and iy2 > iy1:
                nb = int(blue[iy1:iy2, ix1:ix2].sum())
                nr = int(red[iy1:iy2, ix1:ix2].sum())
                m0 = blue if nb >= nr else red
                wx1 = int(max(0, cx0 - bw0 * 0.9)); wy1 = int(max(0, cy0 - bh0 * 0.9))
                wx2 = int(min(W, cx0 + bw0 * 0.9)); wy2 = int(min(H, cy0 + bh0 * 0.9))
                sub = m0[wy1:wy2, wx1:wx2]
                if int(sub.sum()) >= 60:
                    ys, xs = np.nonzero(sub)
                    est = (xs.mean() + wx1, ys.mean() + wy1)
            if est is not None:
                d = np.hypot(est[0] - cx0, est[1] - cy0)
                if d > max(10.0, 0.16 * max(bw0, bh0)):
                    out.append([est[0] - bw0 / 2 - margin, est[1] - bh0 / 2 - margin,
                                est[0] + bw0 / 2 + margin, est[1] + bh0 / 2 + margin])
                    continue
            else:
                # 完全没有参考：用常数偏移兜底
                out.append([x1 + 0.209 * bw0 - margin, y1 + 0.263 * bh0 - margin,
                            x1 + 0.209 * bw0 + bw0 + margin, y1 + 0.263 * bh0 + bh0 + margin])
                continue
            out.append([x1, y1, x2, y2])
            continue

        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(W, int(x2)), min(H, int(y2))
        if ix2 <= ix1 or iy2 <= iy1:
            out.append([x1, y1, x2, y2])
            continue
        nb = int(blue[iy1:iy2, ix1:ix2].sum())
        nr = int(red[iy1:iy2, ix1:ix2].sum())
        m = blue if nb >= nr else red

        rx1 = int(max(0, cx - bw * win / 2))
        ry1 = int(max(0, cy - bh * win / 2))
        rx2 = int(min(W, cx + bw * win / 2))
        ry2 = int(min(H, cy + bh * win / 2))
        sub = m[ry1:ry2, rx1:rx2]
        if int(sub.sum()) < 60:
            out.append([x1, y1, x2, y2])
            continue

        ys, xs = np.nonzero(sub)
        ncx, ncy = xs.mean() + rx1, ys.mean() + ry1
        # 已经对准的框不要动：右侧扇叶的标注本来就准，硬移反而推歪
        if np.hypot(ncx - cx, ncy - cy) < 10:
            out.append([x1, y1, x2, y2])
            continue
        nw, nh = bw * grow, bh * grow
        out.append([ncx - nw / 2 - margin, ncy - nh / 2 - margin,
                    ncx + nw / 2 + margin, ncy + nh / 2 + margin])
    return out


def draw(img, boxes, names, confs):
    vis = img.copy()
    for (x1, y1, x2, y2), nm, cf in zip(boxes, names, confs):
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        cv2.rectangle(vis, p1, p2, (0, 255, 0), 2)
        label = f"{nm} {cf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(th + 4, p1[1])
        cv2.rectangle(vis, (p1[0], ty - th - 4), (p1[0] + tw + 4, ty), (0, 255, 0), -1)
        cv2.putText(vis, label, (p1[0] + 2, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return vis


def build_sheet(tiles, out_path, cols=3, tile_w=660):
    if not tiles:
        return None
    h = int(tiles[0].shape[0] * tile_w / tiles[0].shape[1])
    tiles = [cv2.resize(t, (tile_w, h)) for t in tiles]
    blank = np.zeros_like(tiles[0])
    while len(tiles) % cols:
        tiles.append(blank.copy())
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out_path


def open_in_vscode(target):
    import shutil
    import subprocess

    if not target:
        return
    exe = shutil.which("code") or r"D:\Users\Beinblackhole\AppData\Local\Programs\Microsoft VS Code\bin\code.cmd"
    try:
        subprocess.run([exe, "-r", str(target)], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"已在 VS Code 打开: {target}")
    except Exception as e:  # noqa: BLE001
        print(f"[!] 自动打开失败（{e}），手动点: {target}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="图片 / 目录 / 视频路径")
    ap.add_argument("--model", default=str(config.BLADE_MODEL))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="predict")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--open", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sheet", type=int, default=12, help="目录/视频采样帧数，0=不出拼图")
    ap.add_argument("--video", action=argparse.BooleanOptionalAction, default=True,
                    help="视频输入时输出带框的 mp4（默认开）")
    ap.add_argument("--refine", action=argparse.BooleanOptionalAction, default=True,
                    help="是否校正检测框（默认开）")
    ap.add_argument("--refine-mode", choices=["centroid", "circle", "ring", "auto", "adaptive", "none"], default="adaptive",
                    help="校正方式：centroid=发光质心（默认） circle=Hough圆拟合 none=不校正")
    ap.add_argument("--grow", type=float, default=1.25, help="吸附后尺寸放大倍数（默认 1.25）")
    ap.add_argument("--v-thresh", type=int, default=200, help="亮度阈值，越高框越紧（默认 200）")
    ap.add_argument("--s-thresh", type=int, default=120, help="饱和度阈值（默认 120）")
    args = ap.parse_args()

    if not Path(args.model).exists():
        print(f"[!] 模型不存在: {args.model}")
        sys.exit(1)

    out_dir = config.RUNS / args.name
    if not args.no_save and out_dir.exists():
        for p in out_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in (IMG_EXT | VIDEO_EXT):
                try:
                    p.unlink()
                except OSError:
                    pass
    out_dir.mkdir(parents=True, exist_ok=True)

    video_like = Path(args.source).is_dir() or is_video(args.source)
    total_expect = expect_count(args.source)
    stride = max(1, total_expect // args.sheet) if args.sheet > 0 and video_like else 1

    model = YOLO(args.model)
    results = model.predict(source=args.source, conf=args.conf, device=args.device,
                            save=False, verbose=False, stream=True)

    # 视频输出：优先用 ffmpeg 写 H.264（浏览器可直接播放）；
    # 没有 ffmpeg 时退回 cv2 的 mp4v（部分播放器/浏览器不支持）
    writer = None
    video_path = None
    ff = None
    if video_like and is_video(args.source) and args.video and not args.no_save:
        cap0 = cv2.VideoCapture(str(args.source))
        fps = cap0.get(cv2.CAP_PROP_FPS) or 30.0
        vw = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap0.release()
        video_path = os.path.join(out_dir, "annotated.mp4")
        try:
            import imageio_ffmpeg, subprocess
            ff = subprocess.Popen(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                 "-f", "rawvideo", "-vcodec", "rawvideo",
                 "-s", f"{vw}x{vh}", "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-",
                 "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", video_path],
                stdin=subprocess.PIPE)
        except Exception:
            ff = None
            writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (vw, vh))
            if not writer.isOpened():
                print("[!] 无法创建视频文件，试试 --no-video")
                writer = None

    tiles, idx, frames_with_det, total_objs, printed = [], 0, 0, 0, 0
    first_saved = None

    for r in results:
        img = r.orig_img
        names = [r.names[int(c)] for c in r.boxes.cls]
        confs = [float(c) for c in r.boxes.conf]
        boxes = [list(b) for b in r.boxes.xyxy.tolist()]
        if args.refine and boxes:
            boxes = refine_boxes(img, boxes, grow=args.grow,
                                 v_th=args.v_thresh, s_th=args.s_thresh,
                                 mode=args.refine_mode if args.refine else "none")

        n = len(boxes)
        total_objs += n
        if n:
            frames_with_det += 1
            if printed < 12:
                parts = [f"{nm}({(b[0]+b[2])/2:.0f},{(b[1]+b[3])/2:.0f}) {cf:.2f}"
                         for b, nm, cf in zip(boxes, names, confs)]
                print(f"{Path(getattr(r, 'path', '?')).name}: {n} -> " + " | ".join(parts))
                printed += 1

        want_tile = video_like and args.sheet > 0 and idx % stride == 0 and len(tiles) < args.sheet
        if writer is not None or ff is not None or want_tile or (not video_like and not args.no_save):
            vis = draw(img, boxes, names, confs)
            if ff is not None:
                ff.stdin.write(np.ascontiguousarray(vis).tobytes())
            elif writer is not None:
                writer.write(vis)
            if not video_like and not args.no_save:
                first_saved = os.path.join(out_dir, "result.jpg")
                cv2.imwrite(first_saved, vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if want_tile:
                cv2.putText(vis, f"f{idx}", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                tiles.append(vis.copy())
        idx += 1

    if ff is not None:
        try:
            ff.stdin.close()
            ff.wait(timeout=120)
        except Exception:
            pass
    if writer is not None:
        writer.release()

    print(f"\n处理 {idx} 帧，{frames_with_det} 帧有检出（{100*frames_with_det/max(idx,1):.0f}%），共 {total_objs} 个目标")

    if args.no_save:
        return

    target = None
    if video_path and os.path.exists(video_path):
        size_mb = os.path.getsize(video_path) / 1e6
        print(f"视频 -> {video_path}  ({size_mb:.1f} MB)")
        target = video_path
        if args.sheet > 0 and tiles:
            sheet = build_sheet(tiles, str(out_dir / "sheet.jpg"))
            print(f"拼图 -> {sheet}  ({len(tiles)} 帧)")
    elif video_like and args.sheet > 0 and tiles:
        target = build_sheet(tiles, str(out_dir / "sheet.jpg"))
        print(f"拼图 -> {target}  ({len(tiles)} 帧)")
    elif first_saved:
        target = first_saved
        print(f"结果 -> {target}")

    if target and args.open:
        if str(target).lower().endswith((".mp4", ".avi")):
            try:
                os.startfile(str(target))  # 用系统默认播放器播放
                print(f"已用系统播放器打开: {target}")
            except Exception as e:  # noqa: BLE001
                print(f"[!] 打开失败（{e}），手动双击: {target}")
        else:
            open_in_vscode(target)


if __name__ == "__main__":
    main()
