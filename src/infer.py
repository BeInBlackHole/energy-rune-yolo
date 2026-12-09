"""通用推理入口：对任意视频、图片或图片目录跑预置权重，输出标注结果。

用法：
    python src/infer.py --source clip.mp4
    python src/infer.py --source clip.mp4 --conf 0.4 --weights models/v19_original_best.pt
    python src/infer.py --source images/            # 目录批量
    python src/infer.py --source frame.jpg --device cpu

输出：
    runtime/infer/<名称>/<文件名>_annotated.mp4    标注视频
    runtime/infer/<名称>/detections.csv            逐帧检测统计
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import sys

import cv2
import imageio_ffmpeg

from project import CALIBRATED, NO_WINDOW, RUNTIME, device, set_runtime

VIDEO_SUFFIXES = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.webm'}
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp'}
TEAM_COLORS = {0: (67, 170, 255), 1: (255, 105, 90)}
DEFAULT_COLOR = (90, 220, 120)
KEYPOINT_COLORS = ((83, 214, 255), (255, 212, 67))


def parse_args():
    parser = argparse.ArgumentParser(description='对任意视频或图片跑 YOLO 推理并输出标注结果。')
    parser.add_argument('--source', required=True, type=Path, help='视频文件、图片文件或图片目录')
    parser.add_argument('--weights', type=Path, default=CALIBRATED, help='权重路径，默认用随仓库的校正版权重')
    parser.add_argument('--conf', type=float, default=0.25, help='置信度阈值，默认 0.25')
    parser.add_argument('--imgsz', type=int, default=640, help='推理尺寸，默认 640')
    parser.add_argument('--batch', type=int, default=8, help='视频批大小，默认 8')
    parser.add_argument('--name', help='输出子目录名，默认取输入文件名')
    parser.add_argument('--device', help='0 或 cpu，默认自动检测')
    return parser.parse_args()


def annotate(frame, result):
    """在帧上画框和关键点，返回 (画好的帧, 检测数, 各类计数)。"""
    canvas = frame.copy()
    boxes = getattr(result, 'boxes', None)
    if boxes is None or len(boxes) == 0:
        return canvas, 0, {}

    data = boxes.data.cpu().numpy()
    counts = {}
    for row in data:
        x1, y1, x2, y2 = (int(v) for v in row[:4])
        confidence = float(row[4])
        label_id = int(row[5])
        counts[label_id] = counts.get(label_id, 0) + 1
        color = TEAM_COLORS.get(label_id, DEFAULT_COLOR)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        text = f'{label_id} {confidence:.2f}'
        (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(0, y1 - height - 6)
        cv2.rectangle(canvas, (x1, top), (x1 + width + 4, y1), color, -1)
        cv2.putText(canvas, text, (x1 + 2, max(height + 2, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)

    keypoints = getattr(result, 'keypoints', None)
    if keypoints is not None and getattr(keypoints, 'data', None) is not None:
        for person in keypoints.data.cpu().numpy():
            for index, point in enumerate(person):
                if len(point) < 3 or point[2] < 0.5:
                    continue
                center = (int(point[0]), int(point[1]))
                color = KEYPOINT_COLORS[index % len(KEYPOINT_COLORS)]
                cv2.circle(canvas, center, 6, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.circle(canvas, center, 4, color, -1, cv2.LINE_AA)
    return canvas, len(data), counts


def run_video(model, source, output, args, compute_device):
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise SystemExit(f'无法打开视频: {source}')

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    if not 1.0 <= fps <= 240.0:
        print(f'warning: 读不到有效帧率（{fps}），按 30 FPS 处理', flush=True)
        fps = 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if width <= 0 or height <= 0:
        raise SystemExit(f'读不到视频尺寸: {source}')

    target = output / f'{source.stem}_annotated.mp4'
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y',
               '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{width}x{height}',
               '-r', f'{fps}', '-i', '-', '-an',
               '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(target)]

    rows = []
    index = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE, creationflags=NO_WINDOW) as process:
        assert process.stdin is not None
        try:
            while True:
                frames = []
                for _ in range(max(1, args.batch)):
                    ok, frame = capture.read()
                    if not ok:
                        break
                    frames.append(frame)
                if not frames:
                    break
                results = model.predict(frames, imgsz=args.imgsz, conf=args.conf,
                                        device=compute_device, verbose=False)
                for frame, result in zip(frames, results):
                    index += 1
                    canvas, count, counts = annotate(frame, result)
                    process.stdin.write(canvas.tobytes())
                    rows.append({'frame': index, 'detections': count,
                                 'class_0': counts.get(0, 0), 'class_1': counts.get(1, 0)})
                    if index % 30 == 0:
                        print(f'  {index}/{total or "?"} 帧', flush=True)
        finally:
            capture.release()
            process.stdin.close()
        if process.wait() != 0:
            raise SystemExit('ffmpeg 编码失败')

    report = output / 'detections.csv'
    with report.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['frame', 'detections', 'class_0', 'class_1'])
        writer.writeheader()
        writer.writerows(rows)

    detected = sum(1 for row in rows if row['detections'])
    print(f'\n完成：{index} 帧，{detected} 帧有检测')
    print(f'  视频: {target}')
    print(f'  统计: {report}')
    return target


def run_image(model, source, output, args, compute_device):
    image = cv2.imread(str(source))
    if image is None:
        print(f'跳过（无法读取）: {source}', flush=True)
        return None
    result = model.predict(image, imgsz=args.imgsz, conf=args.conf,
                           device=compute_device, verbose=False)[0]
    canvas, count, _ = annotate(image, result)
    target = output / f'{source.stem}_annotated{source.suffix or ".jpg"}'
    cv2.imwrite(str(target), canvas)
    print(f'  完成: {source.name} -> {target.name}（{count} 个目标）', flush=True)
    return target


def main():
    args = parse_args()
    set_runtime()

    source = args.source.expanduser()
    if not source.exists():
        raise SystemExit(f'输入不存在: {source}')
    weights = args.weights.expanduser()
    if not weights.is_file():
        raise SystemExit(f'权重不存在: {weights}（仓库 models/ 下有三个 .pt）')

    compute_device = args.device if args.device else device()
    name = args.name or source.stem
    output = RUNTIME / 'infer' / name
    output.mkdir(parents=True, exist_ok=True)

    print(f'权重  : {weights}')
    print(f'设备  : {compute_device}')
    print(f'输出  : {output}')

    from ultralytics import YOLO
    model = YOLO(str(weights))

    if source.is_dir():
        files = sorted(p for p in source.iterdir()
                       if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES | VIDEO_SUFFIXES)
        if not files:
            raise SystemExit(f'目录里没有可处理的图片或视频: {source}')
        print(f'共 {len(files)} 个文件')
        for path in files:
            if path.suffix.lower() in VIDEO_SUFFIXES:
                run_video(model, path, output, args, compute_device)
            else:
                run_image(model, path, output, args, compute_device)
        print(f'\n全部完成，输出在: {output}')
        return

    suffix = source.suffix.lower()
    if suffix in VIDEO_SUFFIXES:
        run_video(model, source, output, args, compute_device)
    elif suffix in IMAGE_SUFFIXES:
        run_image(model, source, output, args, compute_device)
    else:
        raise SystemExit(f'不认识的文件类型: {suffix}（支持 {sorted(VIDEO_SUFFIXES | IMAGE_SUFFIXES)}）')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
