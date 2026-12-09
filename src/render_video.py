import argparse
from collections import Counter
import csv
from pathlib import Path
import re
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from project import CALIBRATED, NO_WINDOW, ORIGINAL, RUNTIME, device, local_path, set_runtime


SOURCE = local_path('raw_videos')
CLIPS = tuple(f'{number:02}' for number in range(1, 17))
PANEL_TITLES = ('原 v19', '候选 v19')
FPS, BATCH, CONFIDENCE = 30, 8, 0.25
PANEL_WIDTH, PANEL_HEIGHT = 800, 450
WIDTH, HEIGHT, TOP = 1600, 590, 78
BACK = (21, 25, 34)
BLADE = (255, 214, 83)
HUB = (67, 212, 255)
TEAM = {0: (255, 170, 67), 1: (90, 105, 255)}

# 标题需要中文字形，按平台依次回退；全都没有时退到 Pillow 内置字体，
# 宁可在 Linux 上出现方框，也不要因为缺字体直接崩掉。
FONT_CANDIDATES = {
    'regular': (
        'C:/Windows/Fonts/msyh.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-VF.otf.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
        '/usr/share/fonts/opentype/source-han-sans/SourceHanSans-Regular.otf',
        '/System/Library/Fonts/PingFang.ttc',
    ),
    'bold': (
        'C:/Windows/Fonts/msyhbd.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
        '/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
        '/usr/share/fonts/opentype/source-han-sans/SourceHanSans-Bold.otf',
        '/System/Library/Fonts/PingFang.ttc',
    ),
}


def load_font(size, bold=False):
    for candidate in FONT_CANDIDATES['bold' if bold else 'regular']:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    print(f'warning: 未找到中文字体，使用 Pillow 内置字体（{size}px）', flush=True)
    try:
        return ImageFont.load_default(size)
    except TypeError:  # Pillow < 10.1 不接受 size
        return ImageFont.load_default()


def background(clip):
    regular = load_font(22)
    bold = load_font(31, bold=True)
    image = Image.new('RGB', (WIDTH, HEIGHT), BACK[::-1])
    draw = ImageDraw.Draw(image)
    draw.text((26, 17), PANEL_TITLES[0], font=bold, fill='#f6f8fc')
    draw.text((826, 17), PANEL_TITLES[1], font=bold, fill='#f6f8fc')
    draw.text((1400, 23), f'片段 {clip}', font=regular, fill='#d7e1f1')
    draw.ellipse((28, 552, 40, 564), fill=BLADE[::-1])
    draw.text((50, 543), '扇叶中心', font=regular, fill='#e0e8f4')
    draw.ellipse((180, 552, 192, 564), fill=HUB[::-1])
    draw.text((202, 543), '机关圆心', font=regular, fill='#e0e8f4')
    draw.text((335, 543), '蓝框 / 红框：模型预测的阵营', font=regular, fill='#b8c6db')
    return np.asarray(image)[:, :, ::-1].copy()


def draw_prediction(frame, result):
    height, width = frame.shape[:2]
    scale = np.asarray((PANEL_WIDTH / width, PANEL_HEIGHT / height))
    canvas = cv2.resize(frame, (PANEL_WIDTH, PANEL_HEIGHT), interpolation=cv2.INTER_AREA)
    boxes = result.boxes.data.cpu().numpy()
    points = result.keypoints.data.cpu().numpy()
    for box, keypoints in zip(boxes, points):
        color = TEAM[int(box[-1])]
        left, top, right, bottom = np.round(box[:4] * np.tile(scale, 2)).astype(int)
        cv2.rectangle(canvas, (left, top), (right, bottom), (23, 23, 23), 4, cv2.LINE_AA)
        cv2.rectangle(canvas, (left, top), (right, bottom), color, 2, cv2.LINE_AA)
        score = f'{box[-2]:.2f}'
        cv2.rectangle(canvas, (left, max(0, top - 21)), (left + 45, top), color, -1)
        cv2.putText(canvas, score, (left + 3, max(14, top - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (15, 15, 15), 1, cv2.LINE_AA)
        for point, marker_color in zip(keypoints, (BLADE, HUB)):
            if len(point) == 3 and point[2] < 0.5:
                continue
            x, y = tuple(np.round(point[:2] * scale).astype(int))
            if 0 <= x < PANEL_WIDTH and 0 <= y < PANEL_HEIGHT:
                cv2.circle(canvas, (x, y), 6, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.circle(canvas, (x, y), 4, marker_color, -1, cv2.LINE_AA)
    return canvas


def read_batch(capture):
    frames = []
    for _ in range(BATCH):
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    return frames


def render_clip(clip, models, encoder, confidence):
    (source,) = SOURCE.glob(f'{clip}_*.mp4')
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS) - FPS) > 0.01:
        capture.release()
        raise ValueError(f'Expected readable {FPS} FPS source: {source.name}')
    total = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    counts = [Counter(), Counter()]
    base = background(clip)
    frame_index = 0
    try:
        while frames := read_batch(capture):
            predictions = [model.predict(frames, imgsz=640, device=device(), conf=confidence,
                                         verbose=False) for model in models]
            for original, *panels in zip(frames, *predictions, strict=True):
                frame_index += 1
                canvas = base.copy()
                for side, result in enumerate(panels):
                    start = side * PANEL_WIDTH
                    canvas[TOP:TOP + PANEL_HEIGHT, start:start + PANEL_WIDTH] = draw_prediction(original, result)
                    counts[side]['detections'] += len(result.boxes)
                    counts[side]['frames_with_detections'] += bool(len(result.boxes))
                cv2.line(canvas, (PANEL_WIDTH, 0), (PANEL_WIDTH, TOP + PANEL_HEIGHT), BACK, 2)
                cv2.putText(canvas, f'{frame_index:03d} / {total:03d}', (1420, 565),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (225, 233, 246), 1, cv2.LINE_AA)
                encoder.write(canvas.tobytes())
    finally:
        capture.release()
    if frame_index != total:
        raise RuntimeError(f'Clip {clip}: decoded {frame_index}, expected {total}')
    print(f'Clip {clip}: {frame_index} frames; original {dict(counts[0])}; comparison {dict(counts[1])}', flush=True)
    return frame_index, counts


def ffmpeg(args):
    return subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-nostdin', *args],
                          capture_output=True, text=True, encoding='utf-8', errors='replace',
                          creationflags=NO_WINDOW, check=True)


def add_chapters(temporary, folder, reports):
    lines = [';FFMETADATA1', 'title=RoboMaster v19 review']
    rows = []
    cursor = 0
    for clip, total, counts in reports:
        next_frame = cursor + total
        lines.extend(('[CHAPTER]', f'TIMEBASE=1/{FPS}', f'START={cursor}', f'END={next_frame}', f'title=Clip {clip}'))
        rows.append({'clip': clip, 'start_seconds': round(cursor/FPS, 3), 'frames': total,
                     'original_detections': counts[0]['detections'], 'candidate_detections': counts[1]['detections']})
        cursor = next_frame
    metadata = folder / 'chapters.ffmeta'
    metadata.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    staged = folder / 'review_pending.mp4'
    ffmpeg(['-loglevel', 'error', '-y', '-i', str(temporary), '-f', 'ffmetadata', '-i', str(metadata),
            '-map', '0:v:0', '-map_metadata', '1', '-map_chapters', '1', '-c', 'copy', '-movflags', '+faststart', str(staged)])
    check = ffmpeg(['-i',str(staged), '-map', '0:v:0','-f','null','-', '-progress','pipe:1','-nostats'])
    decoded = re.findall(r'^frame=(\d+)', check.stdout, re.M)
    source_info = check.stderr.split('Stream mapping:', 1)[0]
    if not decoded or int(decoded[-1]) != cursor or 'Video: h264' not in source_info:
        raise RuntimeError('Failed to decode all frames from the generated H.264 video.')
    if re.findall(r'title\s*:\s*Clip (\d{2})', source_info) != [row['clip'] for row in rows]:
        raise RuntimeError('Video chapter list does not match the selected clips.')
    output = folder / 'compare.mp4'
    staged.replace(output)
    with (folder / 'index.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.unlink()
    print(f'{cursor} frames verified. Video: {output}')


def main():
    parser = argparse.ArgumentParser(description='Render a frame-by-frame comparison with the original v19.')
    parser.add_argument('--clips', nargs='+', choices=CLIPS, default=['12'])
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--name', default='clip12_review')
    parser.add_argument('--weights', type=Path, default=CALIBRATED)
    parser.add_argument('--confidence', type=float, default=CONFIDENCE)
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,49}', args.name):
        parser.error('Use a short ASCII output name.')
    if not 0.01 <= args.confidence <= 0.99:
        parser.error('Video confidence must be between 0.01 and 0.99.')
    set_runtime()
    from ultralytics import YOLO

    clips = CLIPS if args.all else tuple(dict.fromkeys(args.clips))
    models = [YOLO(str(path.resolve(strict=True))) for path in (ORIGINAL, args.weights)]
    folder = RUNTIME / 'videos' / args.name
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / 'review_unindexed.mp4'
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
               '-pix_fmt', 'bgr24', '-video_size', f'{WIDTH}x{HEIGHT}', '-framerate', str(FPS),
               '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary)]
    reports = []
    with subprocess.Popen(command, stdin=subprocess.PIPE, creationflags=NO_WINDOW) as process:
        assert process.stdin is not None
        try:
            for clip in clips:
                total, counts = render_clip(clip, models, process.stdin, args.confidence)
                reports.append((clip, total, counts))
        finally:
            process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError('FFmpeg encoding failed')
    add_chapters(temporary, folder, reports)


if __name__ == '__main__':
    main()
