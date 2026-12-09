from collections import Counter
import csv
import itertools
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import mkdtemp
from zipfile import ZipFile

import cv2
import numpy as np

from project import DATA, RUNTIME, VAL_CLIPS, local_path, set_runtime, write_dataset_yaml

ARCHIVE = local_path('labels_zip')
FRAMES = local_path('frames')
BASELINE = local_path('legacy_pose_dataset')
FRAME_NAME = re.compile(r'\d{5}_c(\d{2})_f\d{4}\.txt')
SIZE = np.array([1280, 720])
DEFAULT_SHIFT = np.array([15.4, 19.3])


def read_labels(archive):
    boxes, human = {}, {}
    with ZipFile(archive) as files:
        for entry in files.infolist():
            path = PurePosixPath(entry.filename.replace('\\', '/'))
            if len(path.parts) != 2 or not FRAME_NAME.fullmatch(path.name):
                continue
            text = files.read(entry).decode('utf-8-sig')
            if path.parent.name == 'labels2':
                rows = [tuple(map(float, row.split())) for row in text.splitlines() if row.strip()]
                if rows:
                    data = np.asarray(rows)
                    if data.ndim != 2 or data.shape[1] != 5 or not np.isfinite(data).all():
                        raise ValueError(f'Invalid box rows: {path.name}')
                    if not np.isin(data[:, 0], (0, 1)).all() or not ((0 <= data[:, 1:]) & (data[:, 1:] <= 1)).all():
                        raise ValueError(f'Out of range boxes: {path.name}')
                    boxes[path.stem] = data
            elif path.parent.name == 'labels_center':
                points = [row.split() for row in text.splitlines() if row.strip()]
                human[path.stem] = [np.asarray(p[:2], dtype=float) * SIZE for p in points if len(p) == 3 and p[2] == 'b']
    return boxes, human


def make_template(radius):
    size = int(np.ceil(radius * 1.37))
    y, x = np.mgrid[-size:size + 1, -size:size + 1]
    d = np.hypot(x, y) / radius
    ring = np.exp(-((d - 1.0) / 0.10) ** 2)
    surrounds = 0.55 * np.exp(-((d - 0.73) / 0.11) ** 2) + np.exp(-((d - 1.24) / 0.085) ** 2)
    result = ring / ring.sum() - surrounds / surrounds.sum()
    return result.astype(np.float32)


RADII = tuple(range(25, 43, 3))
TEMPLATES = {r: make_template(r) for r in RADII}
ANGLES = np.linspace(0, 2 * np.pi, 48, endpoint=False)
DIRECTIONS = np.stack((np.cos(ANGLES), np.sin(ANGLES)))


def ring_profile(image, xy, radius):
    center = np.asarray(xy).reshape(2, 1)
    groups = []
    for scale in (0.73, 1.0, 1.24):
        points = np.round(center + radius * scale * DIRECTIONS).astype(int)
        x, y = points
        groups.append(image[np.clip(y, 0, image.shape[0] - 1), np.clip(x, 0, image.shape[1] - 1)])
    contrast = groups[1] - 0.5 * (groups[0] + groups[2])
    return float(np.median(contrast)), int(np.count_nonzero(contrast > 10))


def locate_disk(gray, raw):
    """Score circular contrast near an existing label, with a small distance penalty."""
    guess = raw + DEFAULT_SHIFT
    margin = 105
    x0, y0 = np.maximum(0, np.floor(guess - margin)).astype(int)
    x1, y1 = np.minimum(SIZE, np.ceil(guess + margin)).astype(int)
    area = gray[y0:y1, x0:x1]
    if min(area.shape) < 3:
        return None
    yy, xx = np.indices(area.shape, dtype=np.float32)
    distance_sq = (xx + x0 - guess[0]) ** 2 + (yy + y0 - guess[1]) ** 2
    valid = (distance_sq < 56 ** 2) & ((xx+x0) >= 56) & ((xx+x0) < SIZE[0]-56) & ((yy+y0) >= 56) & ((yy+y0) < SIZE[1]-56)
    candidates = []
    for radius, template in TEMPLATES.items():
        score = cv2.filter2D(area, -1, template, borderType=cv2.BORDER_REFLECT101)
        score -= 0.0018 * distance_sq
        score[~valid] = -1e6
        for _ in range(2):
            _, peak, _, local = cv2.minMaxLoc(score)
            if peak < 4:
                break
            px, py = local[0] + x0, local[1] + y0
            median, support = ring_profile(gray, (px, py), radius)
            quality = peak + 0.27 * median + 0.13 * support
            candidates.append((quality, peak, support, median, px, py, radius))
            cv2.circle(score, local, 15, -1e6, -1)
    if not candidates:
        return None
    quality, peak, support, median, x, y, radius = max(candidates)
    return {'xy': np.array([x, y]), 'peak': peak, 'support': support, 'median': median,
            'radius': radius, 'quality': quality}


def matches(positions, manual):
    if not manual:
        return {}
    pairs = sorted((np.linalg.norm(pos + DEFAULT_SHIFT - point), i, j)
                   for i, pos in enumerate(positions) for j, point in enumerate(manual))
    used, found = set(), {}
    for distance, i, j in pairs:
        if distance < 58 and i not in found and j not in used:
            found[i] = manual[j]
            used.add(j)
    return found


def inspect(boxes, human):
    rows_by_frame = {}
    audit = []
    for index, (stem, boxes_in_frame) in enumerate(sorted(boxes.items()), 1):
        clip = stem.split('_')[1][1:]
        image_path = FRAMES / f'{stem}.jpg'
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (720, 1280):
            raise ValueError(f'Missing or mismatched frame: {image_path}')
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        raw_centers = boxes_in_frame[:, 1:3] * SIZE
        anchors = matches(raw_centers, human.get(stem, [])) if clip not in VAL_CLIPS else {}
        items = []
        for i, (original, raw) in enumerate(zip(boxes_in_frame, raw_centers)):
            candidate = locate_disk(gray, raw)
            anchor = anchors.get(i)
            items.append((original, raw, candidate, anchor))
            if anchor is not None and candidate is not None:
                audit.append({'clip': clip, 'frame': stem, 'peak': candidate['peak'], 'support': candidate['support'],
                              'contrast': candidate['median'], 'candidate_error': float(np.linalg.norm(candidate['xy']-anchor)),
                              'old_error': float(np.linalg.norm(raw-anchor))})
        rows_by_frame[stem] = items
        if index % 400 == 0:
            print(f'Scanned {index}/{len(boxes)} frames', flush=True)
    return rows_by_frame, audit


def is_confident(candidate):
    return candidate is not None and candidate['peak'] >= 9 and candidate['support'] >= 28 and candidate['median'] >= 12


def summarize(audit, rows):
    stable = [row for row in audit if row['peak'] >= 9 and row['support'] >= 28 and row['contrast'] >= 12]
    if not stable:
        raise ValueError('Annulus detector did not agree with any human anchors.')
    original_errors = [row['old_error'] for row in stable]
    new_errors = [row['candidate_error'] for row in stable]
    report = {'manual_pairs': len(audit), 'confident_manual_pairs': len(stable),
              'original_median': float(np.median(original_errors)), 'new_median': float(np.median(new_errors)),
              'new_p90': float(np.percentile(new_errors, 90)), 'count_over_15': sum(error > 15 for error in new_errors)}
    print('Manual anchor check:', report, flush=True)
    for clip in sorted(set(stem.split('_')[1][1:] for stem in rows)):
        frames = [items for stem, items in rows.items() if stem.split('_')[1][1:] == clip]
        trustworthy = [items for items in frames if all(anchor is not None or is_confident(candidate) for _, _, candidate, anchor in items)]
        print(f'Clip {clip}: {len(trustworthy)}/{len(frames)} qualified frames', flush=True)
    return report


def build(rows):
    target = Path(mkdtemp(prefix='dataset-stage-', dir=RUNTIME))
    for split, kind in itertools.product(('train', 'val'), ('images', 'labels')):
        (target / split / kind).mkdir(parents=True, exist_ok=True)
    details = Counter()
    for stem, items in rows.items():
        clip = stem.split('_')[1][1:]
        split = 'val' if clip in VAL_CLIPS else 'train'
        if all(anchor is not None or is_confident(candidate) for _, _, candidate, anchor in items):
            coords = [anchor if anchor is not None else candidate['xy'] for _, _, candidate, anchor in items]
            if any(np.linalg.norm(a-b) < 55 for a, b in itertools.combinations(coords, 2)):
                continue
            prev = (BASELINE / split / 'labels' / f'{stem}.txt').read_text(encoding='utf-8').splitlines()
            hubs = {tuple(line.split()[8:10]) for line in prev}
            if len(hubs) != 1:
                raise ValueError(f'Missing clip calibration: {stem}')
            kx, ky = map(float, hubs.pop())
            labels = []
            for (original, _, candidate, anchor), xy in zip(items, coords):
                cls, _, _, w, h = original
                x, y = xy / SIZE
                # Hold box size fixed to isolate the center correction.
                w, h = min(w, 2*x, 2-2*x), min(h, 2*y, 2-2*y)
                labels.append(f'{int(cls)} {x:.6f} {y:.6f} {w:.6f} {h:.6f} {x:.6f} {y:.6f} 2 {kx:.6f} {ky:.6f} 2')
                details[(split, clip, 'manual' if anchor is not None else 'image')] += 1
                details[(split, clip, 'class_' + str(int(cls)))] += 1
            shutil.copy2(FRAMES / f'{stem}.jpg', target / split / 'images' / f'{stem}.jpg')
            (target / split / 'labels' / f'{stem}.txt').write_text('\n'.join(labels) + '\n', encoding='utf-8')
            details[(split, clip, 'frames')] += 1
    with (target / 'dataset_stats.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('split','clip','kind','size'))
        writer.writerows((*key, value) for key, value in sorted(details.items()))
    train = sum(value for (split, _, kind), value in details.items() if split == 'train' and kind == 'frames')
    val = sum(value for (split, _, kind), value in details.items() if split == 'val' and kind == 'frames')
    print('Fulfilled all-label frames:', train, 'train and', val, 'val', flush=True)
    assert train >= 400 and val >= 90 and {clip for split, clip, kind in details if split == 'val'} == VAL_CLIPS
    for label in ('class_0', 'class_1'):
        assert sum(value for (split, _, kind), value in details.items() if split == 'train' and kind == label) >= 90
    write_dataset_yaml(BASELINE / 'data.yaml', target, dataset_root=DATA)
    target.rename(DATA)
    print('Dataset:', DATA, flush=True)


def main():
    set_runtime()
    if DATA.exists():
        raise FileExistsError(f'{DATA} already exists. Move it to an archive location before rebuilding.')
    boxes, human = read_labels(ARCHIVE)
    assert len(boxes) == 1896 and sum(len(value) for value in boxes.values()) == 2741
    rows, audit = inspect(boxes, human)
    report = summarize(audit, rows)
    (RUNTIME / 'anchor_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if report['new_median'] <= 10 and report['new_p90'] <= 20:
        build(rows)
    else:
        raise RuntimeError('Automatic corrections did not pass the human-anchor check.')


if __name__ == '__main__':
    main()
