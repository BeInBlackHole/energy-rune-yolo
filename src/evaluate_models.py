import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import shutil

import numpy as np

from project import CALIBRATED, DATA, INITIAL, ORIGINAL, ROOT, RUNTIME, VAL_CLIPS, device, local_path, set_runtime, write_dataset_yaml

WORK = RUNTIME / 'evaluation'


def stage_baseline():
    source = local_path('legacy_pose_dataset')
    staging = WORK / 'baseline_dataset'
    for kind in ('images', 'labels'):
        shutil.copytree(source / 'val' / kind, staging / 'val' / kind, dirs_exist_ok=True)
    return write_dataset_yaml(source / 'data.yaml', staging, train_images=source / 'train/images')


def check_split(folder):
    images = list((folder / 'images').glob('*.jpg'))
    labels = list((folder / 'labels').glob('*.txt'))
    if {p.stem for p in images} != {p.stem for p in labels} or {p.stem.split('_')[1][1:] for p in images} != VAL_CLIPS:
        raise ValueError(f'Broken label pairing or validation split: {folder}')


def evaluate_suite(mod, model_name, suite, yaml):
    result = mod.val(data=str(yaml), imgsz=640, device=device(), batch=8, workers=0,
                     plots=False, project=str(WORK), name=f'eval_{model_name}_{suite}')
    return {'suite': suite, 'model': model_name, 'box_map50': result.box.map50,
            'box_map50_95': result.box.map, 'point_map50_95': result.pose.map}


def get_spot(mod, name, refs):
    rows = []
    for ref in refs:
        expected = np.array([float(ref['cx']),float(ref['cy'])])
        bounds = np.array([float(ref[f]) for f in ('left','top','right','bottom')])
        path = local_path('frames') / f'{ref["frame"]}.jpg'
        result = mod.predict(str(path), imgsz=640, conf=0.25, device=device(), verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        classes = result.boxes.cls.cpu().numpy()
        distances = np.linalg.norm(centers - expected, axis=1)
        distances[classes != int(ref['class'])] = np.inf
        match = np.argmin(distances) if len(boxes) else None
        measurements = {'box_center_px': '', 'dx_px': '', 'dy_px': '', 'kpt0_px': '', 'box_iou': ''}
        if match is not None and distances[match] <= 78:
            box = boxes[match]
            inter = np.maximum(np.minimum(box[2:],bounds[2:])-np.maximum(box[:2],bounds[:2]),0).prod()
            area = (box[2:]-box[:2]).prod()+(bounds[2:]-bounds[:2]).prod()-inter
            delta = centers[match] - expected
            point = result.keypoints.xy[match,0].cpu().numpy()
            measurements = {'box_center_px': float(distances[match]), 'dx_px': float(delta[0]),
                            'dy_px': float(delta[1]), 'kpt0_px': float(np.linalg.norm(point-expected)),
                            'box_iou': float(inter/area)}
        rows.append({**ref, 'model': name, **measurements})
    return rows


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def describe(spot):
    matched = defaultdict(list)
    for row in spot:
        matched[row['model']].append(row)
    report = {}
    for model, rows in matched.items():
        ok = [r for r in rows if r['box_center_px'] != '']
        report[model] = {'matched': len(ok), 'total': len(rows)}
        for key in ('box_center_px', 'kpt0_px', 'box_iou'):
            report[model][key] = float(np.median([r[key] for r in ok])) if ok else None
        for group, axis in (('bottom', 'dx_px'), ('right','dy_px')):
            offsets = [r[axis] for r in ok if r['placement'] == group]
            report[model][f'{group}_{axis}_median_abs'] = float(np.median(np.abs(offsets))) if offsets else None
    return report


def main():
    parser = argparse.ArgumentParser(description='Compare models on common labels and on the 12 visual references.')
    parser.add_argument('--weights', type=Path, default=CALIBRATED)
    parser.add_argument('--spots-only', action='store_true')
    parser.add_argument('--report-name', default='review')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,49}', args.report_name):
        parser.error('Use a short ASCII report name.')
    set_runtime()
    from ultralytics import YOLO

    WORK.mkdir(exist_ok=True)
    report_folder = WORK / args.report_name
    report_folder.mkdir(exist_ok=True)
    weights = args.weights.resolve(strict=True)
    models = {'original_v19': ORIGINAL, 'previous_finetune': INITIAL, 'candidate': weights}
    suites = {}
    if not args.spots_only:
        check_split(DATA / 'val')
        baseline = stage_baseline()
        check_split(baseline.parent / 'val')
        suites = {'existing': baseline, 'image_aligned': DATA / 'data.yaml'}
    with (ROOT/'data/visual_references.csv').open(newline='',encoding='utf-8-sig') as stream:
        refs = list(csv.DictReader(stream))
    checks, spot = [], []
    for name, path in models.items():
        mod = YOLO(str(path))
        for suite, yaml in suites.items():
            row = evaluate_suite(mod, name, suite, yaml)
            print(row, flush=True)
            checks.append(row)
        spot.extend(get_spot(mod, name, refs))
    if checks:
        write_csv(report_folder/'validation.csv', checks)
    write_csv(report_folder/'visual_checks.csv', spot)
    summary = json.dumps(describe(spot), indent=2)
    (report_folder/'visual_summary.json').write_text(summary, encoding='utf-8')
    print(summary, flush=True)
    print('Reports:', report_folder)


if __name__ == '__main__':
    main()
