import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil

from project import DATA, INITIAL, RUNTIME, amp_enabled, device, local_path, set_runtime


DEFAULTS = {'name': 'v19_ring_reproduction', 'epochs': 10, 'batch': 16,
            'imgsz': 640, 'lr0': 0.0006, 'mosaic': 0.0, 'patience': 12}


def options():
    parser = argparse.ArgumentParser(description='Fine-tune the two-keypoint YOLO model.')
    parser.add_argument('--config', type=Path, help='load experiment parameters from a local JSON file')
    for key, value in DEFAULTS.items():
        parser.add_argument(f'--{key}', type=type(value))
    parser.add_argument('--weights', type=Path, default=INITIAL)
    parser.add_argument('--plan', action='store_true', help='check inputs and print the plan without training')
    args = parser.parse_args()
    overrides = {}
    if args.config is not None:
        try:
            overrides = json.loads(args.config.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError) as exc:
            parser.error(f'Cannot read experiment JSON: {exc}')
        if not isinstance(overrides, dict) or set(overrides) - set(DEFAULTS):
            parser.error(f'Experiment JSON must use these keys: {", ".join(DEFAULTS)}')
    for key, default in DEFAULTS.items():
        value = getattr(args, key)
        if value is None:
            value = overrides.get(key, default)
        if type(value) is not type(default) and not (type(default) is float and type(value) is int):
            parser.error(f'{key} must be {type(default).__name__}')
        setattr(args, key, value)
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}', args.name) or args.name == 'model':
        parser.error('Use an ASCII run name of up to 40 characters. "model" is reserved.')
    if not 1 <= args.epochs <= 100 or not 1 <= args.batch <= 16 or not 1 <= args.patience <= 100:
        parser.error('epochs and patience: 1 to 100; batch: 1 to 16')
    if not 320 <= args.imgsz <= 960 or args.imgsz % 32:
        parser.error('imgsz must be divisible by 32 and between 320 and 960')
    if not math.isfinite(args.lr0) or not 0 < args.lr0 <= 0.01:
        parser.error('lr0 must be greater than 0 and at most 0.01')
    if not math.isfinite(args.mosaic) or not 0 <= args.mosaic <= 1:
        parser.error('mosaic must be between 0 and 1')
    return args


def main():
    args = options()
    set_runtime()
    weights = args.weights.resolve(strict=True)
    yaml = (DATA / 'data.yaml').resolve(strict=True)
    check_weights = local_path('amp_check_weights').resolve(strict=True)
    runs = RUNTIME / 'runs'
    resume_path = runs / args.name
    if resume_path.exists():
        raise FileExistsError(f'Choose a new run name: {resume_path}')
    print('Input model:', weights, '\nDataset:', yaml, '\nOutput:', resume_path)
    print(json.dumps({key: getattr(args, key) for key in DEFAULTS}, indent=2))
    if args.plan:
        return
    shutil.copy2(check_weights, RUNTIME / 'yolo26n.pt')
    os.chdir(RUNTIME)
    from ultralytics import YOLO

    model = YOLO(str(weights))
    model.train(data=str(yaml), project=str(runs), name=args.name,
                device=device(), imgsz=args.imgsz, batch=args.batch, epochs=args.epochs, workers=0,
                amp=amp_enabled(),
                optimizer='AdamW', lr0=args.lr0, warmup_epochs=1.0, cos_lr=True,
                mosaic=args.mosaic, mixup=0.0, close_mosaic=0, fliplr=0.0,
                degrees=3.0, translate=0.06, scale=0.25, hsv_h=0.01, hsv_s=0.35, hsv_v=0.3,
                seed=0, patience=args.patience, plots=True, multi_scale=0.0)
    checkpoint = resume_path / 'weights/best.pt'
    if not checkpoint.is_file():
        raise RuntimeError(f'Training did not write {checkpoint}')
    print('Best checkpoint:', checkpoint)


if __name__ == '__main__':
    main()
