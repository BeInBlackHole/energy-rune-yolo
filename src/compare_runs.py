import argparse
import csv
from pathlib import Path
import re

import yaml

from project import RUNTIME


OPTIONS = ('model', 'data', 'epochs', 'batch', 'imgsz', 'lr0', 'mosaic', 'patience', 'seed')
BOX = 'metrics/mAP50-95(B)'


def load_run(name):
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}', name):
        raise ValueError(f'Invalid run name: {name}')
    folder = RUNTIME / 'runs' / name
    with (folder / 'args.yaml').open(encoding='utf-8-sig') as stream:
        settings = yaml.safe_load(stream)
    with (folder / 'results.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = [{key.strip(): value for key, value in row.items()} for row in csv.DictReader(stream)]
    if not rows:
        raise ValueError(f'No completed epochs in {folder}')
    best = max(rows, key=lambda row: float(row[BOX]))
    return settings, {'run': name, 'epochs': len(rows), 'batch': settings['batch'],
                      'training_seconds': round(float(rows[-1]['time']), 1),
                      'peak_box_epoch': int(best['epoch']), 'peak_box_map50_95': float(best[BOX]),
                      'last_box_map50_95': float(rows[-1][BOX]),
                      'checkpoint': str(folder / 'weights/best.pt')}


def main():
    parser = argparse.ArgumentParser(description='Compare equal-metric training histories for two completed runs.')
    parser.add_argument('baseline')
    parser.add_argument('candidate')
    args = parser.parse_args()
    before, baseline = load_run(args.baseline)
    after, candidate = load_run(args.candidate)
    fields = ('run', 'epochs', 'batch', 'training_seconds', 'peak_box_epoch',
              'peak_box_map50_95', 'last_box_map50_95', 'checkpoint')
    output = RUNTIME / 'evaluation' / f'{args.baseline}_vs_{args.candidate}.csv'
    output.parent.mkdir(exist_ok=True)
    with output.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows((baseline, candidate))
    differences = [key for key in OPTIONS if before.get(key) != after.get(key)]
    print('Tracked settings that changed:', ', '.join(differences) or '(none)')
    for row in (baseline, candidate):
        print(f"{row['run']}: batch={row['batch']}  {row['training_seconds']}s  box-AP peak={row['peak_box_map50_95']:.4f}")
    print('Training-history peak is a diagnostic. Evaluate each best.pt separately for checkpoint comparison.')
    print('Report:', output)


if __name__ == '__main__':
    main()
