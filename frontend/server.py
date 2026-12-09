from __future__ import annotations

import argparse
import csv
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import threading
from urllib.parse import urlsplit
import webbrowser


ROOT = Path(__file__).resolve().parent

# 复用 src/project.py 的路径与设备配置，避免前端再写一套绝对路径
SRC = ROOT.parent / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from project import NO_WINDOW, base_weight, dataset_root, device, runs_root  # noqa: E402

DATASETS = dataset_root()
CHECKPOINTS = runs_root()
TRAIN = ROOT.parent / 'reference/legacy/scripts/train.py'
BASE_WEIGHT = base_weight()
VAL_CLIPS = {'04', '12', '16'}
MODES = {
    'pose': {'label': '检测 + 双关键点', 'dataset': 'yolo_pose2_aligned', 'weights': ('v19', 'finetune')},
    'detect': {'label': '检测 + 红蓝分类', 'dataset': 'yolo3', 'weights': ('v11', 'pretrained')},
}
WEIGHTS = {
    'v19': ('v19 · 双关键点', CHECKPOINTS / 'energy_v19_pose2_aligned/weights/best.pt'),
    'finetune': ('微调版 v19 · 双关键点', ROOT.parent / 'models/v19_finetune_best.pt'),
    'v11': ('v11 · 红蓝检测', CHECKPOINTS / 'energy_blade_v11/weights/best.pt'),
    'pretrained': ('YOLO26n · 通用预训练', BASE_WEIGHT),
}
ARTIFACTS = {'metrics': 'results.csv', 'weights': 'weights/best.pt', 'last': 'weights/last.pt'}
RUN_OUTPUT = 'train_result'
ACTIVE = {'preparing', 'running', 'stopping'}
STATIC = {'/': ('index.html', 'text/html'), '/style.css': ('style.css', 'text/css'),
          '/app.js': ('app.js', 'text/javascript'), '/fixture.jpg': ('fixture.jpg', 'image/jpeg')}
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')


class InputError(ValueError):
    pass


def number(data, key, low, high, whole=True):
    value = data.get(key)
    allowed = type(value) is int if whole else type(value) in (int, float)
    if not allowed or not low <= value <= high:
        raise InputError(f'{key} 必须是 {low} 到 {high} 之间的{"整数" if whole else "数字"}。')
    return value


def validate(data):
    if not isinstance(data, dict):
        raise InputError('请提交训练参数。')
    mode, weight, name = (data.get(key) for key in ('mode', 'weight', 'name'))
    if not isinstance(mode, str) or mode not in MODES:
        raise InputError('请选择训练任务。')
    if weight not in MODES[mode]['weights']:
        raise InputError('初始权重与训练任务不匹配。')
    if not isinstance(name, str) or not re.fullmatch(r'[\w][\w .-]{0,39}', name.strip()):
        raise InputError('任务名请用 1–40 个字，支持中文、字母、数字、空格、下划线和短横线。')
    imgsz = number(data, 'imgsz', 320, 960)
    if imgsz % 32:
        raise InputError('输入尺寸必须是 32 的倍数。')
    return {'mode': mode, 'weight': weight, 'name': name.strip(), 'imgsz': imgsz,
            'epochs': number(data, 'epochs', 1, 200), 'batch': number(data, 'batch', 1, 16),
            'mosaic': number(data, 'mosaic', 0, 1, False)}


def dataset_manifest(source):
    if not (source / 'data.yaml').is_file():
        raise InputError(f'找不到数据集配置：{source / "data.yaml"}')
    manifest, clips = {}, {}
    for split in ('train', 'val'):
        images = sorted((source / split / 'images').glob('*.jpg'))
        labels = sorted((source / split / 'labels').glob('*.txt'))
        if not images or {p.stem for p in images} != {p.stem for p in labels}:
            raise InputError(f'{source.name} 的 {split} 图片与标签不一一对应。')
        clip_ids = {m.group(1) for p in images if (m := re.search(r'_c(\d{2})_', p.name))}
        if any(not re.search(r'_c\d{2}_', p.name) for p in images):
            raise InputError(f'{split} 有图片缺少片段编号。')
        manifest[split] = {'images': images, 'labels': labels}
        clips[split] = clip_ids
    if clips['val'] != VAL_CLIPS or clips['train'] & VAL_CLIPS:
        raise InputError('数据划分有误。验证集应为 04、12、16，训练集不能含这三个片段。')
    return manifest


def validate_labels(manifest, mode):
    fields = 11 if mode == 'pose' else 5
    for split in manifest.values():
        for path in split['labels']:
            try:
                for row in path.read_text(encoding='utf-8-sig').splitlines():
                    values = [float(value) for value in row.split()]
                    if not values:
                        continue
                    if len(values) != fields or values[0] not in (0, 1) or not all(map(math.isfinite, values)):
                        raise ValueError()
                    if any(not 0 <= values[i] <= 1 for i in (1, 2, 3, 4)) or min(values[3:5]) <= 0:
                        raise ValueError()
                    if fields == 11 and (any(not 0 <= values[i] <= 1 for i in (5, 6, 8, 9))
                                         or any(values[i] not in (0, 1, 2) for i in (7, 10))):
                        raise ValueError()
            except (ValueError, UnicodeError) as exc:
                raise InputError(f'标注坐标、列数或类别不合法：{path.name}') from exc


def metrics(path):
    try:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            data = list(csv.DictReader(stream))
    except OSError:
        return []
    rows = []
    keys = {'epoch': 'epoch', 'map50': 'metrics/mAP50(B)', 'map': 'metrics/mAP50-95(B)',
            'pose': 'metrics/mAP50-95(P)'}
    for row in data:
        values = {k.strip(): v for k, v in row.items() if k}
        selected = {}
        for alias, source in keys.items():
            try:
                v = float(values[source])
                if math.isfinite(v):
                    selected[alias] = int(v) if alias == 'epoch' else v
            except (TypeError, ValueError, KeyError):
                pass
        if 'map' in selected and 'epoch' in selected:
            rows.append(selected)
    return rows


def log_tail(path):
    try:
        with path.open('rb') as stream:
            stream.seek(max(stream.seek(0, 2) - 24000, 0))
            raw = stream.read().decode('utf-8', errors='replace')
    except OSError:
        return ''
    clean = ANSI.sub('', raw)
    return '\n'.join(line.strip() for line in clean.splitlines() if line.strip())[-8500:]


class TrainingRuns:
    def __init__(self, state):
        self.state = state.resolve()
        self.state.mkdir(parents=True, exist_ok=True)
        self.runs_dir = self.state / 'runs'
        self.runs_dir.mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.token = secrets.token_urlsafe(24)
        self.active = None
        self.process = None
        self.cancel = threading.Event()
        for path in self.runs_dir.glob('*/job.json'):
            saved = json.loads(path.read_text(encoding='utf-8'))
            if saved['status'] in ACTIVE:
                self.update(path.parent, status='interrupted', message='训练程序未正常退出。')

    def update(self, folder, **fields):
        with self.lock:
            path = folder / 'job.json'
            data = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            data.update(fields)
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            temporary.replace(path)

    def list(self):
        with self.lock:
            return sorted((json.loads(p.read_text(encoding='utf-8')) for p in self.runs_dir.glob('*/job.json')),
                          key=lambda job: job['created'], reverse=True)

    def get(self, job_id):
        if not re.fullmatch(r'[0-9a-f]{12}', job_id):
            return None
        folder = self.runs_dir / job_id
        with self.lock:
            path = folder / 'job.json'
            if not path.is_file():
                return None
            data = json.loads(path.read_text(encoding='utf-8'))
        result = folder / RUN_OUTPUT
        return {**data, 'directory': str(result), 'metrics': metrics(result / 'results.csv'),
                'log': log_tail(folder / 'train.log'), 'artifacts': [key for key, file in ARTIFACTS.items()
                    if (result / file).is_file() and (key == 'metrics' or data['status'] not in ACTIVE)]}

    def start(self, spec):
        with self.lock:
            if self.active:
                raise InputError('已有训练正在运行，请等它结束或先停止。')
            if not TRAIN.is_file() or not WEIGHTS[spec['weight']][1].is_file() or not BASE_WEIGHT.is_file():
                raise InputError('找不到训练脚本或所选权重。')
            source = DATASETS / MODES[spec['mode']]['dataset']
            manifest = dataset_manifest(source)
            job_id = secrets.token_hex(6)
            folder = self.runs_dir / job_id
            folder.mkdir()
            self.update(folder, id=job_id, spec=spec, created=datetime.now().astimezone().isoformat(),
                        status='preparing', message='正在检查标签并准备训练数据。')
            self.active = job_id
            self.cancel.clear()
            threading.Thread(target=self.run, args=(folder, spec, source, manifest), daemon=True).start()
            return job_id

    def prepare(self, spec, source, manifest):
        validate_labels(manifest, spec['mode'])
        dest = self.state / 'datasets' / spec['mode']
        for split, groups in manifest.items():
            for kind, files in groups.items():
                target = dest / split / kind
                target.mkdir(parents=True, exist_ok=True)
                current = {item.name for item in files}
                for file in files:
                    if self.cancel.is_set():
                        return None
                    local = target / file.name
                    info = file.stat()
                    if not local.exists() or (stat := local.stat()).st_size != info.st_size or stat.st_mtime_ns != info.st_mtime_ns:
                        shutil.copy2(file, local)
                for stale in target.iterdir():
                    if stale.is_file() and stale.suffix in {'.jpg', '.txt'} and stale.name not in current:
                        stale.unlink()
            (dest / split / 'labels.cache').unlink(missing_ok=True)
        config = dest / 'data.yaml'
        data = (source / 'data.yaml').read_text(encoding='utf-8-sig')
        data, changes = re.subn(r'(?m)^path:.*$', lambda _: 'path: ' + json.dumps(dest.as_posix(), ensure_ascii=False), data)
        if changes != 1:
            raise InputError('数据集配置缺少唯一的 path 项。')
        config.write_text(data, encoding='utf-8')
        return config

    def run(self, folder, spec, source, manifest):
        status, message = 'failed', '训练失败，请查看日志。'
        with (folder / 'train.log').open('wb') as stream:
            try:
                config = self.prepare(spec, source, manifest)
                if config:
                    env = dict(os.environ, PYTHONUTF8='1', PYTHONUNBUFFERED='1',
                               YOLO_CONFIG_DIR=str(self.state / 'ultralytics'))
                    shutil.copy2(BASE_WEIGHT, folder / BASE_WEIGHT.name)
                    command = [sys.executable, '-u', str(TRAIN), '--data', str(config),
                               '--model', str(WEIGHTS[spec['weight']][1]), '--project', str(folder),
                               '--name', RUN_OUTPUT, '--device', str(device()), '--workers', '0']
                    for option in ('epochs', 'batch', 'imgsz', 'mosaic'):
                        command.extend((f'--{option}', str(spec[option])))
                    with self.lock:
                        if not self.cancel.is_set():
                            self.process = subprocess.Popen(command, cwd=folder, env=env, stdout=stream,
                                                            stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
                            self.update(folder, status='running', message='正在训练并记录验证指标。')
                    if self.process and self.process.wait() == 0:
                        result = folder / RUN_OUTPUT
                        if (result / 'weights/best.pt').is_file() and metrics(result / 'results.csv'):
                            status, message = 'complete', '训练完成，权重和指标已生成。'
                        else:
                            message = '训练程序已退出，但权重或指标文件缺失。'
            except Exception as exc:
                message = str(exc)
                stream.write((str(exc) + '\n').encode('utf-8'))
            finally:
                with self.lock:
                    if self.cancel.is_set():
                        status, message = 'stopped', '训练已停止。可查看已经生成的结果。'
                    self.update(folder, status=status, message=message)
                    self.active = None
                    self.process = None

    def stop(self, job_id):
        with self.lock:
            if not self.active or job_id != self.active:
                raise InputError('此任务已不在运行。')
            self.cancel.set()
            self.update(self.runs_dir / job_id, status='stopping', message='正在停止训练。')
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()


def bootstrap(app):
    modes = {}
    for mode, definition in MODES.items():
        source = DATASETS / definition['dataset']
        try:
            sets = dataset_manifest(source)
            counts = {split: len(sets[split]['images']) for split in sets}
            error = None
        except InputError as exc:
            counts, error = {}, str(exc)
        modes[mode] = {**definition, 'path': str(source / 'data.yaml'), 'counts': counts, 'error': error}
    return {'token': app.token, 'modes': modes, 'weights': {k: {'label': label, 'path': str(path),
            'available': path.is_file()} for k, (label, path) in WEIGHTS.items()}, 'runs': app.list(),
            'output': str(app.runs_dir), 'active': app.active}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    @property
    def app(self):
        return self.server.app

    def send_bytes(self, body, content_type, status=200, filename=None):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        if filename:
            self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, body, status=200):
        self.send_bytes(json.dumps(body, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8', status)

    def valid_host(self):
        return self.headers.get('Host') in {f'{host}:{self.server.server_port}' for host in ('127.0.0.1', 'localhost')}

    def do_GET(self):
        if not self.valid_host():
            return self.send_json({'error': '请使用本机地址访问。'}, 403)
        route = urlsplit(self.path).path
        if route in STATIC:
            name, kind = STATIC[route]
            return self.send_bytes((ROOT / 'web' / name).read_bytes(), kind if kind.startswith('image/') else f'{kind}; charset=utf-8')
        if route == '/api/bootstrap':
            return self.send_json(bootstrap(self.app))
        if route == '/api/status':
            return self.send_json({'active': self.app.active})
        parts = route.strip('/').split('/')
        if len(parts) in (3, 5) and parts[:2] == ['api', 'runs']:
            job = self.app.get(parts[2])
            if job is not None:
                if len(parts) == 3:
                    return self.send_json(job)
                key = parts[4]
                if parts[3] == 'files' and key in job['artifacts']:
                    path = Path(job['directory']) / ARTIFACTS[key]
                    return self.send_bytes(path.read_bytes(), 'application/octet-stream', filename=path.name)
        self.send_json({'error': '找不到这个页面或文件。'}, 404)

    def do_POST(self):
        if not self.valid_host() or not secrets.compare_digest(self.headers.get('X-Session-Token', ''), self.app.token):
            return self.send_json({'error': '请刷新训练台页面。'}, 403)
        route = urlsplit(self.path).path
        try:
            if self.headers.get_content_type() != 'application/json':
                raise InputError('请求格式不正确。')
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 4096:
                raise InputError('请求长度超限。')
            body = json.loads(self.rfile.read(length))
            if route == '/api/runs':
                return self.send_json({'id': self.app.start(validate(body))}, 201)
            if match := re.fullmatch(r'/api/runs/([0-9a-f]{12})/stop', route):
                self.app.stop(match.group(1))
                return self.send_json({'ok': True})
            return self.send_json({'error': '未知操作。'}, 404)
        except (InputError, ValueError) as exc:
            return self.send_json({'error': str(exc)}, 400)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--state-dir', type=Path, default=ROOT / 'training_runs')
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        server.app = TrainingRuns(args.state_dir)
        url = f'http://127.0.0.1:{server.server_port}/'
        print(f'YOLO Training Studio: {url}', flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            if server.app.active:
                server.app.stop(server.app.active)


if __name__ == '__main__':
    main()
