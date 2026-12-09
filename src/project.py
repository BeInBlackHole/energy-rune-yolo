"""共享配置：数据路径、计算设备、运行时目录。

路径解析优先级（从高到低）：
1. 环境变量 ENERGY_RUNE_<NAME>
2. 仓库根目录的 project.json
3. 平台默认值（见 DEFAULTS）

这使得项目既能在 Windows 开发机上沿用 D: 盘布局，也能在 Linux 上
把数据放在任意位置而不改动任何源码。
"""

import json
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SETTINGS_FILE = ROOT / 'project.json'


def _load_settings():
    if not SETTINGS_FILE.is_file():
        return {}
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        print(f'warning: 无法读取 {SETTINGS_FILE.name}: {error}', file=sys.stderr)
        return {}


SETTINGS = _load_settings()


def _data_home():
    """数据根目录：ENERGY_RUNE_HOME 优先，其次按平台给默认值。"""
    configured = os.environ.get('ENERGY_RUNE_HOME')
    if configured:
        return Path(configured).expanduser()
    if sys.platform == 'win32':
        return Path('D:/datasets/energy_rune')
    base = os.environ.get('XDG_DATA_HOME') or str(Path.home() / '.local/share')
    return Path(base) / 'energy-rune'


HOME = _data_home()

DEFAULTS = {
    'frames': HOME / 'frames2',
    'raw_videos': HOME / 'raw',
    'labels_zip': HOME / 'labels_original.zip',
    'legacy_pose_dataset': HOME / 'yolo_pose2_aligned',
    'amp_check_weights': HOME / 'weights' / 'yolo26n.pt',
    'datasets_root': HOME,
    'runs_root': HOME / 'yolo-runs',
}

# 需要在 Linux 上一键跑通时，用户至少要准备好这些输入
DATA_KEYS = ('frames', 'raw_videos', 'labels_zip', 'legacy_pose_dataset', 'amp_check_weights')


def _configured(name):
    """返回环境变量或 project.json 里的原始配置，没有则返回 None。

    非 Windows 平台会忽略 project.json 里遗留的 Windows 盘符路径
    （例如 D:/datasets/...），这样在 Linux 上 clone 下来即可用默认值运行，
    不必先改配置文件。
    """
    value = os.environ.get(f'ENERGY_RUNE_{name.upper()}')
    if value not in (None, ''):
        return value
    value = SETTINGS.get(name)
    if value in (None, ''):
        return None
    if sys.platform != 'win32' and re.match(r'^[A-Za-z]:[\\/]', str(value)):
        return None
    return value


def path_of(name):
    """解析一个逻辑名到绝对路径。"""
    raw = _configured(name)
    if raw is None:
        default = DEFAULTS.get(name)
        if default is None:
            raise KeyError(f'未知的路径配置项: {name}')
        return default
    path = Path(os.path.expandvars(os.path.expanduser(str(raw))))
    return path if path.is_absolute() else ROOT / path


def local_path(name):
    """向后兼容的旧接口。"""
    return path_of(name)


def dataset_root():
    """数据集根目录，server.py 用它拼 yolo_pose2_aligned / yolo3 等子集。"""
    return path_of('datasets_root')


def runs_root():
    """历史训练产物（v11 / v19 的 best.pt）所在目录。"""
    return path_of('runs_root')


def base_weight():
    """通用预训练权重（yolo26n.pt），用于对照与训练冷启动。"""
    return path_of('amp_check_weights')


def device():
    """计算设备：ENERGY_RUNE_DEVICE 显式指定，否则自动检测。

    返回 0 表示第 0 块 GPU，或 'cpu'。
    """
    raw = (os.environ.get('ENERGY_RUNE_DEVICE') or '').strip()
    if raw and raw.lower() != 'auto':
        return int(raw) if raw.isdigit() else raw
    try:
        import torch
        return 0 if torch.cuda.is_available() else 'cpu'
    except Exception:
        return 'cpu'


def amp_enabled():
    """只有 CUDA 上才启用混合精度，CPU 上强行开启会报错。"""
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)

RUNTIME = ROOT / 'runtime'
DATA = RUNTIME / 'dataset'
MODELS = ROOT / 'models'
ORIGINAL = MODELS / 'v19_original_best.pt'
INITIAL = MODELS / 'v19_finetune_best.pt'
CALIBRATED = MODELS / 'v19_ring_calibrated_best.pt'
VAL_CLIPS = set(SETTINGS.get('validation_clips') or ('04', '12', '16'))


def set_runtime():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('YOLO_CONFIG_DIR', str(RUNTIME / 'ultralytics'))


def missing_inputs():
    """返回缺失的输入路径清单，供 Linux 侧快速自检。"""
    return [(key, path_of(key)) for key in DATA_KEYS if not path_of(key).exists()]


def write_dataset_yaml(template, staging, train_images=None, dataset_root=None):
    """Keep source label metadata while telling Ultralytics where to read this copy."""
    yaml = template.read_text(encoding='utf-8-sig')
    target = dataset_root or staging
    yaml, replacements = re.subn(r'(?m)^path:.*$', lambda _: f'path: {json.dumps(target.as_posix())}', yaml)
    if replacements != 1:
        raise ValueError(f'Expected one path entry in {template}')
    if train_images is not None:
        yaml = re.sub(r'(?m)^train:.*$', lambda _: f'train: {json.dumps(train_images.as_posix())}', yaml)
    result = staging / 'data.yaml'
    result.write_text(yaml, encoding='utf-8')
    return result
