from collections import Counter
import sys
from zipfile import ZipFile

from project import CALIBRATED, INITIAL, ORIGINAL, SETTINGS, VAL_CLIPS, device, local_path, missing_inputs, set_runtime


def main():
    set_runtime()
    import cv2
    import imageio_ffmpeg
    import numpy
    import PIL
    import torch
    import ultralytics

    print('Python:', sys.executable, sys.version.split()[0])
    print('Configured interpreter:', SETTINGS.get('python', '(未配置)'))
    print('Torch:', torch.__version__, 'CUDA runtime:', torch.version.cuda, 'CUDA available:', torch.cuda.is_available())
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print('GPU:', name, f'{memory:.1f} GiB')
    else:
        print('GPU: 无 CUDA 设备，将使用 CPU 推理；训练速度会明显变慢。')
    print('Ultralytics:', ultralytics.__version__, 'OpenCV:', cv2.__version__, 'NumPy:', numpy.__version__, 'Pillow:', PIL.__version__)
    print('FFmpeg:', imageio_ffmpeg.get_ffmpeg_exe())
    print('计算设备:', device())

    missing = missing_inputs()
    for key in ('frames', 'raw_videos', 'labels_zip', 'legacy_pose_dataset', 'amp_check_weights'):
        path = local_path(key)
        print(f'{key}: {path} {"[缺失]" if not path.exists() else ""}')
    if missing:
        print('\n以下输入缺失，训练与重建数据集不可用（推理前端仍可启动）：')
        for key, path in missing:
            print(f'  {key}: {path}')
        print('设置环境变量 ENERGY_RUNE_<NAME> 或修改 project.json 后重试。')
        return 1

    print('Images:', len(list(local_path('frames').glob('*.jpg'))), 'Videos:', len(list(local_path('raw_videos').glob('*.mp4'))))
    with ZipFile(local_path('labels_zip')) as archive:
        if failed := archive.testzip():
            raise ValueError(f'Corrupt archive entry: {failed}')
        print('Archive entries:', dict(Counter(name.replace('\\', '/').split('/')[0] for name in archive.namelist())))
    print('Validation clips:', ', '.join(sorted(VAL_CLIPS)))
    for weight in (ORIGINAL, INITIAL, CALIBRATED):
        if weight.is_file():
            print(weight.name, weight.stat().st_size, 'bytes')
        else:
            print(weight.name, '[缺失]')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
