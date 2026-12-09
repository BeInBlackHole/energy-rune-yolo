import argparse

import cv2
import numpy as np

from prepare_dataset import ARCHIVE, FRAMES, SIZE, is_confident, locate_disk, read_labels
from project import RUNTIME, set_runtime


def main():
    parser = argparse.ArgumentParser(description='Show original labels and the image-based center on one frame.')
    parser.add_argument('--frame', default='01585_c12_f0152')
    args = parser.parse_args()
    set_runtime()
    boxes, _ = read_labels(ARCHIVE)
    if args.frame not in boxes:
        raise ValueError('Choose a frame with a non-empty original label.')
    image = cv2.imread(str(FRAMES / f'{args.frame}.jpg'))
    if image is None or image.shape[:2] != (720, 1280):
        raise ValueError(f'Expected a readable original 1280x720 frame: {args.frame}')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    overlay = image.copy()
    for cls, cx, cy, w, h in boxes[args.frame]:
        origin = np.array([cx, cy]) * SIZE
        half = 0.5 * np.array([w, h]) * SIZE
        # Set a breakpoint here and compare pixel coordinates before and after the correction.
        result = locate_disk(gray, origin)
        cv2.rectangle(overlay, tuple(np.rint(origin-half).astype(int)), tuple(np.rint(origin+half).astype(int)), (25, 170, 250), 2)
        if is_confident(result):
            center = result['xy']
            cv2.rectangle(overlay, tuple(np.rint(center-half).astype(int)), tuple(np.rint(center+half).astype(int)), (80, 235, 100), 2)
            cv2.circle(overlay, tuple(center), 4, (80, 235, 100), -1)
            print(f'class={int(cls)} original={origin.round(1)} corrected={center} shift={(center-origin).round(1)} peak={result["peak"]:.1f} support={result["support"]}/48')
        else:
            print(f'class={int(cls)} original={origin.round(1)} no reliable ring')
    cv2.rectangle(overlay, (0, 0), (690, 38), (22, 28, 38), -1)
    cv2.putText(overlay, 'Orange: original box   Green: image-aligned box', (15, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.70, (245, 245, 245), 1, cv2.LINE_AA)
    output = RUNTIME / f'label_{args.frame}.jpg'
    success, encoded = cv2.imencode('.jpg', overlay)
    if not success:
        raise RuntimeError(f'Failed to encode preview: {output}')
    output.write_bytes(encoded.tobytes())
    print('Preview:', output)


if __name__ == '__main__':
    main()
