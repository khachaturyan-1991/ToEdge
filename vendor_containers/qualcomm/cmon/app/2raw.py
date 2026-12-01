"""Prepare raw calibration tensors using the same configuration as conversion."""
import argparse
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


def resolve_path(value):
    path = Path(value).expanduser()
    if path.is_absolute():
        for prefix in (Path('/workspace/cmon'), Path('/cmon')):
            try:
                return ROOT / path.relative_to(prefix)
            except ValueError:
                continue
        return path
    return ROOT / path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()
    with resolve_path(args.config).open(encoding='utf-8') as stream:
        cfg = yaml.safe_load(stream)
    calibration = cfg['calibration']
    directory = calibration['directory']
    if not directory:
        raise ValueError('Calibration directory is required')
    files = sorted(resolve_path(directory).glob('*.npy'))
    if not files:
        raise ValueError(f'No .npy calibration files found in {directory}')
    shape = list(calibration['input_shape'])
    if shape and (shape[0] is None or isinstance(shape[0], str)):
        shape[0] = 1
    if not isinstance(shape, list) or not shape or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError('Input shape must be a list of positive integers')
    dtype = calibration['dtype']
    if dtype not in ('float32', 'float16'):
        raise ValueError('Calibration dtype must be float32 or float16')
    output = resolve_path(cfg['output']['directory'])
    raw_dir = output / 'calibration_raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, file in enumerate(files):
        x = np.load(file, allow_pickle=False)
        if x.shape != tuple(shape) or x.dtype != np.dtype(dtype):
            raise ValueError(f'{file}: expected {shape} {dtype}, got {x.shape} {x.dtype}')
        dest = raw_dir / f'{i:05d}.raw'
        np.ascontiguousarray(x).tofile(dest)
        lines.append(str(dest.resolve()))
    (output / 'input_list.txt').write_text('\n'.join(lines) + '\n')
    print(f'Converted {len(lines)} calibration samples')


if __name__ == '__main__':
    main()
