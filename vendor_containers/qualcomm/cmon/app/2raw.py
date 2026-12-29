"""Prepare raw calibration tensors using the same configuration as conversion."""
import argparse
import importlib.util
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


def _load_2npy_module():
    spec = importlib.util.spec_from_file_location("qcom_2npy", Path(__file__).with_name("2npy.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
    cal_dir = resolve_path(directory)
    files = sorted(cal_dir.glob('*.npy'))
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
    prep_cfg = calibration.get('preprocessing') if isinstance(calibration, dict) else None
    norm_cfg = calibration.get('normalization') if isinstance(calibration, dict) else None
    color_fmt = str((prep_cfg or {}).get('color_format') or 'rgb').strip().lower() if isinstance(prep_cfg, dict) else 'rgb'
    if files:
        mod_2npy = None
        preset = mean = std = None
        for i, file in enumerate(files):
            x = np.load(file, allow_pickle=False)
            if x.shape != tuple(shape):
                raise ValueError(f'{file}: expected shape {shape}, got {x.shape}')
            if x.dtype == np.uint8:
                if mod_2npy is None:
                    mod_2npy = _load_2npy_module()
                    preset, mean, std = mod_2npy.resolve_normalization_params(norm_cfg)
                x_f = x.astype(np.float32)
                if preset != 'none' and mean is not None and std is not None:
                    if color_fmt == 'bgr':
                        m_vals = list(reversed(mean))
                        s_vals = list(reversed(std))
                    else:
                        m_vals = list(mean)
                        s_vals = list(std)
                    if x_f.ndim == 4 and x_f.shape[1] == 3 and x_f.shape[3] != 3:
                        m_arr = np.asarray(m_vals, dtype=np.float32).reshape(1, 3, 1, 1)
                        s_arr = np.asarray(s_vals, dtype=np.float32).reshape(1, 3, 1, 1)
                    else:
                        m_arr = np.asarray(m_vals, dtype=np.float32).reshape(1, 1, 1, 3)
                        s_arr = np.asarray(s_vals, dtype=np.float32).reshape(1, 1, 1, 3)
                    x_f = (x_f - m_arr) / s_arr
                x = x_f.astype(np.dtype(dtype))
            elif x.dtype != np.dtype(dtype):
                raise ValueError(f'{file}: expected {shape} {dtype}, got {x.shape} {x.dtype}')
            dest = raw_dir / f'{i:05d}.raw'
            np.ascontiguousarray(x).tofile(dest)
            lines.append(str(dest.resolve()))
    else:
        images_dir = cal_dir / 'images'
        search_dir = images_dir if images_dir.is_dir() else cal_dir
        img_files = sorted(
            p for p in search_dir.rglob('*')
            if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg'}
        ) if search_dir.is_dir() else []
        if not img_files:
            raise ValueError(f'No .npy calibration files found in {directory}')
        if len(shape) != 4 or shape[0] != 1 or (shape[1] != 3 and shape[3] != 3):
            raise ValueError(f'Expected 4D batch-1 RGB input shape for image calibration, got {shape}')
        is_nhwc = (shape[3] == 3 and shape[1] != 3)
        target_h, target_w = (shape[1], shape[2]) if is_nhwc else (shape[2], shape[3])
        np_dtype = np.float16 if dtype == 'float16' else np.float32
        prep_cfg = calibration.get('preprocessing') if isinstance(calibration, dict) else None
        norm_cfg = calibration.get('normalization') if isinstance(calibration, dict) else None
        mod_2npy = _load_2npy_module()
        for i, img_path in enumerate(img_files):
            norm = mod_2npy.preprocess_and_normalize_image(img_path, target_w, target_h, prep_cfg, norm_cfg)
            if is_nhwc:
                tensor = np.ascontiguousarray(norm[None]).astype(np_dtype)
            else:
                tensor = np.ascontiguousarray(norm.transpose(2, 0, 1)[None]).astype(np_dtype)
            dest = raw_dir / f'{i:05d}.raw'
            np.ascontiguousarray(tensor).tofile(dest)
            lines.append(str(dest.resolve()))
    (output / 'input_list.txt').write_text('\n'.join(lines) + '\n')
    print(f'Converted {len(lines)} calibration samples')


if __name__ == '__main__':
    main()
