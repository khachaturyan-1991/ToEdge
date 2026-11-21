from pathlib import Path
import numpy as np

files = sorted(Path("calibration").glob("*.npy"))
assert files, "No calibration files found"

lines = []

for i, file in enumerate(files):
    x = np.load(file, allow_pickle=False)
    assert x.shape == (1, 3, 640, 640), (file, x.shape)
    assert x.dtype == np.float32, (file, x.dtype)

    dest = Path("output/calibration_raw") / f"{i:05d}.raw"
    np.ascontiguousarray(x).tofile(dest)
    lines.append(str(dest.resolve()))

Path("output/input_list.txt").write_text("\n".join(lines) + "\n")
print(f"Converted {len(lines)} calibration samples")