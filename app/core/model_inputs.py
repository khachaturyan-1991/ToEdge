"""ONNX input inspection and configuration synchronization (no shape guessing)."""
from copy import deepcopy
from pathlib import Path

import onnx
from onnx import TensorProto

from app.core.workspace_paths import resolve_cmon_path


def inspect_inputs(path: Path) -> list[dict]:
    model = onnx.load(str(path), load_external_data=False)
    # Uploaded models must be self-contained; no external weight file is uploaded.
    from onnx.external_data_helper import _get_all_tensors
    if any(t.data_location == TensorProto.EXTERNAL for t in _get_all_tensors(model)):
        raise ValueError('Upload a self-contained ONNX model; external tensor data files are not supported.')
    initializers = {t.name for t in model.graph.initializer}
    initializers.update(t.values.name for t in model.graph.sparse_initializer)
    inputs = []
    for value in model.graph.input:
        if value.name in initializers:
            continue
        if not value.type.HasField('tensor_type'):
            raise ValueError(f'Input {value.name!r} is not a tensor; only tensor inputs are supported.')
        tensor = value.type.tensor_type
        shape = None
        if tensor.HasField('shape'):
            shape = []
            for dim in tensor.shape.dim:
                kind = dim.WhichOneof('value')
                shape.append(dim.dim_value if kind == 'dim_value' else dim.dim_param if kind == 'dim_param' else None)
        dtype = TensorProto.DataType.Name(tensor.elem_type).lower()
        dtype = {'float': 'float32', 'double': 'float64', 'bool': 'bool'}.get(dtype, dtype)
        inputs.append({'name': value.name, 'shape': shape, 'dtype': dtype})
    if not inputs:
        raise ValueError('The ONNX model has no runtime tensor inputs.')
    # An absent input shape is itself a blocking diagnostic; preserve it for display.
    if all(t['shape'] is not None for t in inputs):
        onnx.checker.check_model(model)
    return inputs


def static_input_error(inputs: list[dict]) -> str | None:
    for tensor in inputs:
        shape = tensor['shape']
        if shape is None:
            return f"Input {tensor['name']!r} has an undefined shape. Export requires fixed input dimensions."
        for index, size in enumerate(shape):
            if type(size) is not int or size <= 0:
                return (f"Input {tensor['name']!r}, dimension {index}: {size!r} is dynamic, undefined, or non-positive. "
                        'Export requires fixed positive dimensions; no dimensions are replaced automatically.')
    return None


def config_with_inputs(config: dict, model_path: str, inputs: list[dict]) -> dict:
    updated = deepcopy(config)
    updated.setdefault('model', {}).update(path=model_path, inputs=deepcopy(inputs))
    calibration = updated.setdefault('calibration', {})
    # Remove stale single-input settings, especially after a multi-input upload.
    calibration.pop('input_shape', None)
    calibration.pop('dtype', None)
    if len(inputs) == 1:
        calibration['input_shape'] = deepcopy(inputs[0]['shape'])
        calibration['dtype'] = inputs[0]['dtype']
    return updated


def local_model_path(root: Path, value: str) -> Path:
    return resolve_cmon_path(root, value)


def extract_shape_hw_and_layout(shape: list | tuple | None) -> tuple[int, int, str]:
    """Extract `(target_height, target_width, layout)` ('NCHW' or 'NHWC') from a 4D batch-1 RGB shape."""
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 4
        or shape[0] != 1
        or not all(type(x) is int and x > 0 for x in shape)
    ):
        raise ValueError(f"Expected static 4D input shape [1, 3, H, W] or [1, H, W, 3]; got {shape}")
    if shape[1] == 3 and shape[3] != 3:
        return int(shape[2]), int(shape[3]), "NCHW"
    if shape[3] == 3 and shape[1] != 3:
        return int(shape[1]), int(shape[2]), "NHWC"
    if shape[1] == 3 and shape[3] == 3:
        return int(shape[2]), int(shape[3]), "NCHW"
    raise ValueError(f"Expected 3-channel RGB input shape [1, 3, H, W] or [1, H, W, 3]; got {shape}")


def extract_shape_hw(shape: list | tuple | None) -> tuple[int, int]:
    """Extract (target_height, target_width) from 4D NCHW [1, 3, H, W] or NHWC [1, H, W, 3]."""
    target_h, target_w, _ = extract_shape_hw_and_layout(shape)
    return target_h, target_w


def validate_single_input(
    inputs: list[dict],
    vendor_label: str,
    require_4d_rgb: bool = False,
    allowed_dtypes: tuple[str, ...] = ("float32", "float16"),
) -> str | None:
    """Shared input validation across single-input vendor calibration pipelines."""
    error = static_input_error(inputs)
    if error:
        return error
    if len(inputs) != 1:
        return (
            f"This model has multiple inputs. All input metadata has been saved, "
            f"but the existing {vendor_label} calibration scripts support only one input. Export is disabled."
        )
    shape = inputs[0]["shape"]
    if not shape:
        return f"The existing {vendor_label} calibration script does not support scalar inputs."
    if require_4d_rgb:
        try:
            extract_shape_hw(shape)
        except ValueError:
            return f"{vendor_label} image calibration requires a 4D RGB input shape ([1, 3, H, W] or [1, H, W, 3])."
    if inputs[0]["dtype"] not in allowed_dtypes:
        return f"The existing {vendor_label} calibration script does not support {inputs[0]['dtype']} inputs."
    return None
