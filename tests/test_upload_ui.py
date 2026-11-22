"""Exercise the actual page upload callback with temporary models and YAML."""
import asyncio
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper, TensorProto
from nicegui import ui, core
from app.ui import pages
from app.vendors.qualcomm import QualcommAdapter
from app.core.config import save_config, load_config


def make_png_bytes(width: int = 4, height: int = 4) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + (b"\x10\x20\x30" * width) for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


class UploadTests(unittest.IsolatedAsyncioTestCase):
    async def test_upload_persists_all_inputs_and_controls_export(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)

            class Adapter(QualcommAdapter):
                @property
                def active_config_path(self):
                    return root / 'config.yaml'

            save_config({'model': {'path': ''}, 'calibration': {'directory': 'samples'},
                         'quantization': {'weights_bitwidth': 8, 'act_bitwidth': 8, 'float_bitwidth': 16},
                         'output': {'directory': 'output', 'name': 'test'}}, str(root / 'config.yaml'))
            handlers = []
            multi_handlers = []
            real_upload = ui.upload

            def capture_upload(**kwargs):
                if 'on_upload' in kwargs:
                    handlers.append(kwargs['on_upload'])
                if 'on_multi_upload' in kwargs:
                    multi_handlers.append(kwargs['on_multi_upload'])
                return real_upload(**kwargs)

            async def direct_io(fn, *args):
                return fn(*args)

            info = dict(pages.VENDORS['qualcomm'], adapter=Adapter())
            with patch.object(core, 'loop', asyncio.get_running_loop()), patch.dict(pages.VENDORS, qualcomm=info), patch.object(pages.ui, 'upload', capture_upload), patch.object(pages.ui, 'timer'), patch.object(pages.run, 'io_bound', direct_io):
                with ui.column() as container:
                    pages.vendor_config_page('qualcomm')
                client = container.client
                export = next(e for e in client.elements.values() if isinstance(e, ui.button) and e.text == 'Export')
                self.assertIn('justify-between', export.parent_slot.parent._classes)
                empty_readonly = [
                    e for e in client.elements.values()
                    if type(e) is ui.input and e._props.get('readonly')
                ]
                self.assertEqual(len(empty_readonly), 3)
                self.assertTrue(all(e.value == '' for e in empty_readonly))
                for specs, enabled in (([('image', [1, 3, 8, 8])], True), ([('image', [1, 3]), ('mask', [1, 3])], False), ([('dynamic', ['batch', 3])], False), ([('image', [1, 3, 8, 8])], True)):
                    values = [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name, shape in specs]
                    payload = helper.make_model(helper.make_graph([], 'test', values, [values[0]])).SerializeToString()

                    async def save(path):
                        path.write_bytes(payload)

                    await handlers[0](SimpleNamespace(file=SimpleNamespace(name='../../network.onnx', save=save)))
                    await asyncio.sleep(0.01)
                    cfg = load_config(str(root / 'config.yaml'))
                    self.assertEqual([i['name'] for i in cfg['model']['inputs']], [name for name, _ in specs])
                    self.assertTrue((root / cfg['model']['path']).is_file())
                    self.assertNotIn('..', cfg['model']['path'])
                    self.assertEqual(export.enabled, enabled)
                    inputs = [e for e in client.elements.values() if isinstance(e, ui.input) and e.value == specs[0][0]]
                    self.assertTrue(inputs)
                    self.assertTrue(inputs[-1]._props['readonly'])

                stale_dir = root / 'calibration'
                stale_dir.mkdir(exist_ok=True)
                (stale_dir / 'stale.npy').write_bytes(b'old')
                png_data = make_png_bytes(6, 4)

                async def save_a(path):
                    path.write_bytes(png_data)

                async def save_b(path):
                    path.write_bytes(png_data)

                async def save_txt(path):
                    path.write_bytes(b'ignore')

                with patch.object(pages.ui, 'run_javascript'):
                    await multi_handlers[0](SimpleNamespace(files=[
                        SimpleNamespace(name='my_folder/img_a.png', save=save_a),
                        SimpleNamespace(name='my_folder/img_b.jpg', save=save_b),
                        SimpleNamespace(name='my_folder/img_c.jpeg', save=save_b),
                        SimpleNamespace(name='my_folder/notes.txt', save=save_txt),
                    ]))
                self.assertFalse((stale_dir / 'stale.npy').exists())
                self.assertTrue((stale_dir / 'images' / 'img_a.png').is_file())
                self.assertTrue((stale_dir / 'images' / 'img_b.jpg').is_file())
                self.assertTrue((stale_dir / 'images' / 'img_c.jpeg').is_file())
                self.assertTrue((stale_dir / '00000.npy').is_file())
                self.assertTrue((stale_dir / '00001.npy').is_file())
                self.assertTrue((stale_dir / '00002.npy').is_file())
                arr = np.load(stale_dir / '00000.npy')
                self.assertEqual(arr.shape, (1, 3, 8, 8))
                self.assertEqual(arr.dtype, np.float32)
                cfg = load_config(str(root / 'config.yaml'))
                self.assertEqual(cfg['calibration']['directory'], 'calibration/')
                container.delete()


if __name__ == '__main__':
    unittest.main()
