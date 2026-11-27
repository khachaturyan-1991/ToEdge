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
from app.vendors.hailo import HailoAdapter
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
                self.assertEqual(len(empty_readonly), 0)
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

        # Verify Hailo UI workflow: ONNX upload -> calibration data.npy compression with model shape -> .alls upload -> Export enabled
        with tempfile.TemporaryDirectory() as hailo_folder:
            hroot = Path(hailo_folder)

            class HAdapter(HailoAdapter):
                @property
                def active_config_path(self):
                    return hroot / 'config.yaml'

            save_config({
                'model': {'path': ''},
                'calibration': {'directory': ''},
                'optimize': {'model_script': ''},
                'quantization': {'weights_bitwidth': 8, 'act_bitwidth': 8, 'float_bitwidth': 16},
                'output': {'directory': 'output/', 'name': 'yolov8n'},
                'inputs': {'onnx': '', 'calibration': {'mode': 'npy', 'path': ''}},
                'parser': {'net_name': 'yolov8n'},
            }, str(hroot / 'config.yaml'))

            h_upload_handlers = []
            h_multi_handlers = []

            def capture_hailo_upload(**kwargs):
                if 'on_upload' in kwargs:
                    h_upload_handlers.append(kwargs['on_upload'])
                if 'on_multi_upload' in kwargs:
                    h_multi_handlers.append(kwargs['on_multi_upload'])
                return real_upload(**kwargs)

            hinfo = dict(pages.VENDORS['hailo'], adapter=HAdapter(), enabled=True)
            with patch.object(core, 'loop', asyncio.get_running_loop()), patch.dict(pages.VENDORS, hailo=hinfo), patch.object(pages.ui, 'upload', capture_hailo_upload), patch.object(pages.ui, 'timer'), patch.object(pages.run, 'io_bound', direct_io):
                with ui.column() as hcontainer:
                    pages.vendor_config_page('hailo')
                hclient = hcontainer.client
                hexport = next(e for e in hclient.elements.values() if isinstance(e, ui.button) and e.text == 'Export')
                self.assertFalse(hexport.enabled)

                # 1. Upload ONNX model with shape [1, 3, 12, 16]
                vinfo = helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, 12, 16])
                hpayload = helper.make_model(helper.make_graph([], 'hailo_net', [vinfo], [vinfo])).SerializeToString()

                async def save_hmodel(path):
                    path.write_bytes(hpayload)

                await h_upload_handlers[0](SimpleNamespace(file=SimpleNamespace(name='yolov8.onnx', save=save_hmodel)))

                # 2. Upload calibration images -> compressed into single calibration/data.npy with shape (2, 12, 16, 3)
                hpng = make_png_bytes(8, 6)

                async def save_himg(path):
                    path.write_bytes(hpng)

                await h_multi_handlers[0](SimpleNamespace(files=[
                    SimpleNamespace(name='calib/one.png', save=save_himg),
                    SimpleNamespace(name='calib/two.jpg', save=save_himg),
                ]))
                data_npy = hroot / 'calibration' / 'data.npy'
                self.assertTrue(data_npy.is_file())
                arr = np.load(data_npy)
                self.assertEqual(arr.shape, (2, 12, 16, 3))
                self.assertEqual(arr.dtype, np.uint8)

                # 3. Upload model_script.alls with model_optimization_flavor -> parses flavor & enables Export
                async def save_alls(path):
                    path.write_text(
                        'normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])\n'
                        'model_optimization_flavor(optimization_level=3, compression_level=4)\n'
                    )

                await h_upload_handlers[1](SimpleNamespace(file=SimpleNamespace(name='custom.alls', save=save_alls)))
                self.assertTrue((hroot / 'model_script.alls').is_file())
                hcfg = load_config(str(hroot / 'config.yaml'))
                self.assertEqual(hcfg['optimize']['model_script'], 'model_script.alls')
                self.assertEqual(hcfg['optimize']['flavor']['optimization_level'], 3)
                self.assertEqual(hcfg['optimize']['flavor']['compression_level'], 4)
                self.assertTrue(hexport.enabled)
                hcontainer.delete()

                # Verify /install renders qaihub card and masked password=True token input
                with patch.object(pages, 'check_docker_daemon', return_value=None), \
                     patch.object(pages, 'list_installed_vendor_versions', return_value=[]), \
                     patch.object(pages, 'check_vendor_image', return_value='missing'):
                    with ui.column() as icontainer:
                        pages.install_sdks_page()
                    iclient = icontainer.client
                    pw_inputs = [
                        e for e in iclient.elements.values()
                        if isinstance(e, ui.input) and e._props.get('type') == 'password'
                    ]
                    self.assertTrue(pw_inputs)
                    labels = [e.text for e in iclient.elements.values() if isinstance(e, ui.label)]
                    self.assertTrue(any('Qualcomm AI Hub' in t for t in labels))
                    remove_btns = [
                        e for e in iclient.elements.values()
                        if isinstance(e, ui.button) and e.text == 'Remove'
                    ]
                    self.assertTrue(remove_btns)
                    icontainer.delete()


if __name__ == '__main__':
    unittest.main()
