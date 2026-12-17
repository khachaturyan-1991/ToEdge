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


async def _flush_nicegui_tasks() -> None:
    await asyncio.sleep(0.05)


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

            save_config({'model': {'path': ''}, 'calibration': {'directory': 'calibration/'},
                         'quantization': {'weights_bitwidth': 8, 'act_bitwidth': 8, 'float_bitwidth': 16},
                         'output': {'directory': 'output', 'name': 'test'}}, str(root / 'config.yaml'))
            stale_dir = root / 'calibration'
            stale_dir.mkdir(exist_ok=True)
            (stale_dir / 'stale.npy').write_bytes(b'old')
            handlers = []
            multi_handlers = []
            real_upload = ui.upload

            def capture_upload(**kwargs):
                if 'on_upload' in kwargs:
                    handlers.append(kwargs['on_upload'])
                if 'on_multi_upload' in kwargs:
                    multi_handlers.append(kwargs['on_multi_upload'])
                return real_upload(**kwargs)

            async def direct_io(fn, *args, **kwargs):
                return fn(*args, **kwargs)

            info = dict(pages.VENDORS['qualcomm'], adapter=Adapter())
            with patch.object(core, 'loop', asyncio.get_running_loop()), \
                 patch.dict(pages.VENDORS, qualcomm=info), \
                 patch.object(pages, 'check_vendor_image', return_value=None), \
                 patch.object(pages.ui, 'upload', capture_upload), \
                 patch.object(pages.ui, 'timer'), \
                 patch.object(pages.run, 'io_bound', direct_io):
                with ui.column() as container:
                    pages.vendor_config_page('qualcomm')
                client = container.client
                picker_label = next(
                    e for e in container.descendants()
                    if isinstance(e, ui.label) and 'model-picker-path' in e._classes
                )
                self.assertEqual(picker_label.text, 'No ONNX model selected')
                export = next(e for e in client.elements.values() if isinstance(e, ui.button) and e.text == 'Export')
                self.assertIn('justify-between', export.parent_slot.parent._classes)
                empty_readonly = [
                    e for e in client.elements.values()
                    if type(e) is ui.input and e._props.get('readonly')
                ]
                self.assertEqual(len(empty_readonly), 0)
                for specs, enabled in (([('image', [1, 3, 8, 8])], True), ([('image', [1, 3]), ('mask', [1, 3])], False), ([('dynamic', [1, 'channels'])], False), ([('dyn_batch', ['batch', 3, 8, 8])], True), ([('image', [1, 3, 8, 8])], True)):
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
                    self.assertRegex(cfg['model']['path'], r'^models/[0-9a-f]+/network\.onnx$')
                    self.assertEqual(picker_label.text, 'network.onnx')
                    self.assertNotIn('models/', picker_label.text)
                    self.assertEqual(export.enabled, enabled)
                    inputs = [e for e in client.elements.values() if isinstance(e, ui.input) and e.value == specs[0][0]]
                    self.assertTrue(inputs)
                    self.assertTrue(inputs[-1]._props['readonly'])

                with ui.column() as reload_container:
                    pages.vendor_config_page('qualcomm')
                reloaded_picker = next(
                    e for e in reload_container.descendants()
                    if isinstance(e, ui.label) and 'model-picker-path' in e._classes
                )
                self.assertEqual(reloaded_picker.text, 'network.onnx')
                self.assertNotIn('models/', reloaded_picker.text)
                reload_container.delete()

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
                        SimpleNamespace(name='other_sub/img_a.png', save=save_a),
                        SimpleNamespace(name='my_folder/notes.txt', save=save_txt),
                    ]))
                self.assertFalse((stale_dir / 'stale.npy').exists())
                self.assertTrue((stale_dir / 'images' / 'img_a.png').is_file())
                self.assertTrue((stale_dir / 'images' / 'other_sub_img_a.png').is_file())
                self.assertTrue((stale_dir / 'images' / 'img_b.jpg').is_file())
                self.assertTrue((stale_dir / 'images' / 'img_c.jpeg').is_file())
                self.assertTrue((stale_dir / '00000.npy').is_file())
                self.assertTrue((stale_dir / '00001.npy').is_file())
                self.assertTrue((stale_dir / '00002.npy').is_file())
                self.assertTrue((stale_dir / '00003.npy').is_file())
                arr = np.load(stale_dir / '00000.npy')
                self.assertEqual(arr.shape, (1, 3, 8, 8))
                self.assertEqual(arr.dtype, np.float32)

                # Failed replacement (corrupt image) preserves the previous valid dataset
                async def save_corrupt(path):
                    path.write_bytes(b'NOT_AN_IMAGE')

                await multi_handlers[0](SimpleNamespace(files=[
                    SimpleNamespace(name='bad/corrupt.png', save=save_corrupt),
                ]))
                self.assertTrue((stale_dir / 'images' / 'img_a.png').is_file())
                self.assertTrue((stale_dir / '00000.npy').is_file())
                self.assertFalse((stale_dir / 'images' / 'corrupt.png').exists())
                cfg = load_config(str(root / 'config.yaml'))
                self.assertEqual(cfg['calibration']['directory'], 'calibration/')
                await _flush_nicegui_tasks()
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
            with patch.object(core, 'loop', asyncio.get_running_loop()), \
                 patch.dict(pages.VENDORS, hailo=hinfo), \
                 patch.object(pages, 'check_vendor_image', return_value=None), \
                 patch.object(pages.ui, 'upload', capture_hailo_upload), \
                 patch.object(pages.ui, 'timer'), \
                 patch.object(pages.run, 'io_bound', direct_io):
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
                await _flush_nicegui_tasks()
                hcontainer.delete()

                # Verify /install renders qaihub card, masked password=True token input, and per-card callback isolation (F04)
                with tempfile.TemporaryDirectory() as inst_tmp:
                    inst_root = Path(inst_tmp)

                    class IsoQualcomm(QualcommAdapter):
                        @property
                        def active_config_path(self):
                            return inst_root / 'qualcomm' / 'cmon' / 'config.yaml'

                    class IsoHailo(HailoAdapter):
                        @property
                        def active_config_path(self):
                            return inst_root / 'hailo' / 'cmon' / 'config.yaml'

                    install_upload_handlers = {}

                    def capture_install_upload(**kwargs):
                        lbl = kwargs.get('label', '')
                        if 'on_upload' in kwargs:
                            install_upload_handlers[lbl] = kwargs['on_upload']
                        return real_upload(**kwargs)

                    q_iso_info = dict(pages.VENDORS['qualcomm'], adapter=IsoQualcomm())
                    h_iso_info = dict(pages.VENDORS['hailo'], adapter=IsoHailo())

                    with patch.dict(pages.VENDORS, qualcomm=q_iso_info, hailo=h_iso_info), \
                         patch.object(pages, 'check_docker_daemon', return_value=None), \
                         patch.object(pages, 'list_installed_vendor_versions', return_value=[]), \
                         patch.object(pages, 'check_vendor_image', return_value='missing'), \
                         patch.object(pages, 'find_qualcomm_zips', return_value=[]), \
                         patch.object(pages, 'find_hailo_wheels', return_value=[]), \
                         patch.object(pages.ui, 'upload', capture_install_upload):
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

                        install_btns = [
                            e for e in iclient.elements.values()
                            if isinstance(e, ui.button) and e.text in ('Install', 'Install / Build Version')
                        ]
                        # Registry order: qualcomm (0), qaihub (1), hailo (2), nxp (3), deepx (4)
                        self.assertEqual(len(install_btns), 5)
                        q_install_btn, qai_install_btn, h_install_btn, nxp_install_btn, dx_install_btn = install_btns
                        self.assertFalse(q_install_btn.enabled)
                        self.assertTrue(qai_install_btn.enabled)
                        self.assertFalse(h_install_btn.enabled)
                        self.assertTrue(nxp_install_btn.enabled)
                        self.assertTrue(dx_install_btn.enabled)

                        # Uploading Qualcomm .zip enables ONLY Qualcomm's Install button (Hailo stays disabled)
                        import io as _io
                        import zipfile as _zipfile
                        buf = _io.BytesIO()
                        with _zipfile.ZipFile(buf, 'w') as zf:
                            zf.writestr('dummy.txt', 'sdk')
                        valid_zip_bytes = buf.getvalue()

                        async def save_qzip(path):
                            path.write_bytes(valid_zip_bytes)

                        await install_upload_handlers['Upload QAIRT SDK .zip'](
                            SimpleNamespace(file=SimpleNamespace(name='v2.50.0.zip', save=save_qzip))
                        )
                        self.assertTrue(q_install_btn.enabled)
                        self.assertFalse(h_install_btn.enabled)

                        # Uploading Hailo .whl enables Hailo's Install button
                        whl_buf = _io.BytesIO()
                        with _zipfile.ZipFile(whl_buf, 'w') as zf:
                            zf.writestr('hailo_dataflow_compiler-5.3.0.dist-info/WHEEL', 'Wheel-Version: 1.0\n')
                            zf.writestr('hailo_dataflow_compiler-5.3.0.dist-info/METADATA', 'Name: hailo_dataflow_compiler\n')
                        valid_whl_bytes = whl_buf.getvalue()

                        async def save_hwhl(path):
                            path.write_bytes(valid_whl_bytes)

                        await install_upload_handlers['Upload Hailo SDK .whl'](
                            SimpleNamespace(
                                file=SimpleNamespace(
                                    name='hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl',
                                    save=save_hwhl,
                                )
                            )
                        )
                        self.assertTrue(h_install_btn.enabled)
                        await _flush_nicegui_tasks()
                        icontainer.delete()

                # Verify F10: preflight checks (missing calibration, missing SDK image, active export lock)
                # and preservation of terminal export status messages after completion/failure
                with tempfile.TemporaryDirectory() as f10_tmp:
                    f10_root = Path(f10_tmp)

                    class F10Qualcomm(QualcommAdapter):
                        @property
                        def active_config_path(self):
                            return f10_root / 'config.yaml'

                    vinfo = helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, 8, 8])
                    model_file = f10_root / 'models' / 'm.onnx'
                    model_file.parent.mkdir(parents=True, exist_ok=True)
                    onnx.save(helper.make_model(helper.make_graph([], 'net', [vinfo], [vinfo])), str(model_file))

                    # Start with calibration directory configured in YAML, but empty on disk
                    (f10_root / 'calibration').mkdir(parents=True, exist_ok=True)
                    save_config({
                        'model': {'path': 'models/m.onnx', 'inputs': [{'name': 'images', 'shape': [1, 3, 8, 8], 'dtype': 'float32'}]},
                        'calibration': {'directory': 'calibration/'},
                        'quantization': {'weights_bitwidth': 8, 'act_bitwidth': 8, 'float_bitwidth': 16},
                        'output': {'directory': 'output', 'name': 'test'},
                    }, str(f10_root / 'config.yaml'))

                    f10_info = dict(pages.VENDORS['qualcomm'], adapter=F10Qualcomm())
                    sdk_state = {'err': "Vendor Docker image 'qairt-local:2.45' is not built yet."}

                    # 1. Missing SDK image disables Export even with a valid ONNX model
                    with patch.dict(pages.VENDORS, qualcomm=f10_info), \
                         patch.object(pages, 'check_vendor_image', side_effect=lambda _img: sdk_state['err']):
                        with ui.column() as f10_container:
                            pages.vendor_config_page('qualcomm')
                        f10_client = f10_container.client
                        f10_export_btn = next(
                            e for e in f10_client.elements.values()
                            if isinstance(e, ui.button) and e.text == 'Export'
                        )
                        self.assertFalse(f10_export_btn.enabled)
                        f10_container.delete()

                    # 2. With SDK ready and empty calibration/, Export IS enabled and shows synthetic calibration warning badge
                    sdk_state['err'] = None
                    with patch.dict(pages.VENDORS, qualcomm=f10_info), \
                         patch.object(pages, 'check_vendor_image', side_effect=lambda _img: sdk_state['err']):
                        with ui.column() as f10_container_synth:
                            pages.vendor_config_page('qualcomm')
                        f10_client_synth = f10_container_synth.client
                        f10_export_synth = next(
                            e for e in f10_client_synth.elements.values()
                            if isinstance(e, ui.button) and e.text == 'Export'
                        )
                        self.assertTrue(f10_export_synth.enabled)
                        synth_badges = [
                            e for e in f10_client_synth.elements.values()
                            if isinstance(e, ui.label) and 'Synthetic calibration — accuracy degraded' in (e.text or '')
                        ]
                        self.assertTrue(synth_badges and synth_badges[0].visible)
                        f10_container_synth.delete()

                    # 3. Populate user calibration tensor; missing SDK image still disables Export
                    sdk_state['err'] = "Vendor Docker image 'qairt-local:2.45' is not built yet."
                    (f10_root / 'calibration' / '00000.npy').write_bytes(b'NPY_DATA')
                    with patch.dict(pages.VENDORS, qualcomm=f10_info), \
                         patch.object(pages, 'check_vendor_image', side_effect=lambda _img: sdk_state['err']):
                        with ui.column() as f10_container2:
                            pages.vendor_config_page('qualcomm')
                        f10_client2 = f10_container2.client
                        f10_export_btn2 = next(
                            e for e in f10_client2.elements.values()
                            if isinstance(e, ui.button) and e.text == 'Export'
                        )
                        self.assertFalse(f10_export_btn2.enabled)
                        f10_container2.delete()

                    # 4. With SDK ready and calibration present, warning badge is hidden and running export preserves final terminal message
                    sdk_state['err'] = None
                    def fake_job_start(self_job, _adp):
                        self_job.status = 'completed'
                        self_job.latency_ms = 5.25
                        self_job.fps = 190.48

                    with patch.dict(pages.VENDORS, qualcomm=f10_info), \
                         patch.object(pages, 'check_vendor_image', return_value=None), \
                         patch.object(pages.ConversionJob, 'start', fake_job_start):
                        with ui.column() as f10_container3:
                            pages.vendor_config_page('qualcomm')
                        f10_client3 = f10_container3.client
                        f10_export_btn3 = next(
                            e for e in f10_client3.elements.values()
                            if isinstance(e, ui.button) and e.text == 'Export'
                        )
                        self.assertTrue(f10_export_btn3.enabled)
                        # Invoke export_model callback directly
                        export_click_listeners = [
                            ev.handler for ev in f10_export_btn3._event_listeners.values()
                            if ev.type == 'click'
                        ]
                        self.assertTrue(export_click_listeners)
                        click_res = export_click_listeners[0](SimpleNamespace())
                        if asyncio.iscoroutine(click_res) or asyncio.isfuture(click_res):
                            await click_res
                        else:
                            await asyncio.sleep(0.05)
                        all_texts = [
                            e.text for e in f10_client3.elements.values()
                            if isinstance(e, ui.label)
                        ]
                        self.assertTrue(
                            any('Export completed' in t and '5.25 ms' in t and '190.5 FPS' in t for t in all_texts),
                            f"Terminal export status was overwritten: {all_texts}",
                        )
                        await _flush_nicegui_tasks()
                        f10_container3.delete()

                # Verify all 4 local vendors allow Export with ONLY an .onnx file uploaded
                # and /history displays the synthetic calibration warning badge
                from app.core.calibration_pipeline import SYNTHETIC_CALIBRATION_BADGE
                from app.core.history_db import list_conversions, record_conversion
                from app.vendors.deepx import DeepxAdapter
                from app.vendors.nxp import NxpAdapter

                for slug, adapter_cls in (
                    ('qualcomm', QualcommAdapter),
                    ('hailo', HailoAdapter),
                    ('nxp', NxpAdapter),
                    ('deepx', DeepxAdapter),
                ):
                    with tempfile.TemporaryDirectory() as only_onnx_tmp:
                        ocmon = Path(only_onnx_tmp)

                        class OnlyOnnxAdapter(adapter_cls):
                            @property
                            def active_config_path(self):
                                return ocmon / 'config.yaml'

                        oadapter = OnlyOnnxAdapter()
                        vinfo_only = helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, 32, 32])
                        omodel = ocmon / 'models' / 'only.onnx'
                        omodel.parent.mkdir(parents=True, exist_ok=True)
                        onnx.save(helper.make_model(helper.make_graph([], 'net', [vinfo_only], [vinfo_only])), str(omodel))
                        save_config(
                            {
                                'model': {
                                    'path': 'models/only.onnx',
                                    'inputs': [{'name': 'images', 'shape': [1, 3, 32, 32], 'dtype': 'float32'}],
                                },
                                'output': {'directory': 'output/', 'name': 'model'},
                            },
                            str(ocmon / 'config.yaml'),
                        )
                        oinfo = dict(pages.VENDORS[slug], adapter=oadapter, enabled=True)
                        with patch.dict(pages.VENDORS, **{slug: oinfo}), \
                             patch.object(pages, 'check_vendor_image', return_value=None):
                            with ui.column() as ocol:
                                pages.vendor_config_page(slug)
                            oexport = next(
                                e for e in ocol.client.elements.values()
                                if isinstance(e, ui.button) and e.text == 'Export'
                            )
                            self.assertTrue(oexport.enabled, f'Export disabled for {slug} with only .onnx')
                            obadges = [
                                e for e in ocol.client.elements.values()
                                if isinstance(e, ui.label) and SYNTHETIC_CALIBRATION_BADGE in (e.text or '')
                            ]
                            self.assertTrue(obadges and obadges[0].visible)
                            await _flush_nicegui_tasks()
                            ocol.delete()

                with tempfile.TemporaryDirectory() as htmp:
                    hdb = Path(htmp) / 'history.db'
                    record_conversion(
                        run_id='synth_hist_1',
                        vendor_slug='qualcomm',
                        vendor_name='Qualcomm',
                        original_model_name='net.onnx',
                        io_details='in: images [1, 3, 32, 32] float32',
                        settings_summary='W8/A8',
                        status='completed',
                        artifact_name='model (.cpp + .bin)',
                        artifact_paths=[],
                        calibration_source='synthetic',
                        db_path=hdb,
                    )
                    with patch.object(
                        pages,
                        'list_conversions',
                        side_effect=lambda vendor_slug=None, search=None: list_conversions(vendor_slug=vendor_slug, search=search, db_path=hdb),
                    ):
                        with ui.column() as hpage_col:
                            pages.history_page()
                        htable = next(
                            e for e in hpage_col.client.elements.values()
                            if isinstance(e, ui.table)
                        )
                        self.assertEqual(len(htable.rows), 1)
                        self.assertEqual(htable.rows[0]['calibration_source'], 'synthetic')
                        self.assertEqual(htable.rows[0]['calibration_warning_badge'], SYNTHETIC_CALIBRATION_BADGE)
                        await _flush_nicegui_tasks()
                        hpage_col.delete()

                # Verify minimal top section vs collapsed Advanced panel, Default/<N> modified pill,
                # empty target device blocking Export, auto-open on advanced error, and exporting with Advanced collapsed
                from app.vendors.qaihub import QaiHubAdapter

                def _has_ancestor(elem, ancestor) -> bool:
                    cur = elem
                    while cur is not None:
                        slot = getattr(cur, 'parent_slot', None)
                        parent = getattr(slot, 'parent', None) if slot is not None else None
                        if parent is ancestor:
                            return True
                        cur = parent
                    return False

                prep_labels = {
                    'Resize Strategy',
                    'Interpolation',
                    'Pad Value (0–255)',
                    'Pad Position',
                    'Color Format',
                }
                for slug, adapter_cls, expected_top_labels in (
                    (
                        'qualcomm',
                        QualcommAdapter,
                        {
                            'Calibration Directory',
                            *prep_labels,
                            'Calibration Sample Count',
                            'Quantization Sensitivity Analysis',
                            'Output Name',
                        },
                    ),
                    ('qaihub', QaiHubAdapter, {'Target Device', 'Output Name'}),
                    (
                        'hailo',
                        HailoAdapter,
                        {
                            'Target Chip Architecture',
                            'Calibration Directory',
                            *prep_labels,
                            'Normalization Ownership',
                            'Input Normalization',
                            'Normalization Mean (RGB)',
                            'Normalization Std (RGB)',
                            'Noise Analysis Sample Count',
                            'Analysis Dataset Folder',
                            'Analysis Batch Size',
                            'Layer Noise & Sensitivity Analysis',
                            'Output Name',
                        },
                    ),
                    (
                        'nxp',
                        NxpAdapter,
                        {
                            'Target SoC',
                            'Calibration Directory',
                            *prep_labels,
                            'Calibration Sample Count',
                            'Quantization Sensitivity Analysis',
                            'Output Name',
                        },
                    ),
                    (
                        'deepx',
                        DeepxAdapter,
                        {
                            'Target NPU',
                            'Calibration Directory',
                            *prep_labels,
                            'Calibration Sample Count',
                            'Quantization Sensitivity Analysis',
                            'Output Name',
                        },
                    ),
                ):
                    with tempfile.TemporaryDirectory() as adv_tmp:
                        acmon = Path(adv_tmp)

                        class AdvTestAdapter(adapter_cls):
                            @property
                            def active_config_path(self):
                                return acmon / 'config.yaml'

                        a_adapter = AdvTestAdapter()
                        vinfo_adv = helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, 32, 32])
                        amodel = acmon / 'models' / 'm.onnx'
                        amodel.parent.mkdir(parents=True, exist_ok=True)
                        onnx.save(helper.make_model(helper.make_graph([], 'net', [vinfo_adv], [vinfo_adv])), str(amodel))
                        save_config(
                            {
                                'model': {
                                    'path': 'models/m.onnx',
                                    'inputs': [{'name': 'images', 'shape': [1, 3, 32, 32], 'dtype': 'float32'}],
                                },
                            },
                            str(acmon / 'config.yaml'),
                        )
                        captured_job_configs: list[dict] = []

                        def capture_job_start(self_job, _adp):
                            captured_job_configs.append(dict(self_job.config))
                            self_job.status = 'completed'

                        ainfo = dict(pages.VENDORS[slug], adapter=a_adapter, enabled=True)
                        with patch.dict(pages.VENDORS, **{slug: ainfo}), \
                             patch.object(pages, 'check_vendor_image', return_value=None), \
                             patch.object(pages.ConversionJob, 'start', capture_job_start):
                            with ui.column() as acol:
                                pages.vendor_config_page(slug)
                            aclient = acol.client
                            adv_exp = next(
                                e for e in aclient.elements.values()
                                if isinstance(e, ui.expansion) and e.text == 'Advanced'
                            )
                            # Collapsed by default with "Default" pill
                            self.assertFalse(adv_exp.value, f'Advanced should be collapsed by default for {slug}')
                            adv_pills = [
                                e for e in aclient.elements.values()
                                if isinstance(e, ui.label) and 'advanced-status-pill' in e._classes
                            ]
                            self.assertEqual(len(adv_pills), 1)
                            self.assertEqual(adv_pills[0].text, 'Default')

                            # Check every config field label placement relative to adv_exp
                            all_field_labels = {f['label']: bool(f.get('advanced', False)) for f in a_adapter.config_fields}
                            outside_field_labels = set()
                            for elem in aclient.elements.values():
                                if isinstance(elem, ui.label) and elem.text in all_field_labels:
                                    in_adv = _has_ancestor(elem, adv_exp)
                                    if all_field_labels[elem.text]:
                                        self.assertTrue(in_adv, f'{elem.text} on {slug} must be inside Advanced')
                                    else:
                                        self.assertFalse(in_adv, f'{elem.text} on {slug} must be outside Advanced')
                                        outside_field_labels.add(elem.text)
                            self.assertEqual(outside_field_labels, expected_top_labels)

                            # Exporting with Advanced collapsed uses template defaults
                            aexport = next(
                                e for e in aclient.elements.values()
                                if isinstance(e, ui.button) and e.text == 'Export'
                            )
                            self.assertTrue(aexport.enabled)
                            click_handlers = [
                                ev.handler for ev in aexport._event_listeners.values()
                                if ev.type == 'click'
                            ]
                            res_click = click_handlers[0](SimpleNamespace())
                            if asyncio.iscoroutine(res_click) or asyncio.isfuture(res_click):
                                await res_click
                            else:
                                await asyncio.sleep(0.05)
                            self.assertEqual(len(captured_job_configs), 1)
                            self.assertEqual(captured_job_configs[0]['output']['name'], 'model')
                            if slug == 'hailo':
                                self.assertEqual(captured_job_configs[0]['hardware']['hw_arch'], 'hailo10h')
                                self.assertEqual(captured_job_configs[0]['compile']['compiler_optimization_level'], 'max')
                            elif slug == 'qaihub':
                                self.assertEqual(captured_job_configs[0]['target']['device'], 'Samsung Galaxy S24 (Family)')
                                self.assertEqual(captured_job_configs[0]['target']['runtime'], 'qnn_dlc')
                            elif slug == 'deepx':
                                self.assertEqual(captured_job_configs[0]['target']['npu'], 'DX-M1')
                                self.assertEqual(captured_job_configs[0]['calibration']['method'], 'ema')
                            elif slug in ('qualcomm', 'nxp'):
                                self.assertEqual(captured_job_configs[0]['quantization']['weights_bitwidth'], 8)
                            await _flush_nicegui_tasks()
                            acol.delete()

                # Empty target device blocks Export in UI, while invalid advanced config auto-opens Advanced with "<N> modified"
                for slug, adapter_cls, empty_section in (
                    ('hailo', HailoAdapter, {'hardware': {'hw_arch': ''}}),
                    ('qaihub', QaiHubAdapter, {'target': {'device': ''}}),
                    ('deepx', DeepxAdapter, {'target': {'npu': ''}}),
                ):
                    with tempfile.TemporaryDirectory() as empty_dev_tmp:
                        ecmon = Path(empty_dev_tmp)

                        class EmptyUiAdapter(adapter_cls):
                            @property
                            def active_config_path(self):
                                return ecmon / 'config.yaml'

                        eadapter = EmptyUiAdapter()
                        vinfo_e = helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, 32, 32])
                        emodel = ecmon / 'models' / 'm.onnx'
                        emodel.parent.mkdir(parents=True, exist_ok=True)
                        onnx.save(helper.make_model(helper.make_graph([], 'net', [vinfo_e], [vinfo_e])), str(emodel))
                        save_config(
                            {
                                'model': {
                                    'path': 'models/m.onnx',
                                    'inputs': [{'name': 'images', 'shape': [1, 3, 32, 32], 'dtype': 'float32'}],
                                },
                                **empty_section,
                            },
                            str(ecmon / 'config.yaml'),
                        )
                        einfo = dict(pages.VENDORS[slug], adapter=eadapter, enabled=True)
                        with patch.dict(pages.VENDORS, **{slug: einfo}), \
                             patch.object(pages, 'check_vendor_image', return_value=None):
                            with ui.column() as ecol:
                                pages.vendor_config_page(slug)
                            eexport = next(
                                e for e in ecol.client.elements.values()
                                if isinstance(e, ui.button) and e.text == 'Export'
                            )
                            self.assertFalse(eexport.enabled, f'Empty target device must block Export on {slug}')
                            await _flush_nicegui_tasks()
                            ecol.delete()

                with tempfile.TemporaryDirectory() as bad_adv_tmp:
                    bcmon = Path(bad_adv_tmp)

                    class BadAdvNxp(NxpAdapter):
                        @property
                        def active_config_path(self):
                            return bcmon / 'config.yaml'

                    bad_nxp = BadAdvNxp()
                    vinfo_b = helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, 32, 32])
                    bmodel = bcmon / 'models' / 'm.onnx'
                    bmodel.parent.mkdir(parents=True, exist_ok=True)
                    onnx.save(helper.make_model(helper.make_graph([], 'net', [vinfo_b], [vinfo_b])), str(bmodel))
                    save_config(
                        {
                            'model': {
                                'path': 'models/m.onnx',
                                'inputs': [{'name': 'images', 'shape': [1, 3, 32, 32], 'dtype': 'float32'}],
                            },
                            'quantization': {'weights_bitwidth': 8, 'act_bitwidth': 16},
                        },
                        str(bcmon / 'config.yaml'),
                    )
                    binfo = dict(pages.VENDORS['nxp'], adapter=bad_nxp, enabled=True)
                    with patch.dict(pages.VENDORS, nxp=binfo), \
                         patch.object(pages, 'check_vendor_image', return_value=None):
                        with ui.column() as bcol:
                            pages.vendor_config_page('nxp')
                        bexp = next(
                            e for e in bcol.client.elements.values()
                            if isinstance(e, ui.expansion) and e.text == 'Advanced'
                        )
                        bpill = next(
                            e for e in bcol.client.elements.values()
                            if isinstance(e, ui.label) and 'advanced-status-pill' in e._classes
                        )
                        self.assertTrue(bexp.value, 'Advanced panel must auto-open when config_error flags an advanced setting')
                        self.assertEqual(bpill.text, '1 modified')
                        await _flush_nicegui_tasks()
                        bcol.delete()

                # Verify /install?vendor=<slug> highlights and centers only the clicked uninstalled vendor
                scheduled_timers: list[tuple[float, object, bool]] = []
                with (
                    patch.object(pages, 'check_docker_daemon', return_value=None),
                    patch.object(pages, 'list_installed_vendor_versions', return_value=[]),
                    patch.object(pages, 'check_vendor_image', return_value='missing'),
                    patch.object(pages, 'find_qualcomm_zips', return_value=[]),
                    patch.object(pages, 'find_hailo_wheels', return_value=[]),
                    patch.object(pages.ui, 'timer', side_effect=lambda interval, cb, once=False: scheduled_timers.append((interval, cb, once))),
                    patch.object(pages.ui, 'run_javascript') as mock_js,
                ):
                    with ui.column() as icol:
                        pages.install_sdks_page(vendor='deepx')
                    deepx_cards = [
                        e for e in icol.client.elements.values()
                        if e._props.get('id') == 'install-card-deepx'
                    ]
                    self.assertEqual(len(deepx_cards), 1)
                    self.assertIn('install-card--focused', deepx_cards[0]._classes)
                    onnx_cards = [
                        e for e in icol.client.elements.values()
                        if e._props.get('id') == 'install-card-onnx'
                    ]
                    self.assertEqual(len(onnx_cards), 1)
                    self.assertNotIn('install-card--focused', onnx_cards[0]._classes)
                    focused_cards = [
                        e for e in icol.client.elements.values()
                        if 'install-card--focused' in e._classes
                    ]
                    self.assertEqual(len(focused_cards), 1)
                    once_timers = [t for t in scheduled_timers if t[2] is True]
                    self.assertEqual(len(once_timers), 1)
                    once_timers[0][1]()
                    mock_js.assert_called_once()
                    js_arg = mock_js.call_args.args[0]
                    self.assertIn('install-card-deepx', js_arg)
                    self.assertIn("block: 'center'", js_arg)
                    await _flush_nicegui_tasks()
                    icol.delete()

                # Verify Hailo Install button is always clickable to reinstall over an existing or failed installation
                with tempfile.TemporaryDirectory() as h_reinstall_tmp:
                    h_vendor_root = Path(h_reinstall_tmp)
                    (h_vendor_root / 'cmon').mkdir(parents=True, exist_ok=True)
                    (h_vendor_root / 'Dockerfile').write_text('FROM ubuntu:22.04\n', encoding='utf-8')
                    whl_path = h_vendor_root / 'hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl'
                    import zipfile as _zf_mod
                    with _zf_mod.ZipFile(whl_path, 'w') as zf:
                        zf.writestr('hailo/__init__.py', '')

                    class ReinstallHailo(HailoAdapter):
                        @property
                        def cmon_dir(self):
                            return h_vendor_root / 'cmon'

                    installed_state = {'vers': ['5.3.0']}
                    attempt = {'n': 0}

                    def fake_job_start(self_job, *args, **kwargs):
                        attempt['n'] += 1
                        # Simulate pre-install deletion of existing image
                        installed_state['vers'] = []
                        if attempt['n'] == 1:
                            self_job.status = 'failed'
                            self_job.error = 'Simulated Hailo build error'
                        else:
                            installed_state['vers'] = ['5.3.0']
                            self_job.status = 'completed'

                    h_re_info = dict(pages.VENDORS['hailo'], adapter=ReinstallHailo(), enabled=True)
                    with (
                        patch.dict(pages.VENDORS, hailo=h_re_info),
                        patch.object(pages, 'check_docker_daemon', return_value=None),
                        patch.object(
                            pages,
                            'list_installed_vendor_versions',
                            side_effect=lambda repo: list(installed_state['vers']) if 'hailo' in str(repo) else [],
                        ),
                        patch.object(
                            pages,
                            'check_vendor_image',
                            side_effect=lambda img, allow_any_repo_tag=False: None if ('hailo' in str(img) and installed_state['vers']) else 'missing',
                        ),
                        patch.object(pages, 'find_qualcomm_zips', return_value=[]),
                        patch.object(pages, 'find_hailo_wheels', return_value=[whl_path]),
                        patch.object(pages.ImageBuildJob, 'start', fake_job_start),
                        patch.object(pages.ui, 'timer', return_value=None),
                    ):
                        with ui.column() as rcol:
                            pages.install_sdks_page(vendor='hailo')
                        hailo_card = next(
                            e for e in rcol.client.elements.values()
                            if e._props.get('id') == 'install-card-hailo'
                        )
                        h_btns = [
                            e for e in hailo_card.descendants()
                            if isinstance(e, ui.button) and e.text in ('Install', 'Install / Build Version')
                        ]
                        self.assertEqual(len(h_btns), 1)
                        h_btn = h_btns[0]
                        c_btns = [
                            e for e in hailo_card.descendants()
                            if isinstance(e, ui.button) and e.text == 'Cancel'
                        ]
                        self.assertEqual(len(c_btns), 1)
                        c_btn = c_btns[0]
                        self.assertTrue(h_btn.enabled)
                        self.assertFalse(c_btn.enabled)
                        click_handlers = [
                            ev.handler for ev in h_btn._event_listeners.values()
                            if ev.type == 'click'
                        ]
                        cancel_handlers = [
                            ev.handler for ev in c_btn._event_listeners.values()
                            if ev.type == 'click'
                        ]
                        self.assertTrue(click_handlers)
                        self.assertTrue(cancel_handlers)

                        # 1st click: existing 5.3.0 is deleted, build fails -> card resets to Not installed & Install re-enabled / Cancel disabled
                        res1 = click_handlers[0](SimpleNamespace())
                        if asyncio.iscoroutine(res1) or asyncio.isfuture(res1):
                            await res1
                        await _flush_nicegui_tasks()
                        await asyncio.sleep(0.05)
                        await _flush_nicegui_tasks()
                        self.assertTrue(h_btn.enabled)
                        self.assertFalse(c_btn.enabled)
                        self.assertEqual(h_btn.text, 'Install')
                        card_texts_after_fail = [
                            e.text for e in hailo_card.descendants() if isinstance(e, ui.label)
                        ]
                        self.assertIn('▲ Not installed', card_texts_after_fail)
                        self.assertIn('Simulated Hailo build error', card_texts_after_fail)

                        # 2nd click: retry install succeeds cleanly
                        res2 = click_handlers[0](SimpleNamespace())
                        if asyncio.iscoroutine(res2) or asyncio.isfuture(res2):
                            await res2
                        await _flush_nicegui_tasks()
                        await asyncio.sleep(0.05)
                        await _flush_nicegui_tasks()
                        self.assertTrue(h_btn.enabled)
                        self.assertFalse(c_btn.enabled)
                        self.assertEqual(h_btn.text, 'Install / Build Version')
                        card_texts_after_ok = [
                            e.text for e in hailo_card.descendants() if isinstance(e, ui.label)
                        ]
                        self.assertTrue(any('● Ready' in t for t in card_texts_after_ok))

                        # 3rd click: during an active blocking build, Install is disabled and Cancel is enabled;
                        # clicking Cancel interrupts it and flips Cancel -> disabled, Install -> enabled
                        import threading as _threading
                        build_started = _threading.Event()
                        allow_finish = _threading.Event()

                        def blocking_job_start(self_job, *args, **kwargs):
                            self_job.status = 'running'
                            build_started.set()
                            allow_finish.wait(timeout=2.0)
                            self_job.status = 'cancelled' if self_job.cancelled else 'completed'

                        async def threaded_io(fn, *a, **kw):
                            return await asyncio.to_thread(fn, *a, **kw)

                        with (
                            patch.object(pages.run, 'io_bound', threaded_io),
                            patch.object(pages.ImageBuildJob, 'start', blocking_job_start),
                            patch.object(pages, 'cancel_active_build', side_effect=lambda s: allow_finish.set() or True) as mock_cancel,
                        ):
                            res3 = click_handlers[0](SimpleNamespace())
                            if asyncio.iscoroutine(res3) or asyncio.isfuture(res3):
                                asyncio.create_task(res3)
                            for _ in range(40):
                                if build_started.is_set():
                                    break
                                await asyncio.sleep(0.01)
                            self.assertTrue(build_started.is_set())
                            self.assertFalse(h_btn.enabled)
                            self.assertTrue(c_btn.enabled)

                            cres = cancel_handlers[0](SimpleNamespace())
                            if asyncio.iscoroutine(cres) or asyncio.isfuture(cres):
                                await cres
                            await asyncio.sleep(0.05)
                            await _flush_nicegui_tasks()
                            mock_cancel.assert_called_once_with('hailo')
                            self.assertTrue(h_btn.enabled)
                            self.assertFalse(c_btn.enabled)
                            card_texts_after_cancel = [
                                e.text for e in hailo_card.descendants() if isinstance(e, ui.label)
                            ]
                            self.assertIn('Installation cancelled.', card_texts_after_cancel)

                        await _flush_nicegui_tasks()
                        rcol.delete()


if __name__ == '__main__':
    unittest.main()
