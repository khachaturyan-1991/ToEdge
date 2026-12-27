import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from app.core.config import save_config
from app.core.converter import ConversionJob
from app.core.history_db import summarize_settings
from app.core.docker_runner import (
    DockerRunner,
    check_docker_daemon,
    check_vendor_image,
    detect_host_uid_gid,
    format_docker_error,
    list_installed_vendor_versions,
    normalize_workspace_ownership,
    remove_vendor_images,
)
from app.core.image_builder import (
    QUALCOMM_QAIRT_VERSIONS,
    ImageBuildJob,
    configure_qaihub_token,
    extract_hailo_wheel_version,
    extract_qualcomm_zip_version,
    find_qualcomm_zips,
    normalize_qairt_build_version,
)
from app.vendors.qualcomm import QualcommAdapter
from app.vendors.hailo import HailoAdapter, supported_hailo_chips
from app.vendors.nxp import NxpAdapter
from app.vendors.qaihub import QAIHUB_TOKEN_VOLUME, QaiHubAdapter
from app.vendors.deepx import DeepxAdapter
from vendor_containers.deepx.cmon.app.convert import build_dxcom_config
import onnx
from onnx import helper, TensorProto


def tensor_input(name: str = "image", shape: list[int] | None = None, dtype=TensorProto.FLOAT):
    return helper.make_tensor_value_info(name, dtype, shape or [1, 3])


def write_model(path, inputs=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    in_list = list(inputs) if inputs else [tensor_input("image", [1, 3])]
    onnx.save(helper.make_model(helper.make_graph([], "test", in_list, [in_list[0]])), str(path))


class ExportTests(unittest.TestCase):
    def test_worker_success_failure_and_snapshot(self):
        for code in (0, 3):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as folder:
                adapter = Mock()
                adapter.active_config_path = Path(folder) / 'config.yaml'
                adapter.input_error.side_effect = QualcommAdapter().input_error
                write_model(Path(folder) / 'models/test.onnx')
                adapter.docker_image.return_value = 'qairt-local:2.45'
                adapter.docker_volumes.return_value = {folder: {'bind': '/workspace/cmon', 'mode': 'rw'}}
                adapter.docker_command.side_effect = QualcommAdapter().docker_command
                runner = Mock()
                runner.run_container.return_value = 'worker'
                runner.stream_logs.return_value = [b'conversion log\n']
                runner.wait.return_value = code
                cfg = {'model': {'path': 'models/test.onnx'}}
                job = ConversionJob('qualcomm', cfg)
                cfg['model']['path'] = 'changed.onnx'
                job.start(adapter, lambda: runner)
                self.assertEqual(job.status, 'completed' if code == 0 else 'failed')
                snapshot = next(Path(folder).rglob('config.yaml')).read_text()
                self.assertIn('models/test.onnx', snapshot)
                self.assertNotIn('changed.onnx', snapshot)
                command = runner.run_container.call_args.kwargs['command']
                self.assertTrue(command[-1].startswith('/workspace/cmon/output/.jobs/'))
                runner.remove.assert_called_once_with('worker')
                runner.close.assert_called_once()
                self.assertIn('conversion log', ''.join(job.logs))

    def test_qualcomm_layout_and_absolute_entrypoint(self):
        adapter = QualcommAdapter()
        root = adapter.active_config_path.parent
        self.assertEqual(root.parts[-3:], ('vendor_containers', 'qualcomm', 'cmon'))
        self.assertTrue((root / 'app' / 'convert.py').is_file())
        self.assertEqual(adapter.docker_volumes(Path('.'))[str(root)]['bind'], '/workspace/cmon')
        self.assertEqual(adapter.docker_command(Path('/workspace/cmon/config.yaml')),
                         ['python', '/workspace/cmon/app/convert.py', '--config', '/workspace/cmon/config.yaml'])

    def test_hailo_layout_and_entrypoint(self):
        adapter = HailoAdapter()
        root = adapter.active_config_path.parent
        self.assertEqual(root.parts[-3:], ('vendor_containers', 'hailo', 'cmon'))
        self.assertTrue((root / 'app' / 'convert.py').is_file())
        self.assertTrue((root / 'app' / 'main.py').is_file())
        self.assertTrue((root / 'app' / 'converter.py').is_file())
        self.assertTrue((root / 'app' / '2npy.py').is_file())
        self.assertTrue(adapter.config_template_path.is_file())
        keys = [f['key'] for f in adapter.config_fields]
        self.assertIn('calibration.directory', keys)
        self.assertIn('optimize.model_script', keys)
        self.assertIn('optimize.flavor.optimization_level', keys)
        self.assertNotIn('quantization.weights_bitwidth', keys)
        self.assertIn('output.name', keys)
        self.assertNotIn('output.directory', keys)
        self.assertEqual(adapter.docker_volumes(Path('.'))[str(root)]['bind'], '/workspace/cmon')
        self.assertEqual(adapter.docker_command(Path('/workspace/cmon/config.yaml')),
                         ['python3', '-m', 'app.convert', '--config', '/workspace/cmon/config.yaml'])

    def test_nxp_layout_and_entrypoint(self):
        adapter = NxpAdapter()
        root = adapter.active_config_path.parent
        self.assertEqual(root.parts[-3:], ('vendor_containers', 'nxp', 'cmon'))
        self.assertTrue((root / 'app' / 'convert.py').is_file())
        self.assertTrue((root / 'app' / 'converter.py').is_file())
        self.assertTrue((root / 'app' / 'dataloader.py').is_file())
        self.assertTrue(adapter.config_template_path.is_file())
        keys = [f['key'] for f in adapter.config_fields]
        self.assertIn('calibration.directory', keys)
        self.assertIn('quantization.weights_bitwidth', keys)
        self.assertNotIn('quantization.float_bitwidth', keys)
        self.assertIn('output.name', keys)
        self.assertNotIn('output.directory', keys)
        self.assertEqual(adapter.docker_volumes(Path('.'))[str(root)]['bind'], '/workspace/cmon')
        self.assertEqual(adapter.docker_command(Path('/workspace/cmon/config.yaml')),
                         ['python', '/workspace/cmon/app/convert.py', '--config', '/workspace/cmon/config.yaml'])

    def test_missing_model_does_not_start_worker(self):
        factory = Mock()
        job = ConversionJob('qualcomm', {})
        job.start(Mock(), factory)
        self.assertEqual(job.status, 'failed')
        factory.assert_not_called()

    def test_docker_failure_releases_lock(self):
        for _ in range(2):
            with tempfile.TemporaryDirectory() as folder:
                adapter = Mock(active_config_path=Path(folder) / 'config.yaml')
                adapter.name = 'Qualcomm QAIRT'
                adapter.slug = 'qualcomm'
                adapter.docker_image.return_value = 'qairt-local:2.45'
                adapter.docker_command.return_value = ['echo']
                adapter.artifact_candidates.return_value = ([], [])
                adapter.format_artifact_name.return_value = 'model'
                adapter.summarize_settings.return_value = 'Default'
                adapter.input_error.side_effect = QualcommAdapter().input_error
                write_model(Path(folder) / 'm.onnx')
                runner = Mock()
                runner.run_container.side_effect = RuntimeError('Docker unavailable')
                job = ConversionJob('qualcomm', {'model': {'path': 'm.onnx'}})
                job.start(adapter, lambda: runner)
                self.assertEqual(job.error, 'Docker unavailable')
                runner.remove.assert_not_called()
                runner.close.assert_called_once()

    def test_duplicate_export_rejected(self):
        from app.core.converter import get_export_lock
        with get_export_lock('qualcomm'):
            job = ConversionJob('qualcomm', {})
            job.start(Mock())
            self.assertIn('Another qualcomm export', job.error)
            # A different vendor must not be blocked by Qualcomm's lock.
            other = ConversionJob('hailo', {})
            other.start(Mock())
            self.assertEqual(other.error, 'Enter a model path before exporting.')

    def test_host_mount_translation(self):
        with patch('app.core.docker_runner.docker.from_env') as factory, patch('app.core.docker_runner.Path.exists', return_value=True), patch.dict('os.environ', HOSTNAME='ui'):
            factory.return_value.containers.get.return_value.attrs = {'Mounts': [
                {'Type': 'bind', 'Source': '/host/cmon', 'Destination': '/workspace/cmon'}]}
            runner = DockerRunner()
            self.assertEqual(runner.host_path('/workspace/cmon/output'), '/host/cmon/output')
            with self.assertRaises(ValueError):
                runner.host_path('/unmounted/path')

    def test_stale_stopped_container_is_removed_before_run(self):
        with patch('app.core.docker_runner.docker.from_env') as factory, patch('app.core.docker_runner.Path.exists', return_value=False):
            client = factory.return_value
            stale = Mock(status='exited')
            client.containers.get.return_value = stale
            client.containers.run.return_value = Mock(id='new-id')
            runner = DockerRunner()
            cid = runner.run_container('hailo-local:5.3', ['python3'], name='toedge-export-hailo')
            self.assertEqual(cid, 'new-id')
            stale.remove.assert_called_once_with(force=True)

    def test_image_build_job_streams_logs_and_handles_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            ctx = Path(folder)
            (ctx / 'Dockerfile').write_text('FROM ubuntu:24.04\n')
            client = Mock()
            client.api.build.return_value = [
                {'stream': 'Step 1/1 : FROM ubuntu:24.04\n'},
                {'stream': 'Successfully built abc123\n'},
            ]
            job = ImageBuildJob('qualcomm', ctx, 'qairt-local:2.45', {'QAIRT_VERSION': '2.45.0.260326'})
            job.start(lambda: client)
            self.assertEqual(job.status, 'completed')
            self.assertIn('Step 1/1', ''.join(job.logs))
            client.api.build.assert_called_once()
            self.assertEqual(client.api.build.call_args.kwargs['buildargs'], {'QAIRT_VERSION': '2.45.0.260326'})

            # Stream error chunk marks job as failed
            client.api.build.return_value = [{'error': 'network timeout'}]
            failed_job = ImageBuildJob('qualcomm', ctx, 'qairt-local:2.45')
            failed_job.start(lambda: client)
            self.assertEqual(failed_job.status, 'failed')
            self.assertIn('network timeout', failed_job.error)

    def test_ownership_normalization_and_docker_socket_diagnostics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sub = root / 'output' / 'nested'
            sub.mkdir(parents=True)
            artifact = sub / 'model.hef'
            artifact.write_bytes(b'data')
            artifact.chmod(0o600)

            with patch.dict('os.environ', {'HOST_UID': '1001', 'HOST_GID': '1002'}):
                self.assertEqual(detect_host_uid_gid(root), (1001, 1002))
                normalize_workspace_ownership(root / 'output', reference_path=root)
            self.assertEqual(artifact.stat().st_mode & 0o777, 0o600)
            normalize_workspace_ownership(root / 'output', reference_path=root, widen_world_read=True)
            self.assertTrue((artifact.stat().st_mode & 0o644) == 0o644)

        perm_msg = format_docker_error(PermissionError('Permission denied: /var/run/docker.sock'))
        self.assertIn('Docker socket permission denied', perm_msg)
        conn_msg = format_docker_error(RuntimeError('Cannot connect to the Docker daemon at unix:///var/run/docker.sock'))
        self.assertIn('Cannot connect to the Docker daemon', conn_msg)

        self.assertIn(
            'Docker socket permission denied',
            check_docker_daemon(lambda: (_ for _ in ()).throw(PermissionError('Permission denied'))),
        )
        self.assertIn(
            'Cannot connect to the Docker daemon',
            check_vendor_image('hailo-local:5.3', lambda: (_ for _ in ()).throw(RuntimeError('Connection refused'))),
        )

    def test_multi_version_discovery_derivation_and_export_selection(self):
        # 1. Hailo wheel version extraction
        self.assertEqual(
            extract_hailo_wheel_version('hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl'),
            '5.3.0',
        )
        self.assertEqual(
            extract_hailo_wheel_version('/tmp/hailo_dataflow_compiler-5.2.1-py3-none-linux_x86_64.whl'),
            '5.2.1',
        )

        # 2. Qualcomm zip version extraction & archive discovery
        self.assertEqual(extract_qualcomm_zip_version('v2.45.0.260326.zip'), '2.45.0.260326')
        self.assertEqual(extract_qualcomm_zip_version('/tmp/qairt-v2.52.0.zip'), '2.52.0')
        with tempfile.TemporaryDirectory() as qtmp:
            qdir = Path(qtmp)
            (qdir / 'v2.45.0.260326.zip').write_bytes(b'zip')
            self.assertEqual([p.name for p in find_qualcomm_zips(qdir)], ['v2.45.0.260326.zip'])

        # 3. Installed version discovery sorts newest-first for a vendor repository
        fake_client = Mock()
        fake_client.images.list.return_value = [
            Mock(tags=['qairt-local:v2.44.0', 'other:1.0']),
            Mock(tags=['qairt-local:v2.52.0']),
            Mock(tags=['qairt-local:v2.45.0']),
        ]
        versions = list_installed_vendor_versions('qairt-local:2.45', client_factory=lambda: fake_client)
        self.assertEqual(versions, ['v2.52.0', 'v2.45.0', 'v2.44.0'])

        # 4. ConversionJob uses the selected config['docker_version'] tag
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_model(root / 'models' / 'test.onnx')
            out_dir = root / 'output'
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / 'model.cpp').write_text('// QNN cpp\n', encoding='utf-8')
            (out_dir / 'model.bin').write_bytes(b'QNN_BIN')

            class VersionedQualcomm(QualcommAdapter):
                @property
                def active_config_path(self):
                    return root / 'config.yaml'

            adapter = VersionedQualcomm()
            runner = Mock()
            runner.run_container.return_value = 'worker-v'
            runner.stream_logs.return_value = [b'ok\n']
            runner.wait.return_value = 0

            job = ConversionJob(
                'qualcomm',
                {'model': {'path': 'models/test.onnx'}, 'docker_version': 'v2.50.0'},
            )
            job.start(adapter, lambda: runner)
            self.assertEqual(job.status, 'completed')
            self.assertEqual(runner.run_container.call_args.args[0], 'qairt-local:v2.50.0')

    def test_hailo_sdk_version_to_chip_filtering_and_config_sync(self):
        self.assertEqual(supported_hailo_chips('3.28.0'), ['hailo8', 'hailo8l', 'hailo8r'])
        self.assertEqual(supported_hailo_chips('hailo-local:3.29.1'), ['hailo8', 'hailo8l', 'hailo8r'])
        self.assertEqual(supported_hailo_chips('5.3.0'), ['hailo10h', 'hailo15h', 'hailo15l'])
        self.assertEqual(supported_hailo_chips('5.3'), ['hailo10h', 'hailo15h', 'hailo15l'])

        adapter = HailoAdapter()
        keys = [f['key'] for f in adapter.config_fields]
        self.assertIn('hardware.hw_arch', keys)

        cfg = {'hardware': {'hw_arch': 'hailo10h'}}
        updates_v3 = adapter.on_docker_version_change(cfg, '3.28.0')
        self.assertEqual(updates_v3['hardware.hw_arch'], (['hailo8', 'hailo8l', 'hailo8r'], 'hailo8'))
        self.assertEqual(cfg['hardware']['hw_arch'], 'hailo8')

        # Preserves compatible selection within the same DFC major version
        cfg['hardware']['hw_arch'] = 'hailo8l'
        updates_v3_keep = adapter.on_docker_version_change(cfg, '3.29.0')
        self.assertEqual(updates_v3_keep['hardware.hw_arch'][1], 'hailo8l')
        self.assertEqual(cfg['hardware']['hw_arch'], 'hailo8l')

        # Switching back to DFC 5.x resets incompatible hailo8l to default hailo10h
        updates_v5 = adapter.on_docker_version_change(cfg, '5.3.0')
        self.assertEqual(updates_v5['hardware.hw_arch'], (['hailo10h', 'hailo15h', 'hailo15l'], 'hailo10h'))
        self.assertEqual(cfg['hardware']['hw_arch'], 'hailo10h')

    def test_qaihub_adapter_and_token_persistence(self):
        from app.vendors import get_vendor_adapter

        adapter = QaiHubAdapter()
        root = adapter.active_config_path.parent
        self.assertEqual(root.parts[-3:], ('vendor_containers', 'qaihub', 'cmon'))
        self.assertTrue((root / 'app' / 'convert.py').is_file())
        self.assertTrue(adapter.config_template_path.is_file())
        volumes = adapter.docker_volumes(Path('.'))
        self.assertEqual(volumes[str(root)]['bind'], '/workspace/cmon')
        self.assertEqual(volumes[QAIHUB_TOKEN_VOLUME]['bind'], '/root/.qai_hub')
        self.assertEqual(
            adapter.docker_command(Path('/workspace/cmon/config.yaml')),
            ['python3', '-m', 'app.convert', '--config', '/workspace/cmon/config.yaml'],
        )
        self.assertIsNotNone(get_vendor_adapter('qaihub'))

        # Verify QaiHubAdapter fields include curated target device and runtime selectors
        field_keys = {f['key']: f for f in adapter.config_fields}
        self.assertIn('target.device', field_keys)
        self.assertEqual(field_keys['target.device']['type'], 'select')
        self.assertIn('Samsung Galaxy S24 (Family)', field_keys['target.device']['options'])
        self.assertIn('target.runtime', field_keys)

        # Verify configure_qaihub_token runs with persistent volume and env token
        fake_client = Mock()
        configure_qaihub_token('secret-hub-token', client_factory=lambda: fake_client)
        fake_client.images.get.assert_called_once_with('qaihub-local:1.0')
        run_kwargs = fake_client.containers.run.call_args.kwargs
        self.assertEqual(run_kwargs['volumes'][QAIHUB_TOKEN_VOLUME]['bind'], '/root/.qai_hub')
        self.assertEqual(run_kwargs['environment']['QAI_HUB_API_TOKEN'], 'secret-hub-token')

    def test_deepx_adapter_and_dxcom_config_builder(self):
        from app.vendors import get_vendor_adapter
        from vendor_containers.deepx.cmon.app.convert import build_dxcom_config

        adapter = DeepxAdapter()
        root = adapter.active_config_path.parent
        self.assertEqual(root.parts[-3:], ('vendor_containers', 'deepx', 'cmon'))
        self.assertTrue((root / 'app' / 'convert.py').is_file())
        self.assertTrue(adapter.config_template_path.is_file())
        volumes = adapter.docker_volumes(Path('.'))
        self.assertEqual(volumes[str(root)]['bind'], '/workspace/cmon')
        self.assertEqual(
            adapter.docker_command(Path('/workspace/cmon/config.yaml')),
            ['python3', '-m', 'app.convert', '--config', '/workspace/cmon/config.yaml'],
        )
        self.assertIsNotNone(get_vendor_adapter('deepx'))

        field_keys = {f['key']: f for f in adapter.config_fields}
        self.assertIn('target.npu', field_keys)
        self.assertEqual(field_keys['target.npu']['options'], ['DX-M1'])
        self.assertIn('calibration.method', field_keys)
        self.assertIn('calibration.num_samples', field_keys)
        self.assertNotIn('quantization.weights_bitwidth', field_keys)

    def test_deepx_ppu_config_validation_summary_and_dxcom_json(self):
        from app.services import workspace as ws_service
        from vendor_containers.deepx.cmon.app.convert import build_dxcom_config

        with tempfile.TemporaryDirectory() as folder:
            cmon_root = Path(folder)

            class LocalDeepx(DeepxAdapter):
                @property
                def active_config_path(self) -> Path:
                    return cmon_root / 'config.yaml'

            adapter = LocalDeepx()
            tpl = adapter.load_template_defaults()
            self.assertEqual(
                tpl.get('ppu'),
                {
                    'enabled': False,
                    'type': 1,
                    'num_classes': 80,
                    'conf_thres': 0.25,
                    'activation': 'Sigmoid',
                    'topk': 100,
                    'layer': '',
                },
            )
            self.assertEqual(adapter.count_modified_advanced_fields(tpl), 0)

            ws = ws_service.open_workspace(adapter, persist=False)
            fields_off = {f['key']: f for f in ws_service.serialize_fields(ws)}
            self.assertEqual(fields_off['ppu.enabled']['type'], 'checkbox')
            self.assertFalse(fields_off['ppu.enabled']['value'])
            self.assertTrue(fields_off['ppu.enabled']['advanced'])
            for sub in ('ppu.type', 'ppu.num_classes', 'ppu.conf_thres', 'ppu.activation', 'ppu.topk', 'ppu.layer'):
                self.assertTrue(fields_off[sub]['advanced'])
                self.assertFalse(fields_off[sub]['visible'])

            ws.config['ppu']['enabled'] = True
            fields_on = {f['key']: f for f in ws_service.serialize_fields(ws)}
            for sub in ('ppu.type', 'ppu.num_classes', 'ppu.conf_thres', 'ppu.activation', 'ppu.topk', 'ppu.layer'):
                self.assertTrue(fields_on[sub]['visible'])

            # Disabled PPU passes even with empty layer and omits ppu in dx_config.json
            self.assertIsNone(adapter.config_error({'target': {'npu': 'DX-M1'}, 'ppu': {'enabled': False, 'layer': ''}}))
            dx_off = build_dxcom_config(
                input_name='images',
                input_shape=[1, 3, 640, 640],
                height=640,
                width=640,
                dataset_dir=Path('/tmp/ds'),
                calibration_method='ema',
                calibration_num=32,
                ppu={'enabled': False, 'type': 1, 'layer': ''},
            )
            self.assertNotIn('ppu', dx_off)

            # Valid enabled PPU (types 1/2 list of heads & type 0 dict)
            valid_list = '[{"cls_conf": ["/head/Sigmoid"], "bbox": ["/head/Reshape"]}]'
            self.assertIsNone(
                adapter.config_error({
                    'target': {'npu': 'DX-M1'},
                    'ppu': {'enabled': True, 'type': 1, 'num_classes': 80, 'conf_thres': 0.25, 'activation': 'Sigmoid', 'topk': 100, 'layer': valid_list},
                })
            )
            self.assertIsNone(
                adapter.config_error({
                    'target': {'npu': 'DX-M1'},
                    'ppu': {'enabled': True, 'type': 0, 'num_classes': 80, 'conf_thres': 0.25, 'activation': 'None', 'topk': 100, 'layer': '{"cls_conf": {"name": ["a"], "num_anchors": 3}}'},
                })
            )

            # Invalid enabled PPU configs fail with actionable errors
            for bad_ppu in (
                {'enabled': True, 'type': 1, 'layer': ''},
                {'enabled': True, 'type': 1, 'layer': '{not json'},
                {'enabled': True, 'type': 1, 'layer': '[{"cls_conf": ["a"]}]'},
                {'enabled': True, 'type': 2, 'layer': '{"cls_conf": ["a"], "bbox": ["b"]}'},
                {'enabled': True, 'type': 0, 'layer': valid_list},
                {'enabled': True, 'type': 9, 'layer': valid_list},
                {'enabled': True, 'type': 1, 'num_classes': 0, 'layer': valid_list},
                {'enabled': True, 'type': 1, 'conf_thres': 1.5, 'layer': valid_list},
                {'enabled': True, 'type': 1, 'activation': 'ReLU', 'layer': valid_list},
                {'enabled': True, 'type': 1, 'topk': 0, 'layer': valid_list},
            ):
                self.assertIsNotNone(
                    adapter.config_error({'target': {'npu': 'DX-M1'}, 'ppu': bad_ppu}),
                    msg=f'Expected config_error for {bad_ppu!r}',
                )

            # summarize_settings surfaces PPU type when enabled
            self.assertNotIn('PPU', adapter.summarize_settings({'target': {'npu': 'DX-M1'}, 'calibration': {'method': 'ema'}}))
            self.assertIn(
                'PPU (YOLOV8)',
                adapter.summarize_settings({'target': {'npu': 'DX-M1'}, 'calibration': {'method': 'ema'}, 'ppu': {'enabled': True, 'type': 2}}),
            )

            # build_dxcom_config emits dx_com-compatible ppu block
            dx_on = build_dxcom_config(
                input_name='images',
                input_shape=[1, 3, 640, 640],
                height=640,
                width=640,
                dataset_dir=Path('/tmp/ds'),
                calibration_method='ema',
                calibration_num=32,
                ppu={'enabled': True, 'type': 2, 'num_classes': 20, 'conf_thres': 0.3, 'activation': 'Sigmoid', 'topk': 50, 'layer': valid_list},
            )
            self.assertEqual(
                dx_on['ppu'],
                {
                    'type': 2,
                    'num_classes': 20,
                    'conf_thres': 0.3,
                    'activation': 'Sigmoid',
                    'topk': 50,
                    'layer': [{'cls_conf': ['/head/Sigmoid'], 'bbox': ['/head/Reshape']}],
                },
            )

    def test_deepx_ppu_layer_json_file_upload_and_dxcom_generation(self):
        import sys
        from unittest.mock import patch
        from app.vendors.deepx import DeepxAdapter

        deepx_worker_dir = Path(__file__).resolve().parents[1] / 'vendor_containers' / 'deepx' / 'cmon' / 'app'
        if str(deepx_worker_dir) not in sys.path:
            sys.path.insert(0, str(deepx_worker_dir))
        import importlib
        deepx_convert = importlib.import_module('convert')

        adapter = DeepxAdapter()
        ppu_layer_field = next(f for f in adapter.config_fields if f['key'] == 'ppu.layer')
        self.assertEqual(ppu_layer_field['type'], 'file')
        self.assertEqual(ppu_layer_field['accept'], '.json')
        self.assertEqual(ppu_layer_field['dest'], 'ppu_layer.json')
        self.assertEqual(ppu_layer_field['accept_json_types'], (dict, list))

        with tempfile.TemporaryDirectory() as tmpdir:
            cmon = Path(tmpdir)
            with patch.object(DeepxAdapter, 'cmon_dir', new=cmon), patch.object(deepx_convert, 'CMON_ROOT', new=cmon):
                # Valid list JSON for PPU types 1/2
                list_path = cmon / 'ppu_layer.json'
                list_data = [{'cls_conf': ['out0'], 'bbox': ['out1']}]
                list_path.write_text(json.dumps(list_data), encoding='utf-8')
                cfg_list = {
                    'target': {'npu': 'DX-M1'},
                    'ppu': {'enabled': True, 'type': 1, 'num_classes': 80, 'conf_thres': 0.25, 'activation': 'Sigmoid', 'topk': 100, 'layer': 'ppu_layer.json'},
                }
                self.assertIsNone(adapter.config_error(cfg_list))
                dx_list = deepx_convert.build_dxcom_config(
                    input_name='images',
                    input_shape=[1, 3, 640, 640],
                    height=640,
                    width=640,
                    dataset_dir=cmon / 'ds',
                    calibration_method='ema',
                    calibration_num=32,
                    ppu=cfg_list['ppu'],
                )
                self.assertEqual(dx_list['ppu']['layer'], list_data)

                # Valid dict JSON for PPU type 0
                dict_data = {'cls_conf': {'name': ['a'], 'num_anchors': 3}}
                list_path.write_text(json.dumps(dict_data), encoding='utf-8')
                cfg_dict = {
                    'target': {'npu': 'DX-M1'},
                    'ppu': {'enabled': True, 'type': 0, 'num_classes': 80, 'conf_thres': 0.25, 'activation': 'None', 'topk': 100, 'layer': 'ppu_layer.json'},
                }
                self.assertIsNone(adapter.config_error(cfg_dict))
                dx_dict = deepx_convert.build_dxcom_config(
                    input_name='images',
                    input_shape=[1, 3, 640, 640],
                    height=640,
                    width=640,
                    dataset_dir=cmon / 'ds',
                    calibration_method='ema',
                    calibration_num=32,
                    ppu=cfg_dict['ppu'],
                )
                self.assertEqual(dx_dict['ppu']['layer'], dict_data)

                # Non-.json extension rejected
                bad_ext = cmon / 'ppu_layer.txt'
                bad_ext.write_text(json.dumps(list_data), encoding='utf-8')
                self.assertIsNotNone(adapter.config_error({'target': {'npu': 'DX-M1'}, 'ppu': {'enabled': True, 'type': 1, 'layer': 'ppu_layer.txt'}}))

                # Missing JSON rejected
                self.assertIsNotNone(adapter.config_error({'target': {'npu': 'DX-M1'}, 'ppu': {'enabled': True, 'type': 1, 'layer': 'missing.json'}}))
                with self.assertRaises(FileNotFoundError):
                    deepx_convert.build_dxcom_config(
                        input_name='images',
                        input_shape=[1, 3, 640, 640],
                        height=640,
                        width=640,
                        dataset_dir=cmon / 'ds',
                        calibration_method='ema',
                        calibration_num=32,
                        ppu={'enabled': True, 'type': 1, 'layer': 'missing.json'},
                    )

                # Invalid JSON syntax rejected
                list_path.write_text('{bad json', encoding='utf-8')
                self.assertIsNotNone(adapter.config_error(cfg_list))
                with self.assertRaises(ValueError):
                    deepx_convert.build_dxcom_config(
                        input_name='images',
                        input_shape=[1, 3, 640, 640],
                        height=640,
                        width=640,
                        dataset_dir=cmon / 'ds',
                        calibration_method='ema',
                        calibration_num=32,
                        ppu=cfg_list['ppu'],
                    )

    def test_f05_effective_precision_and_target_validation(self):
        # 1. QaiHubAdapter does not expose unused calibration or quantization controls
        qai = QaiHubAdapter()
        qai_keys = {f['key'] for f in qai.config_fields}
        self.assertNotIn('calibration.directory', qai_keys)
        self.assertNotIn('quantization.weights_bitwidth', qai_keys)
        self.assertIsNone(qai.config_error({'target': {'device': 'Samsung Galaxy S24 (Family)', 'runtime': 'qnn_dlc'}}))
        self.assertIsNotNone(qai.config_error({'target': {'device': '', 'runtime': 'qnn_dlc'}}))
        self.assertIsNotNone(qai.config_error({'target': {'device': 'Samsung Galaxy S24 (Family)', 'runtime': 'invalid_rt'}}))

        # 2. NxpAdapter rejects 4-bit weights, mismatched W8/A16 or W16/A8, and imx95 + FP16
        nxp = NxpAdapter()
        nxp_fields = {f['key']: f for f in nxp.config_fields}
        self.assertEqual(nxp_fields['target.soc']['options'], ['imx8mp', 'imx95'])
        self.assertEqual(nxp_fields['target.soc']['default'], 'imx95')
        self.assertEqual(nxp_fields['target.soc']['section'], 'Target')
        self.assertEqual(nxp_fields['quantization.weights_bitwidth']['options'], [8, 16])
        self.assertEqual(nxp_fields['quantization.act_bitwidth']['options'], [8, 16])
        self.assertNotIn('quantization.float_bitwidth', nxp_fields)
        self.assertIsNone(nxp.config_error({'target': {'soc': 'imx95'}, 'quantization': {'weights_bitwidth': 8, 'act_bitwidth': 8}}))
        self.assertIsNone(nxp.config_error({'target': {'soc': 'imx8mp'}, 'quantization': {'weights_bitwidth': 16, 'act_bitwidth': 16}}))
        self.assertIsNone(nxp.config_error({'quantization': {'weights_bitwidth': 8, 'act_bitwidth': 8}}))
        self.assertIsNotNone(nxp.config_error({'quantization': {'weights_bitwidth': 16, 'act_bitwidth': 16}}))
        self.assertIsNotNone(nxp.config_error({'target': {'soc': 'imx95'}, 'quantization': {'weights_bitwidth': 16, 'act_bitwidth': 16}}))
        self.assertIsNotNone(nxp.config_error({'target': {'soc': 'imx99'}}))
        self.assertIsNotNone(nxp.config_error({'quantization': {'weights_bitwidth': 4, 'act_bitwidth': 8}}))
        self.assertIsNotNone(nxp.config_error({'quantization': {'weights_bitwidth': 8, 'act_bitwidth': 16}}))
        self.assertIn('imx95', nxp.summarize_settings({'target': {'soc': 'imx95'}, 'quantization': {'weights_bitwidth': 8, 'act_bitwidth': 8}}))

        # 3. DeepxAdapter rejects unsupported NPU targets and invalid calibration methods
        deepx = DeepxAdapter()
        self.assertIsNone(deepx.config_error({'target': {'npu': 'DX-M1'}, 'calibration': {'method': 'ema'}}))
        self.assertIsNotNone(deepx.config_error({'target': {'npu': 'DX-H1'}}))
        self.assertIsNotNone(deepx.config_error({'target': {'npu': 'DX-M1'}, 'calibration': {'method': 'kl'}}))

        # 4. ConversionJob blocks invalid config combinations before launching Docker
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inp = helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, 32, 32])
            onnx.save(helper.make_model(helper.make_graph([], 'net', [inp], [inp])), str(root / 'models' / 'm.onnx')) if (root / 'models').mkdir(parents=True, exist_ok=True) or True else None

            class LocalNxp(NxpAdapter):
                @property
                def active_config_path(self):
                    return root / 'config.yaml'

            runner_factory = Mock()
            bad_job = ConversionJob(
                'nxp',
                {
                    'model': {'path': 'models/m.onnx'},
                    'quantization': {'weights_bitwidth': 8, 'act_bitwidth': 16},
                },
            )
            bad_job.start(LocalNxp(), runner_factory)
            self.assertEqual(bad_job.status, 'failed')
            self.assertIn('Select W8/A8 (full INT8) or W16/A16 (FP16)', bad_job.error)
            runner_factory.assert_not_called()

    def test_f07_job_input_snapshot_isolation_and_duplicate_basenames(self):
        import hashlib
        from app.core.calibration_pipeline import deduplicate_image_filename
        from app.core.converter import snapshot_job_inputs

        # 1. Duplicate basename disambiguation across nested subdirectories
        seen: set[str] = set()
        n1, r1 = deduplicate_image_filename('train/0001.png', seen)
        n2, r2 = deduplicate_image_filename('val/0001.png', seen)
        n3, r3 = deduplicate_image_filename('val/0001.png', seen)
        self.assertEqual((n1, r1), ('0001.png', False))
        self.assertEqual((n2, r2), ('val_0001.png', True))
        self.assertEqual((n3, r3), ('0001_2.png', True))

        # 2. Per-job calibration & model_script snapshot remains immutable when shared workspace mutates
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cal_dir = root / 'calibration'
            (cal_dir / 'images').mkdir(parents=True)
            orig_npy_bytes = b'ORIGINAL_CALIB_DATA_NPY_V1'
            orig_alls_bytes = b'normalization1 = normalization([0,0,0], [255,255,255])\n'
            (cal_dir / 'data.npy').write_bytes(orig_npy_bytes)
            (cal_dir / 'images' / 'img1.png').write_bytes(b'PNG1')
            (root / 'model_script.alls').write_bytes(orig_alls_bytes)

            job_dir = root / 'output' / '.jobs' / 'job123'
            job_dir.mkdir(parents=True)
            cfg = {
                'calibration': {'directory': 'calibration/'},
                'inputs': {'calibration': {'mode': 'npy', 'path': 'calibration/data.npy'}},
                'optimize': {'model_script': 'model_script.alls'},
            }
            snap_cfg = snapshot_job_inputs(cfg, root, job_dir)
            self.assertEqual(snap_cfg['calibration']['directory'], 'output/.jobs/job123/calibration')
            self.assertEqual(snap_cfg['inputs']['calibration']['path'], 'output/.jobs/job123/calibration/data.npy')
            self.assertEqual(snap_cfg['optimize']['model_script'], 'output/.jobs/job123/optimize_model_script.alls')

            snap_npy = root / snap_cfg['inputs']['calibration']['path']
            snap_alls = root / snap_cfg['optimize']['model_script']
            hash_npy_before = hashlib.sha256(snap_npy.read_bytes()).hexdigest()
            hash_alls_before = hashlib.sha256(snap_alls.read_bytes()).hexdigest()

            # Simulate another session overwriting/replacing shared calibration and model_script.alls
            (cal_dir / 'data.npy').unlink()
            (cal_dir / 'data.npy').write_bytes(b'MUTATED_BY_OTHER_SESSION')
            (root / 'model_script.alls').unlink()
            (root / 'model_script.alls').write_bytes(b'MUTATED_SCRIPT\n')

            self.assertEqual(hashlib.sha256(snap_npy.read_bytes()).hexdigest(), hash_npy_before)
            self.assertEqual(hashlib.sha256(snap_alls.read_bytes()).hexdigest(), hash_alls_before)
            self.assertEqual(snap_npy.read_bytes(), orig_npy_bytes)
            self.assertEqual(snap_alls.read_bytes(), orig_alls_bytes)

    def test_f11_worker_deadlines_cancellation_monitoring_loss_and_reconciliation(self):
        import time
        from app.core.converter import (
            cancel_active_workspace_run,
            read_active_run_state,
            reconcile_workspace_active_run,
        )
        from vendor_containers.qaihub.cmon.app.convert import _save_cloud_job_metadata, _wait_with_timeout

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_model(root / 'models' / 'test.onnx')

            class LocalQualcomm(QualcommAdapter):
                @property
                def active_config_path(self):
                    return root / 'config.yaml'

            adapter = LocalQualcomm()

            # 1. Monitoring exception after container launch marks job 'unknown', persists .active_run.json,
            # and blocks unsafe retries while the orphan container is still running
            disconnect_runner = Mock()
            disconnect_runner.supports_labels = True
            disconnect_runner.run_container.return_value = 'orphan-cid-1'
            disconnect_runner.stream_logs.side_effect = ConnectionError('Docker socket stream interrupted')
            disconnect_runner.container_status.return_value = ('running', None)

            job_lost = ConversionJob('qualcomm', {'model': {'path': 'models/test.onnx'}})
            job_lost.start(adapter, lambda: disconnect_runner)
            self.assertEqual(job_lost.status, 'unknown')
            self.assertIn('Worker state is unknown', job_lost.error)

            # Verify labels were passed and active run state persisted on disk
            passed_labels = disconnect_runner.run_container.call_args.kwargs['labels']
            self.assertEqual(passed_labels['toedge.managed'], 'true')
            self.assertEqual(passed_labels['toedge.vendor_slug'], 'qualcomm')
            persisted = read_active_run_state(root)
            self.assertIsNotNone(persisted)
            self.assertEqual(persisted['container_id'], 'orphan-cid-1')
            self.assertEqual(persisted['status'], 'unknown')

            # Retrying while orphan container is still 'running' is blocked before launching a second container
            retry_runner = Mock()
            retry_runner.container_status.return_value = ('running', None)
            retry_job = ConversionJob('qualcomm', {'model': {'path': 'models/test.onnx'}})
            retry_job.start(adapter, lambda: retry_runner)
            self.assertEqual(retry_job.status, 'failed')
            self.assertIn('still running', retry_job.error)
            retry_runner.run_container.assert_not_called()

            # Explicit cancellation reaps the orphan container and clears .active_run.json
            reap_runner = Mock()
            cancelled_state = cancel_active_workspace_run(root, runner_factory=lambda: reap_runner)
            self.assertEqual(cancelled_state['status'], 'cancelled')
            reap_runner.stop.assert_called_once_with('orphan-cid-1')
            reap_runner.remove.assert_called_once_with('orphan-cid-1')
            self.assertIsNone(read_active_run_state(root))

            # 2. Startup/pre-run reconciliation automatically cleans up an already-exited container
            exited_job_runner = Mock()
            exited_job_runner.run_container.return_value = 'orphan-exited'
            exited_job_runner.stream_logs.side_effect = ConnectionError('lost stream')
            job_lost_2 = ConversionJob('qualcomm', {'model': {'path': 'models/test.onnx'}})
            job_lost_2.start(adapter, lambda: exited_job_runner)
            self.assertIsNotNone(read_active_run_state(root))

            (root / 'output').mkdir(parents=True, exist_ok=True)
            (root / 'output' / 'model.cpp').write_bytes(b'CPP_RECOVERED')
            (root / 'output' / 'model.bin').write_bytes(b'BIN_RECOVERED')
            reconcile_runner = Mock()
            reconcile_runner.container_status.return_value = ('exited', 0)
            rec_state = reconcile_workspace_active_run(root, runner=reconcile_runner)
            self.assertEqual(rec_state['status'], 'completed')
            reconcile_runner.remove.assert_called_once_with('orphan-exited')
            self.assertIsNone(read_active_run_state(root))

            # 3. Job deadline / timeout stops and removes the container and clears active run state
            slow_runner = Mock()
            slow_runner.container_status.return_value = ('not_found', None)
            slow_runner.run_container.return_value = 'slow-cid'

            def slow_logs(_cid):
                time.sleep(0.08)
                yield b'still working...\n'

            slow_runner.stream_logs.side_effect = slow_logs
            slow_job = ConversionJob('qualcomm', {'model': {'path': 'models/test.onnx'}}, timeout_seconds=0.02)
            slow_job.start(adapter, lambda: slow_runner)
            self.assertEqual(slow_job.status, 'failed')
            self.assertIn('timed out', slow_job.error)
            slow_runner.remove.assert_called_with('slow-cid')
            self.assertIsNone(read_active_run_state(root))

            # 4. In-flight job.cancel() stops and removes the container and marks status 'cancelled'
            cancel_runner = Mock()
            cancel_runner.container_status.return_value = ('not_found', None)
            cancel_runner.run_container.return_value = 'cancel-cid'
            cancel_job = ConversionJob('qualcomm', {'model': {'path': 'models/test.onnx'}})

            def cancel_during_logs(_cid):
                yield b'starting...\n'
                cancel_job.cancel(runner_factory=lambda: cancel_runner)
                yield b'after cancel\n'

            cancel_runner.stream_logs.side_effect = cancel_during_logs
            cancel_job.start(adapter, lambda: cancel_runner)
            self.assertEqual(cancel_job.status, 'cancelled')
            self.assertEqual(cancel_job.error, 'Export cancelled by user.')
            self.assertIsNone(read_active_run_state(root))

            # 5. Qualcomm AI Hub cloud wait passes timeout and saves qaihub_jobs.json metadata
            cloud_job = Mock()
            _wait_with_timeout(cloud_job, 120)
            cloud_job.wait.assert_called_once_with(timeout=120)
            meta_file = _save_cloud_job_metadata(root, {'compile_job_id': 'j_12345', 'device': 'S24'})
            self.assertTrue(meta_file.is_file())
            self.assertIn('j_12345', meta_file.read_text())

    def test_f14_first_run_setup_clean_templates_and_makefile_consistency(self):
        import re
        import subprocess
        import yaml

        repo_root = Path(__file__).resolve().parents[1]

        # 1. All config_templates/*.yaml must have empty model.path (no developer paths)
        templates = sorted((repo_root / 'config_templates').glob('*.yaml'))
        self.assertGreaterEqual(len(templates), 5)
        for tmpl in templates:
            data = yaml.safe_load(tmpl.read_text(encoding='utf-8')) or {}
            self.assertEqual((data.get('model') or {}).get('path', ''), '', f'{tmpl.name} has non-empty model.path')

        # 2. startapp.sh must only start UI by default and not unconditionally build NXP
        startapp_text = (repo_root / 'startapp.sh').read_text(encoding='utf-8')
        self.assertIn('docker compose up -d ui', startapp_text)
        self.assertNotIn('docker compose build nxp', startapp_text)

        # 3. Every `make build-*` command documented in README.md must exist in Makefile,
        #    and Makefile must provide build targets for UI and all 5 vendor backends
        readme_text = (repo_root / 'README.md').read_text(encoding='utf-8')
        makefile_text = (repo_root / 'Makefile').read_text(encoding='utf-8')
        readme_targets = set(re.findall(r'\bmake\s+(build-[a-z0-9_-]+)', readme_text))
        expected_targets = {
            'build-ui',
            'build-nxp',
            'build-qaihub',
            'build-deepx',
            'build-qualcomm',
            'build-hailo',
        } | readme_targets
        for target in expected_targets:
            self.assertRegex(
                makefile_text,
                rf'(?m)^{re.escape(target)}:',
                f'Makefile missing target {target}',
            )

        # 4. .env.example must document QAIRT_ZIP and HAILO_WHL
        env_example = (repo_root / '.env.example').read_text(encoding='utf-8')
        self.assertIn('QAIRT_ZIP=', env_example)
        self.assertIn('HAILO_WHL=', env_example)

        # 5. scripts/setup.sh fails early with actionable remediation when QAIRT_ZIP is missing
        if (repo_root / 'scripts' / 'setup.sh').is_file():
            with tempfile.TemporaryDirectory() as missing_tmp:
                res = subprocess.run(
                    ['bash', str(repo_root / 'scripts' / 'setup.sh'), 'qualcomm'],
                    cwd=repo_root,
                    env={'PATH': '/usr/bin:/bin:/usr/local/bin', 'QAIRT_ZIP': f'{Path(missing_tmp).name}_missing.zip'},
                    capture_output=True,
                    text=True,
                )
                # Either Docker daemon check or missing QAIRT archive fails non-zero
                self.assertNotEqual(res.returncode, 0)

    def test_f12_reproducible_sdk_buildargs_and_run_manifest(self):
        import hashlib
        import json
        import zipfile
        from app.core.converter import build_run_manifest
        from app.core.image_builder import is_supported_sdk_version

        repo_root = Path(__file__).resolve().parents[1]

        # 1. DEEPX Dockerfile must not curl unpinned scripts from mutable 'main' and must pin published dx-com==2.4.1
        from app.core.image_builder import DEFAULT_DX_COM_VERSION
        deepx_df = (repo_root / 'vendor_containers' / 'deepx' / 'Dockerfile').read_text(encoding='utf-8')
        deepx_compose = (repo_root / 'vendor_containers' / 'deepx' / 'compose.yaml').read_text(encoding='utf-8')
        env_example = (repo_root / '.env.example').read_text(encoding='utf-8')
        self.assertNotIn('oneline-install.sh', deepx_df)
        self.assertEqual(DEFAULT_DX_COM_VERSION, '2.4.1')
        self.assertIn('ARG DX_COM_VERSION="2.4.1"', deepx_df)
        self.assertIn('dx-com==${DX_COM_VERSION}', deepx_df)
        self.assertIn('DX_COM_VERSION: ${DX_COM_VERSION:-2.4.1}', deepx_compose)
        self.assertIn('DX_COM_VERSION=2.4.1', env_example)
        self.assertNotIn('2.1.0', deepx_df)
        self.assertTrue(is_supported_sdk_version('deepx', '2.5.0'))
        self.assertTrue(is_supported_sdk_version('deepx', '2.4.1'))
        self.assertTrue(is_supported_sdk_version('deepx', '2.3.0'))
        self.assertFalse(is_supported_sdk_version('deepx', '2.1.0'))

        # 2. ImageBuildJob computes and enforces QAIRT_SHA256 before Docker build
        with tempfile.TemporaryDirectory() as folder:
            ctx = Path(folder)
            (ctx / 'Dockerfile').write_text('FROM ubuntu:24.04\n')
            zpath = ctx / 'v2.45.0.260326.zip'
            with zipfile.ZipFile(zpath, 'w') as zf:
                zf.writestr('sdk/bin/envsetup.sh', 'echo ok\n')
            expected_sha = hashlib.sha256(zpath.read_bytes()).hexdigest()

            client = Mock()
            client.api.build.return_value = [{'stream': 'Successfully built sha\n'}]
            job = ImageBuildJob('qualcomm', ctx, 'qairt-local:2.45', {'QAIRT_ZIP': zpath.name})
            job.start(lambda: client)
            self.assertEqual(job.status, 'completed')
            self.assertEqual(client.api.build.call_args.kwargs['buildargs']['QAIRT_SHA256'], expected_sha)

            # Mismatched expected SHA-256 fails pre-build
            bad_job = ImageBuildJob(
                'qualcomm',
                ctx,
                'qairt-local:2.45',
                {'QAIRT_ZIP': zpath.name, 'QAIRT_SHA256': '0' * 64},
            )
            bad_job.start(lambda: client)
            self.assertEqual(bad_job.status, 'failed')
            self.assertIn('SHA-256 mismatch', bad_job.error)

            # 3. Supported vs experimental SDK version detection
            self.assertTrue(is_supported_sdk_version('qualcomm', '2.45'))
            self.assertTrue(is_supported_sdk_version('hailo', '5.3.0'))
            self.assertFalse(is_supported_sdk_version('qualcomm', '9.99.0'))

            # 4. Run provenance manifest captures input hashes, image metadata, and effective config
            model_file = ctx / 'models' / 'net.onnx'
            write_model(model_file)
            cal_dir = ctx / 'calibration'
            cal_dir.mkdir(parents=True)
            (cal_dir / '00000.npy').write_bytes(b'CALIB')
            manifest = build_run_manifest(
                run_id='run_f12',
                vendor_slug='qualcomm',
                status='completed',
                effective_config={'model': {'path': 'models/net.onnx'}, 'calibration': {'directory': 'calibration/'}},
                model_file=model_file,
                root=ctx,
                image_provenance={'image': 'qairt-local:2.45', 'image_id': 'sha256:abc', 'sdk_version': '2.45'},
                artifact_name='model (.cpp + .bin)',
                artifact_paths=[str(ctx / 'output' / 'model.cpp')],
                latency_ms=4.2,
                fps=238.1,
            )
            self.assertEqual(manifest['docker']['image_id'], 'sha256:abc')
            self.assertEqual(manifest['inputs']['model_sha256'], hashlib.sha256(model_file.read_bytes()).hexdigest())
            self.assertIsNotNone(manifest['inputs']['calibration_sha256'])
            self.assertEqual(manifest['outputs']['fps'], 238.1)
            serialized = json.dumps(manifest)
            self.assertIn('run_f12', serialized)

    def test_f13_dockerfile_pip_floors_and_security_audit_tooling(self):
        from scripts.security_audit import DOCKERFILES_TO_CHECK, MIN_PIP_FLOOR, run_audit

        ok, report = run_audit(online=False)
        self.assertTrue(ok, f"Dockerfile or requirements security audit failed: {report}")
        self.assertEqual(report['min_pip_floor'], MIN_PIP_FLOOR)
        self.assertEqual(len(report['checked_dockerfiles']), len(DOCKERFILES_TO_CHECK))
        self.assertEqual(report['dockerfile_errors'], [])
        self.assertEqual(len(report['pinned_requirements']), 9)
        self.assertTrue((Path(__file__).resolve().parents[1] / 'SECURITY_AUDIT.md').is_file())

    def test_f15_documentation_matrix_and_reference_example_generator(self):
        from app.core.calibration_pipeline import generate_calibration_dataset
        from app.core.model_inputs import inspect_inputs
        from scripts.generate_reference_example import generate_reference_bundle

        repo_root = Path(__file__).resolve().parents[1]
        readme = (repo_root / 'README.md').read_text(encoding='utf-8')

        # 1. Verify README contains supported backends table, sample model section, and dynamic-batch documentation
        self.assertIn('## Supported Backends', readme)
        self.assertIn('## Try with a Sample Model', readme)
        self.assertIn('scripts/generate_reference_example.py', readme)

        # 2. Verify synthetic reference generator creates a valid 4D RGB ONNX model and calibration dataset
        with tempfile.TemporaryDirectory() as tmp:
            bundle = generate_reference_bundle(Path(tmp) / 'ref')
            self.assertTrue(bundle['model'].is_file())
            self.assertTrue(bundle['alls'].is_file())
            self.assertTrue(bundle['schema'].is_file())

            inputs = inspect_inputs(bundle['model'])
            self.assertEqual(inputs, [{'name': 'images', 'shape': [1, 3, 32, 32], 'dtype': 'float32'}])

            out_cal = Path(tmp) / 'cal_out'
            processed = generate_calibration_dataset(
                images_dir=bundle['calibration_dir'],
                output_dir=out_cal,
                target_h=32,
                target_w=32,
                dtype='float32',
                layout='NCHW',
            )
            self.assertEqual(processed, 4)
            self.assertTrue((out_cal / '00000.npy').is_file())

    def test_f16_third_party_notices_and_release_bundle_boundaries(self):
        from scripts.security_audit import parse_pinned_requirements, verify_release_boundaries

        repo_root = Path(__file__).resolve().parents[1]
        notices_file = repo_root / 'THIRD_PARTY_NOTICES.md'
        self.assertTrue(notices_file.is_file())
        notices_text = notices_file.read_text(encoding='utf-8')

        # 1. All 6 direct pinned dependencies and all 5 vendor SDK boundaries are documented
        for pkg, ver in parse_pinned_requirements(repo_root / 'requirements.txt'):
            self.assertIn(pkg, notices_text)
            self.assertIn(ver, notices_text)
        for vendor_term in ('Qualcomm QAIRT', 'Qualcomm AI Hub', 'Hailo Dataflow Compiler', 'DEEPX', 'NXP'):
            self.assertIn(vendor_term, notices_text)

        # 2. Verify tracked files and .gitignore exclude proprietary SDK archives, models, tensors, and credentials
        boundary_errors = verify_release_boundaries(repo_root)
        self.assertEqual(boundary_errors, [])
        gitignore = (repo_root / '.gitignore').read_text(encoding='utf-8')
        for pattern in ('*.whl', '*.zip', '*.onnx', '*.npy', '*.hef', '*.dxnn', '.env'):
            self.assertIn(pattern, gitignore)

    def test_f17_qaihub_credential_verification_redaction_and_volume_alignment(self):
        import yaml
        from app.core.image_builder import redact_secret

        repo_root = Path(__file__).resolve().parents[1]
        qai_compose = yaml.safe_load((repo_root / 'vendor_containers' / 'qaihub' / 'compose.yaml').read_text(encoding='utf-8'))
        vol_spec = (qai_compose.get('volumes') or {}).get(QAIHUB_TOKEN_VOLUME) or {}
        self.assertEqual(vol_spec.get('name'), QAIHUB_TOKEN_VOLUME)

        # Verify configure_qaihub_token script checks returncode, verifies client.ini api_token update, and compiles cleanly with ast.parse
        import ast
        fake_client = Mock()
        configure_qaihub_token('super-secret-token-123', client_factory=lambda: fake_client)
        cmd_script = fake_client.containers.run.call_args.kwargs['command'][-1]
        self.assertIn("python - <<'PY'", cmd_script)
        self.assertIn('res.returncode != 0', cmd_script)
        self.assertIn('actual != tok', cmd_script)
        self.assertNotIn('if not ini.is_file()', cmd_script)
        py_body = cmd_script.split("python - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
        ast.parse(py_body)

        # Verify any raised exception redacts the raw API token
        failing_client = Mock()
        failing_client.containers.run.side_effect = RuntimeError('Failed to configure token super-secret-token-123 in container')
        with self.assertRaises(RuntimeError) as ctx:
            configure_qaihub_token('super-secret-token-123', client_factory=lambda: failing_client)
        self.assertNotIn('super-secret-token-123', str(ctx.exception))
        self.assertIn('***REDACTED***', str(ctx.exception))
        self.assertEqual(redact_secret('tok=abc', 'abc'), 'tok=***REDACTED***')

    def test_f18_config_schema_validation_and_session_conflict_handling(self):
        from app.core.config import (
            ConfigConflictError,
            get_nested,
            load_config,
            save_config,
            set_nested,
        )

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / 'config.yaml'

            # 1. Scalar or list YAML top-level or invalid section types fail clearly
            for bad_yaml in ('"just a string"\n', '- item1\n- item2\n', 'model: "not_a_dict"\n', 'quantization:\n  weights_bitwidth: -8\n'):
                cfg_path.write_text(bad_yaml, encoding='utf-8')
                with self.assertRaises(ValueError):
                    load_config(str(cfg_path))

            # 2. set_nested safely replaces non-dict intermediates instead of raising TypeError/AttributeError
            broken = {'model': 'scalar_value'}
            set_nested(broken, 'model.path', 'models/net.onnx')
            self.assertEqual(get_nested(broken, 'model.path'), 'models/net.onnx')

            # 3. Revision check detects stale full-config overwrite or merges field-level autosaves
            mtime_1 = save_config({'model': {'path': 'a.onnx'}, 'output': {'name': 'first'}}, str(cfg_path))
            # Simulate Session B updating output.name on disk
            mtime_2 = save_config({'model': {'path': 'a.onnx'}, 'output': {'name': 'second'}}, str(cfg_path))
            self.assertNotEqual(mtime_1, mtime_2)

            # Full save with stale expected_mtime_ns and no merge_key raises ConfigConflictError
            with self.assertRaises(ConfigConflictError):
                save_config(
                    {'model': {'path': 'stale.onnx'}, 'output': {'name': 'first'}},
                    str(cfg_path),
                    expected_mtime_ns=mtime_1,
                )

            # Field-level autosave with merge_key merges onto latest on-disk state without clobbering output.name
            session_a_cfg = {'model': {'path': 'b.onnx'}, 'output': {'name': 'first'}}
            save_config(session_a_cfg, str(cfg_path), expected_mtime_ns=mtime_1, merge_key='model.path')
            reloaded = load_config(str(cfg_path))
            self.assertEqual(reloaded['model']['path'], 'b.onnx')
            self.assertEqual(reloaded['output']['name'], 'second')

        dx_cfg = build_dxcom_config(
            input_name='images',
            input_shape=[1, 3, 640, 640],
            height=640,
            width=640,
            dataset_dir=Path('/workspace/cmon/calibration/images'),
            calibration_method='ema',
            calibration_num=32,
        )
        self.assertEqual(dx_cfg['inputs']['images'], [1, 3, 640, 640])
        self.assertEqual(dx_cfg['calibration_method'], 'ema')
        self.assertEqual(dx_cfg['calibration_num'], 32)
        self.assertEqual(dx_cfg['default_loader']['dataset_path'], '/workspace/cmon/calibration/images')

    def test_remove_vendor_images_single_and_all(self):
        # Single version removal
        fake_client = Mock()
        removed_one = remove_vendor_images('qairt-local', version='v2.50.0', client_factory=lambda: fake_client)
        self.assertEqual(removed_one, ['qairt-local:v2.50.0'])
        fake_client.images.remove.assert_called_once_with(image='qairt-local:v2.50.0', force=True)

        # Remove all versions for a vendor repository
        fake_client_all = Mock()
        fake_client_all.images.list.return_value = [
            Mock(tags=['qairt-local:v2.50.0', 'other:1.0']),
            Mock(tags=['qairt-local:2.45']),
        ]
        removed_all = remove_vendor_images('qairt-local:2.45', version=None, client_factory=lambda: fake_client_all)
        self.assertEqual(removed_all, ['qairt-local:v2.50.0', 'qairt-local:2.45'])
        self.assertEqual(fake_client_all.images.remove.call_count, 2)

    def test_f01_loopback_default_and_non_loopback_auth_guard(self):
        import base64
        from app.main import (
            is_loopback_address,
            is_request_authorized,
            resolve_runtime_bind_config,
        )

        # 1. Default native bind is strictly 127.0.0.1:8080
        host, port, bind_addr = resolve_runtime_bind_config({}, in_docker=False)
        self.assertEqual((host, port, bind_addr), ('127.0.0.1', 8080, '127.0.0.1'))
        self.assertTrue(is_loopback_address(bind_addr))

        # 2. Default container bind requires TOEDGE_BIND_ADDRESS to be loopback (127.0.0.1)
        chost, cport, cbind = resolve_runtime_bind_config({}, in_docker=True)
        self.assertEqual((chost, cport, cbind), ('0.0.0.0', 8080, '127.0.0.1'))

        # 3. Exposing on 0.0.0.0 without TOEDGE_AUTH_TOKEN is rejected at startup
        with self.assertRaises(RuntimeError):
            resolve_runtime_bind_config({'TOEDGE_BIND_ADDRESS': '0.0.0.0'}, in_docker=True)
        with self.assertRaises(RuntimeError):
            resolve_runtime_bind_config({'TOEDGE_HOST': '0.0.0.0'}, in_docker=False)

        # 4. Exposing on 0.0.0.0 succeeds when TOEDGE_AUTH_TOKEN is explicitly configured
        rhost, rport, rbind = resolve_runtime_bind_config(
            {'TOEDGE_BIND_ADDRESS': '0.0.0.0', 'TOEDGE_AUTH_TOKEN': 's3cr3t-token'},
            in_docker=True,
        )
        self.assertEqual((rhost, rport, rbind), ('0.0.0.0', 8080, '0.0.0.0'))

        # 5. Request authorization checks Bearer and Basic auth headers
        self.assertFalse(is_request_authorized({}, 's3cr3t-token'))
        self.assertFalse(is_request_authorized({'Authorization': 'Bearer wrong'}, 's3cr3t-token'))
        self.assertTrue(is_request_authorized({'Authorization': 'Bearer s3cr3t-token'}, 's3cr3t-token'))
        basic_creds = base64.b64encode(b'admin:s3cr3t-token').decode('ascii')
        self.assertTrue(is_request_authorized({'Authorization': f'Basic {basic_creds}'}, 's3cr3t-token'))

    def test_f19_adapter_capability_metadata_and_registry_consolidation(self):
        from app.vendors import build_vendor_registry, get_vendor_adapter, get_vendor_adapters

        registry = build_vendor_registry()
        adapters = get_vendor_adapters()
        self.assertEqual(set(registry.keys()), {'qualcomm', 'qaihub', 'hailo', 'nxp', 'deepx', 'axelera'})
        self.assertEqual(set(adapters.keys()), {'qualcomm', 'qaihub', 'hailo', 'nxp', 'deepx', 'axelera'})

        for slug, entry in registry.items():
            adapter = adapters[slug]
            self.assertEqual(entry['name'], adapter.card_title)
            self.assertEqual(entry['desc'], adapter.description)
            self.assertEqual(entry['icon'], adapter.icon)
            self.assertEqual(entry['enabled'], adapter.enabled)
            self.assertIs(get_vendor_adapter(slug.upper()).__class__, adapter.__class__)

        # Verify each adapter's summarize_settings and artifact discovery delegation match history_db
        sample_configs = {
            'qualcomm': {'quantization': {'weights_bitwidth': 8, 'act_bitwidth': 8, 'float_bitwidth': 16}},
            'qaihub': {'target': {'device': 'Samsung Galaxy S24 (Family)', 'runtime': 'qnn_dlc'}},
            'hailo': {'hardware': {'hw_arch': 'hailo10h'}, 'optimize': {'flavor': {'optimization_level': 2, 'compression_level': 1}}},
            'nxp': {'quantization': {'weights_bitwidth': 8, 'act_bitwidth': 8}},
            'deepx': {'target': {'npu': 'DX-M1'}, 'calibration': {'method': 'ema'}},
            'axelera': {'target': {'aipu_cores_used': 2, 'resources_used': 0.5}},
        }
        for slug, cfg in sample_configs.items():
            adapter = get_vendor_adapter(slug)
            self.assertEqual(summarize_settings(slug, cfg), adapter.summarize_settings(cfg))

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / 'output'
            out_dir.mkdir(parents=True, exist_ok=True)
            for slug, expected_ext in (
                ('qualcomm', '.cpp'),
                ('hailo', '.hef'),
                ('nxp', '.tflite'),
                ('deepx', '.dxnn'),
                ('axelera', '.axm'),
            ):
                adapter = get_vendor_adapter(slug)
                primary, _ = adapter.artifact_candidates(out_dir, 'net', {})
                self.assertTrue(any(p.name == f'net{expected_ext}' for p in primary))
                self.assertEqual(adapter.format_artifact_name('net', []), f'net{expected_ext}')

    def test_f20_calibration_cache_offloop_and_scoped_io_bounds(self):
        import ast
        from app.core.calibration_pipeline import (
            CALIBRATION_SPEC_FILENAME,
            _has_cached_calibration_outputs,
            compute_calibration_spec_hash,
        )

        # 1. Verify calibration spec hash and cache hit check work deterministically
        with tempfile.TemporaryDirectory() as tmp:
            cal_dir = Path(tmp) / 'calibration'
            images_dir = cal_dir / 'images'
            images_dir.mkdir(parents=True)
            img1 = images_dir / '001.png'
            img1.write_bytes(b'fake-image-bytes')

            spec_hash_1 = compute_calibration_spec_hash(
                [img1], target_h=640, target_w=640, dtype='float32',
                fmt='individual_nchw_float', max_samples=100, seed=42, layout='NCHW',
            )
            spec_hash_2 = compute_calibration_spec_hash(
                [img1], target_h=320, target_w=320, dtype='float32',
                fmt='individual_nchw_float', max_samples=100, seed=42, layout='NCHW',
            )
            self.assertNotEqual(spec_hash_1, spec_hash_2)
            self.assertFalse(_has_cached_calibration_outputs(cal_dir, spec_hash_1, 1, 'individual_nchw_float'))

            (cal_dir / '00000.npy').write_bytes(b'npy-bytes')
            (cal_dir / CALIBRATION_SPEC_FILENAME).write_text(
                json.dumps({'spec_hash': spec_hash_1, 'sample_count': 1}),
                encoding='utf-8',
            )
            self.assertTrue(_has_cached_calibration_outputs(cal_dir, spec_hash_1, 1, 'individual_nchw_float'))
            self.assertFalse(_has_cached_calibration_outputs(cal_dir, spec_hash_2, 1, 'individual_nchw_float'))

        # 2. The history download helper lives in app/api/downloads.py.
        downloads_src = (Path(__file__).resolve().parent.parent / 'app' / 'api' / 'downloads.py').read_text(encoding='utf-8')
        self.assertIn('SpooledTemporaryFile', downloads_src)
        self.assertIn('StreamingResponse', downloads_src)

        # 3. Verify ConversionJob cleanup only normalizes scoped run/job/artifact paths, not models/ or calibration/
        conv_src = (Path(__file__).resolve().parent.parent / 'app' / 'core' / 'converter.py').read_text(encoding='utf-8')
        self.assertNotIn("for sub in ('output', 'models', 'calibration')", conv_src)

    def test_f21_onnx_profiler_status_warnings_and_install_path(self):
        from app.core.onnx_profiler import onnx_context_dir, onnx_docker_image, run_onnx_profiler

        self.assertTrue((onnx_context_dir() / 'Dockerfile').is_file())
        self.assertEqual(onnx_docker_image(), 'onnx-local:1.0')

        # Makefile exposes build-onnx
        makefile_text = (Path(__file__).resolve().parent.parent / 'Makefile').read_text(encoding='utf-8')
        self.assertIn('build-onnx:', makefile_text)

        # uploads.py surfaces simplify_warning when simplification is skipped
        uploads_src = (Path(__file__).resolve().parent.parent / 'app' / 'services' / 'uploads.py').read_text(encoding='utf-8')
        self.assertIn('simplify_warning', uploads_src)

        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)
            models_dir = cmon / 'models' / 'run1'
            models_dir.mkdir(parents=True)
            model_path = models_dir / 'net.onnx'
            write_model(model_path, [tensor_input('images', [1, 3, 16, 16])])

            class MissingContainerRunner:
                def run_container(self, *args, **kwargs):
                    raise RuntimeError("Vendor Docker image 'onnx-local:1.0' is not installed.")
                def close(self):
                    pass

            res = run_onnx_profiler(cmon, 'models/run1/net.onnx', simplify=True, runner_factory=MissingContainerRunner)
            self.assertTrue(res['ok'])
            self.assertEqual(res['source'], 'local_fallback')
            self.assertIsNotNone(res['warning'])
            self.assertTrue(
                'onnx-local:1.0' in res['warning'] or 'simplification skipped' in res['warning']
            )

    def test_f22_performance_metric_provenance_and_distinct_latency_fps(self):
        from app.core.converter import extract_performance_details
        from app.core.history_db import format_performance_summary, get_conversion, record_conversion
        from vendor_containers.hailo.cmon.app.converter import extract_hailo_profile_metrics

        # 1. Hailo metric parser honors explicit units and never fabricates missing latency as 1000/fps
        lat_only, fps_missing = extract_hailo_profile_metrics({'performance': {'latency_us': 2500.0}})
        self.assertAlmostEqual(lat_only, 2.5)
        self.assertIsNone(fps_missing)

        lat_missing, fps_only = extract_hailo_profile_metrics({'summary': {'hw_fps': 185.0}})
        self.assertIsNone(lat_missing)
        self.assertAlmostEqual(fps_only, 185.0)

        # 2. Worker log parser preserves provenance (estimated vs measured, device, runtime) and missing fields
        hailo_perf = extract_performance_details([
            'HAILO_METRICS: latency_ms=na fps=210.5000 source=estimated device=hailo10h runtime=hailo_dfc\n'
        ])
        self.assertIsNone(hailo_perf['latency_ms'])
        self.assertAlmostEqual(hailo_perf['fps'], 210.5)
        self.assertEqual(hailo_perf['metric_source'], 'estimated')
        self.assertEqual(hailo_perf['metric_meta']['device'], 'hailo10h')

        qai_perf = extract_performance_details([
            'QAIHUB_METRICS: latency_ms=4.2000 fps=238.0952 source=measured device=Samsung_Galaxy_S24 runtime=qnn_dlc\n'
        ])
        self.assertAlmostEqual(qai_perf['latency_ms'], 4.2)
        self.assertEqual(qai_perf['metric_source'], 'measured')
        self.assertEqual(qai_perf['metric_meta']['device'], 'Samsung Galaxy S24')

        # 3. History DB schema persists and formats metric_source and metric_meta
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / 'history.db'
            rec = record_conversion(
                run_id='perf_run_1',
                vendor_slug='hailo',
                vendor_name='Hailo',
                original_model_name='yolo.onnx',
                io_details='in: x [1,3,640,640] float32',
                settings_summary='hailo10h',
                status='completed',
                fps=210.5,
                latency_ms=None,
                metric_source='estimated',
                metric_meta={'device': 'hailo10h', 'runtime': 'hailo_dfc'},
                db_path=db_file,
            )
            fetched = get_conversion('perf_run_1', db_path=db_file)
            self.assertEqual(fetched['metric_source'], 'estimated')
            self.assertIsNone(fetched['latency_ms'])
            self.assertAlmostEqual(fetched['fps'], 210.5)
            summary_str = format_performance_summary(
                fetched['fps'], fetched['latency_ms'], fetched['metric_source'], fetched['metric_meta']
            )
            self.assertIn('Compiler estimate:', summary_str)
            self.assertIn('210.5 FPS', summary_str)
            self.assertIn('hailo10h', summary_str)

    def test_f23_reference_aware_model_and_job_retention(self):
        import os as _os
        from app.core.converter import _prune_old_subdirs, collect_protected_workspace_subdirs
        from app.core.history_db import record_conversion

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_dir = root / 'models'
            jobs_dir = root / 'output' / '.jobs'
            models_dir.mkdir(parents=True)
            jobs_dir.mkdir(parents=True)
            db_path = root / 'history.db'

            # Create 8 model directories and 8 job directories with increasing mtimes
            model_subdirs = []
            job_subdirs = []
            for idx in range(8):
                mdir = models_dir / f'm_{idx}'
                mdir.mkdir()
                mfile = mdir / f'model_{idx}.onnx'
                mfile.write_bytes(b'onnx')
                jdir = jobs_dir / f'run_{idx}'
                jdir.mkdir()
                (jdir / 'run_manifest.json').write_text(
                    json.dumps({'inputs': {'model_path': f'models/m_{idx}/model_{idx}.onnx'}}),
                    encoding='utf-8',
                )
                ts = 1_700_000_000 + idx * 10
                _os.utime(mdir, (ts, ts))
                _os.utime(jdir, (ts, ts))
                model_subdirs.append(mdir)
                job_subdirs.append(jdir)

            # Oldest run_0 is recorded in history DB, and m_1 is referenced in active config.yaml
            record_conversion(
                run_id='run_0',
                vendor_slug='qualcomm',
                vendor_name='Qualcomm',
                original_model_name='model_0.onnx',
                io_details='in: x [1,3,64,64] float32',
                settings_summary='W8/A8',
                status='completed',
                db_path=db_path,
            )
            save_config({'model': {'path': 'models/m_1/model_1.onnx'}}, str(root / 'config.yaml'))

            prot_jobs, prot_models, _ = collect_protected_workspace_subdirs(
                root,
                current_job_dir=job_subdirs[-1],
                current_model_dir=model_subdirs[-1],
                db_path=db_path,
            )
            self.assertIn(job_subdirs[0].resolve(), prot_jobs)
            self.assertIn(model_subdirs[0].resolve(), prot_models)
            self.assertIn(model_subdirs[1].resolve(), prot_models)

            # Prune keeping only 2 unreferenced subdirs
            _prune_old_subdirs(jobs_dir, keep=2, protected=prot_jobs)
            _prune_old_subdirs(models_dir, keep=2, protected=prot_models)

            # History-referenced run_0 / m_0 and active-config m_1 must survive alongside newest subdirs
            self.assertTrue(job_subdirs[0].is_dir())
            self.assertTrue(model_subdirs[0].is_dir())
            self.assertTrue(model_subdirs[1].is_dir())
            self.assertTrue(model_subdirs[-1].is_dir())
            # Unreferenced older directory m_2 was pruned
            self.assertFalse(model_subdirs[2].exists())

    def test_f24_upload_limits_safe_staging_and_archive_validation(self):
        import zipfile
        from app.core.upload_limits import (
            validate_saved_file_size,
            validate_zip_or_wheel_archive,
        )

        # 1. Root compose.yaml defines a UI memory limit
        compose_src = (Path(__file__).resolve().parent.parent / 'compose.yaml').read_text(encoding='utf-8')
        self.assertIn('mem_limit: ${UI_MEM_LIMIT:-4g}', compose_src)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 2. File size enforcement rejects empty or oversized files
            empty_file = root / 'empty.onnx'
            empty_file.write_bytes(b'')
            with self.assertRaises(ValueError):
                validate_saved_file_size(empty_file, max_bytes=1024, label='ONNX')

            oversized = root / 'big.onnx'
            oversized.write_bytes(b'x' * 2048)
            with self.assertRaises(ValueError):
                validate_saved_file_size(oversized, max_bytes=1024, label='ONNX')

            # 3. Corrupt archive or path-traversal zip entries are rejected
            corrupt_zip = root / 'bad.zip'
            corrupt_zip.write_bytes(b'not-a-zip')
            with self.assertRaises(ValueError):
                validate_zip_or_wheel_archive(corrupt_zip, kind='zip')

            traversal_zip = root / 'traversal.zip'
            with zipfile.ZipFile(traversal_zip, 'w') as zf:
                zf.writestr('../escape.txt', 'evil')
            with self.assertRaises(ValueError):
                validate_zip_or_wheel_archive(traversal_zip, kind='zip')

            # 4. Wheel validation requires *.dist-info/WHEEL or METADATA
            bad_whl = root / 'fake.whl'
            with zipfile.ZipFile(bad_whl, 'w') as zf:
                zf.writestr('hailo/module.py', 'x = 1')
            with self.assertRaises(ValueError):
                validate_zip_or_wheel_archive(bad_whl, kind='whl')

            good_whl = root / 'hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl'
            with zipfile.ZipFile(good_whl, 'w') as zf:
                zf.writestr('hailo_dataflow_compiler-5.3.0.dist-info/WHEEL', 'Wheel-Version: 1.0\n')
                zf.writestr('hailo_dataflow_compiler-5.3.0.dist-info/METADATA', 'Name: hailo_dataflow_compiler\n')
            validate_zip_or_wheel_archive(good_whl, kind='whl')

    def test_f25_docker_image_reference_parsing_exact_tag_and_lock_coordination(self):
        import docker as _docker
        from app.core.converter import get_export_lock
        from app.core.docker_runner import (
            check_vendor_image,
            format_image_reference,
            parse_image_reference,
            parse_image_repo_and_version,
            remove_vendor_images,
        )
        from app.core.image_builder import get_build_lock

        # 1. Registry host:port, tag, and digest parsing
        self.assertEqual(
            parse_image_repo_and_version('localhost:5000/qairt-local:2.45'),
            ('localhost:5000/qairt-local', '2.45'),
        )
        self.assertEqual(
            parse_image_repo_and_version('localhost:5000/qairt-local'),
            ('localhost:5000/qairt-local', 'latest'),
        )
        parsed_digest = parse_image_reference('registry.local:5000/nxp-local@sha256:abcdef123456')
        self.assertEqual(parsed_digest['repo'], 'registry.local:5000/nxp-local')
        self.assertIsNone(parsed_digest['tag'])
        self.assertEqual(parsed_digest['digest'], 'sha256:abcdef123456')
        self.assertEqual(
            format_image_reference('localhost:5000/qairt-local', 'v2.50.0'),
            'localhost:5000/qairt-local:v2.50.0',
        )

        # 2. Exact-tag check vs allow_any_repo_tag
        fake_client = Mock()
        fake_client.images.get.side_effect = _docker.errors.ImageNotFound('missing exact tag')
        fake_client.images.list.return_value = [Mock(tags=['qairt-local:v2.50.0'])]

        # Exact tag check for 2.45 fails when only v2.50.0 is installed
        self.assertIsNotNone(
            check_vendor_image('qairt-local:2.45', client_factory=lambda: fake_client)
        )
        # Landing grid allow_any_repo_tag=True succeeds when another version exists
        self.assertIsNone(
            check_vendor_image('qairt-local:2.45', client_factory=lambda: fake_client, allow_any_repo_tag=True)
        )

        # 3. Image removal coordinates with active export and build locks
        exp_lock = get_export_lock('qualcomm')
        self.assertTrue(exp_lock.acquire(blocking=False))
        try:
            with self.assertRaises(RuntimeError):
                remove_vendor_images('qairt-local:2.45', vendor_slug='qualcomm', client_factory=lambda: fake_client)
        finally:
            exp_lock.release()

        bld_lock = get_build_lock('qualcomm')
        self.assertTrue(bld_lock.acquire(blocking=False))
        try:
            with self.assertRaises(RuntimeError):
                remove_vendor_images('qairt-local:2.45', vendor_slug='qualcomm', client_factory=lambda: fake_client)
        finally:
            bld_lock.release()

    def test_f26_release_versioning_and_support_documentation(self):
        import app as toedge_app

        repo_root = Path(__file__).resolve().parent.parent
        version_file = repo_root / 'VERSION'
        self.assertTrue(version_file.is_file())
        ver_str = version_file.read_text(encoding='utf-8').strip()
        self.assertRegex(ver_str, r'^\d+\.\d+\.\d+$')
        self.assertEqual(toedge_app.__version__, ver_str)

        for doc_name, required_phrases in (
            ('SECURITY.md', ('127.0.0.1', 'TOEDGE_AUTH_TOKEN', 'Reporting a Vulnerability')),
            ('CONTRIBUTING.md', ('Safe Issue & Bug Reporting Guidelines', 'Maintainer Release Checklist', 'generate_reference_example.py')),
            ('CHANGELOG.md', (f'[{ver_str}]', 'Semantic Versioning')),
        ):
            doc_path = repo_root / doc_name
            self.assertTrue(doc_path.is_file(), f'Missing {doc_name}')
            content = doc_path.read_text(encoding='utf-8')
            for phrase in required_phrases:
                self.assertIn(phrase, content, f'Missing {phrase!r} in {doc_name}')

    def test_f27_publication_hygiene_scanner_and_history_review_guidance(self):
        from scripts.publication_audit import (
            REPO_ROOT,
            is_forbidden_tracked_path,
            list_git_tracked_files,
            scan_directory_tree,
        )

        # 1. Current tracked working tree passes publication hygiene scan
        tracked = list_git_tracked_files(REPO_ROOT)
        self.assertEqual(scan_directory_tree(REPO_ROOT, tracked), [])

        # 2. Synthetic fixture catches personal host paths, tracked archives, active configs, and tokens
        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp)
            synthetic_user_path = '/' + 'Users' + '/alice_smith/private_project/model.onnx'
            (fake_repo / 'README.md').write_text(
                f'Example path: {synthetic_user_path}\n',
                encoding='utf-8',
            )
            synthetic_tok = 'qaihub_live_' + 'secret_1234567890'
            (fake_repo / 'config.py').write_text(
                f'API_TOKEN = "{synthetic_tok}"\n',
                encoding='utf-8',
            )
            (fake_repo / 'sdk.zip').write_bytes(b'PK\x03\x04')

            violations = scan_directory_tree(
                fake_repo,
                ['README.md', 'config.py', 'sdk.zip', 'vendor_containers/hailo/cmon/config.yaml'],
            )
            self.assertEqual(len(violations), 4)
            self.assertIsNotNone(is_forbidden_tracked_path('vendor_containers/qualcomm/cmon/config.yaml'))
            self.assertIsNotNone(is_forbidden_tracked_path('hailo_dfc.whl'))
            self.assertIsNone(is_forbidden_tracked_path('config_templates/qualcomm.yaml'))

    def test_f28_preserve_restrictive_permissions_during_ownership_repair(self):
        from app.core.docker_runner import normalize_workspace_ownership

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            private_dir = root / 'private_run'
            private_dir.mkdir(mode=0o700)
            private_dir.chmod(0o700)

            private_file = private_dir / 'secret_model.onnx'
            private_file.write_bytes(b'private-weights')
            private_file.chmod(0o600)

            readonly_owner_file = private_dir / 'container_out.bin'
            readonly_owner_file.write_bytes(b'artifact')
            readonly_owner_file.chmod(0o400)

            normalize_workspace_ownership(private_dir, reference_path=root)

            # 0600 file and 0700 directory must not be widened to group/other readable
            self.assertEqual(private_file.stat().st_mode & 0o777, 0o600)
            self.assertEqual(private_dir.stat().st_mode & 0o777, 0o700)
            # Owner read/write bits are ensured (0400 -> 0600) without granting group/other read
            self.assertEqual(readonly_owner_file.stat().st_mode & 0o777, 0o600)

    def test_f04_f05_f06_scoped_cancellation_restart_finalization_and_primary_artifact_contract(self):
        from app.core.converter import (
            _ACTIVE_JOBS,
            _VENDOR_LOCKS_GUARD,
            cancel_active_workspace_run,
            read_active_run_state,
            reconcile_workspace_active_run,
            write_active_run_state,
        )
        from app.core.history_db import discover_artifacts, get_conversion

        # 1. F06: Companion-only files (.parsed.har or dx_config.json) or partial QAIRT pair (.cpp without .bin)
        # must NOT satisfy artifact discovery
        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)
            out_dir = cmon / 'output'
            out_dir.mkdir(parents=True)

            # Hailo with only .parsed.har (no .hef) -> empty paths
            (out_dir / 'net.parsed.har').write_bytes(b'HAR_ONLY')
            _, hailo_paths = discover_artifacts('hailo', cmon, {'output': {'directory': 'output', 'name': 'net'}})
            self.assertEqual(hailo_paths, [])

            # DEEPX with only dx_config.json (no .dxnn) -> empty paths
            (out_dir / 'dx_config.json').write_text('{"inputs": {}}', encoding='utf-8')
            _, deepx_paths = discover_artifacts('deepx', cmon, {'output': {'directory': 'output', 'name': 'net'}})
            self.assertEqual(deepx_paths, [])

            # Qualcomm with only .cpp (missing .bin) -> empty paths; adding .bin succeeds
            (out_dir / 'net.cpp').write_text('// cpp', encoding='utf-8')
            _, q_partial = discover_artifacts('qualcomm', cmon, {'output': {'directory': 'output', 'name': 'net'}})
            self.assertEqual(q_partial, [])
            (out_dir / 'net.bin').write_bytes(b'BIN_WEIGHTS')
            q_name, q_full = discover_artifacts('qualcomm', cmon, {'output': {'directory': 'output', 'name': 'net'}})
            self.assertEqual(q_name, 'net (.cpp + .bin)')
            self.assertEqual(len(q_full), 2)

            # ConversionJob with HailoAdapter fails when only companion .parsed.har exists (no .hef)
            write_model(cmon / 'models' / 'h.onnx', [tensor_input('images', [1, 3, 16, 16])])

            class LocalHailo(HailoAdapter):
                @property
                def active_config_path(self):
                    return cmon / 'config.yaml'

            har_only_runner = Mock()
            har_only_runner.container_status.return_value = ('not_found', None)
            har_only_runner.run_container.return_value = 'hailo-cid'
            har_only_runner.stream_logs.return_value = [b'parsed only\n']
            har_only_runner.wait.return_value = 0

            har_only_job = ConversionJob(
                'hailo',
                {
                    'model': {'path': 'models/h.onnx'},
                    'hardware': {'hw_arch': 'hailo10h'},
                    'output': {'directory': 'output', 'name': 'net'},
                },
            )
            har_only_job.start(LocalHailo(), lambda: har_only_runner)
            self.assertEqual(har_only_job.status, 'failed')
            self.assertIn('did not produce fresh non-empty output artifacts', har_only_job.error)

        # 2. F04: cancel_active_workspace_run scopes cancellation to the target workspace/vendor only
        # and fails closed (retaining .active_run.json) if stopping/removing the container fails
        with tempfile.TemporaryDirectory() as tmp_q, tempfile.TemporaryDirectory() as tmp_h:
            q_root = Path(tmp_q)
            h_root = Path(tmp_h)
            q_job = Mock()
            q_job._workspace_root = q_root
            q_job.run_id = 'q_run_1'
            h_job = Mock()
            h_job._workspace_root = h_root
            h_job.run_id = 'h_run_1'

            with _VENDOR_LOCKS_GUARD:
                _ACTIVE_JOBS['qualcomm'] = q_job
                _ACTIVE_JOBS['hailo'] = h_job
            try:
                write_active_run_state(
                    q_root,
                    {'run_id': 'q_run_1', 'vendor_slug': 'qualcomm', 'container_id': 'cid-q', 'status': 'running'},
                )
                ok_runner = Mock()
                cancel_active_workspace_run(q_root, runner_factory=lambda: ok_runner)
                q_job.cancel.assert_called_once()
                h_job.cancel.assert_not_called()
            finally:
                with _VENDOR_LOCKS_GUARD:
                    _ACTIVE_JOBS.pop('qualcomm', None)
                    _ACTIVE_JOBS.pop('hailo', None)

            # Failing stop AND remove keeps .active_run.json intact and raises RuntimeError
            write_active_run_state(
                q_root,
                {'run_id': 'q_run_2', 'vendor_slug': 'qualcomm', 'container_id': 'cid-stuck', 'status': 'running'},
            )
            broken_runner = Mock()
            broken_runner.stop.side_effect = RuntimeError('daemon unreachable')
            broken_runner.remove.side_effect = RuntimeError('daemon unreachable')
            broken_runner.container_status.side_effect = RuntimeError('daemon unreachable')
            with self.assertRaises(RuntimeError):
                cancel_active_workspace_run(q_root, runner_factory=lambda: broken_runner)
            retained = read_active_run_state(q_root)
            self.assertIsNotNone(retained)
            self.assertEqual(retained['status'], 'unknown')

        # 3. F05: reconcile_workspace_active_run finalizes an exited worker by staging artifacts,
        # writing run_manifest.json, and recording a SQLite conversion history entry
        with tempfile.TemporaryDirectory() as rec_tmp:
            r_root = Path(rec_tmp)
            run_id = 'reconciled_run_01'
            job_dir = r_root / 'output' / '.jobs' / run_id
            job_dir.mkdir(parents=True)
            model_file = r_root / 'models' / 'm.onnx'
            write_model(model_file, [tensor_input('images', [1, 3, 16, 16])])
            out_dir = r_root / 'output'
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / 'rec_net.tflite').write_bytes(b'TFLITE_RECOVERED_ARTIFACT')

            cfg = {
                'model': {'path': 'models/m.onnx', 'inputs': [{'name': 'images', 'shape': [1, 3, 16, 16], 'dtype': 'float32'}]},
                'quantization': {'weights_bitwidth': 8, 'act_bitwidth': 8},
                'output': {'directory': 'output', '_base_directory': 'output', 'name': 'rec_net'},
            }
            save_config(cfg, str(job_dir / 'config.yaml'))
            write_active_run_state(
                r_root,
                {
                    'run_id': run_id,
                    'vendor_slug': 'nxp',
                    'container_id': 'exited-nxp-cid',
                    'job_dir': str(job_dir),
                    'status': 'running',
                },
            )
            exited_runner = Mock()
            exited_runner.container_status.return_value = ('exited', 0)
            state = reconcile_workspace_active_run(r_root, runner=exited_runner)
            self.assertEqual(state['status'], 'completed')
            self.assertIsNone(read_active_run_state(r_root))
            self.assertTrue((job_dir / 'run_manifest.json').is_file())
            hist_rec = get_conversion(run_id, db_path=r_root / 'history.db')
            self.assertIsNotNone(hist_rec)
            self.assertEqual(hist_rec['status'], 'completed')
            self.assertEqual(hist_rec['artifact_name'], 'rec_net.tflite')
            self.assertTrue(any(Path(p).is_file() for p in hist_rec['artifact_paths']))

            # Repeated reconciliation is a no-op and does not duplicate or alter history
            self.assertIsNone(reconcile_workspace_active_run(r_root, runner=exited_runner))

            # A vanished container ('not_found') without confirmed exit code 0 is recorded as 'failed' in history
            vanished_id = 'vanished_run_02'
            v_job_dir = r_root / 'output' / '.jobs' / vanished_id
            v_job_dir.mkdir(parents=True)
            save_config(cfg, str(v_job_dir / 'config.yaml'))
            write_active_run_state(
                r_root,
                {
                    'run_id': vanished_id,
                    'vendor_slug': 'nxp',
                    'container_id': 'vanished-cid',
                    'job_dir': str(v_job_dir),
                    'status': 'running',
                },
            )
            not_found_runner = Mock()
            not_found_runner.container_status.return_value = ('not_found', None)
            v_state = reconcile_workspace_active_run(r_root, runner=not_found_runner)
            self.assertEqual(v_state['status'], 'reaped')
            v_hist = get_conversion(vanished_id, db_path=r_root / 'history.db')
            self.assertIsNotNone(v_hist)
            self.assertEqual(v_hist['status'], 'failed')
            self.assertEqual(v_hist['artifact_paths'], [])

    def test_hailo_onnx2har_disables_internal_onnx_simplifier_by_default(self):
        from vendor_containers.hailo.cmon.app import converter as hailo_conv

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            onnx_file = root / "yolov8m_pose.onnx"
            onnx_file.write_bytes(b"dummy")
            out_har = root / "output" / "yolov8m_pose.parsed.har"

            cfg = {
                "project": {"workdir": str(root)},
                "hardware": {"hw_arch": "hailo10h"},
                "model": {
                    "path": str(onnx_file),
                    "inputs": [{"name": "images", "shape": [1, 3, 640, 640]}],
                },
                "output": {"directory": str(root / "output"), "name": "yolov8m_pose"},
            }
            fake_runner = Mock()
            with (
                patch.object(hailo_conv.Converter, "_configure_sdk_path"),
                patch.object(hailo_conv, "ClientRunner", return_value=fake_runner),
            ):
                conv = hailo_conv.Converter(cfg)
                conv.onnx2har(onnx_path=onnx_file, output_har_path=out_har)

            fake_runner.translate_onnx_model.assert_called_once_with(
                str(onnx_file),
                "yolov8m_pose",
                start_node_names=["images"],
                end_node_names=None,
                net_input_shapes={"images": [1, 3, 640, 640]},
                disable_onnx_simplifier=True,
            )

            # DFC 5.x explicit signature accepts disable_onnx_simplifier
            dfc5_calls: list[dict[str, object]] = []

            class Dfc5Runner:
                def translate_onnx_model(
                    self,
                    onnx_model,
                    net_name=None,
                    start_node_names=None,
                    end_node_names=None,
                    net_input_shapes=None,
                    disable_onnx_simplifier=False,
                ):
                    dfc5_calls.append({
                        "onnx_model": onnx_model,
                        "net_name": net_name,
                        "start_node_names": start_node_names,
                        "end_node_names": end_node_names,
                        "net_input_shapes": net_input_shapes,
                        "disable_onnx_simplifier": disable_onnx_simplifier,
                    })

                def save_har(self, path):
                    Path(path).write_bytes(b"har")

            with (
                patch.object(hailo_conv.Converter, "_configure_sdk_path"),
                patch.object(hailo_conv, "ClientRunner", return_value=Dfc5Runner()),
            ):
                hailo_conv.Converter(cfg).onnx2har(onnx_path=onnx_file, output_har_path=out_har)
            self.assertEqual(len(dfc5_calls), 1)
            self.assertIs(dfc5_calls[0]["disable_onnx_simplifier"], True)

            # DFC 3.x explicit signature without disable_onnx_simplifier omits it
            dfc3_calls: list[dict[str, object]] = []

            class Dfc3RunnerExplicit:
                def translate_onnx_model(
                    self,
                    onnx_model,
                    net_name=None,
                    start_node_names=None,
                    end_node_names=None,
                    net_input_shapes=None,
                ):
                    dfc3_calls.append({
                        "onnx_model": onnx_model,
                        "net_name": net_name,
                        "start_node_names": start_node_names,
                        "end_node_names": end_node_names,
                        "net_input_shapes": net_input_shapes,
                    })

                def save_har(self, path):
                    Path(path).write_bytes(b"har")

            dfc3_cfg = {**cfg, "hardware": {"hw_arch": "hailo8"}}
            with (
                patch.object(hailo_conv.Converter, "_configure_sdk_path"),
                patch.object(hailo_conv, "ClientRunner", return_value=Dfc3RunnerExplicit()),
            ):
                hailo_conv.Converter(dfc3_cfg).onnx2har(onnx_path=onnx_file, output_har_path=out_har)
            self.assertEqual(len(dfc3_calls), 1)

            # DFC 3.x **kwargs wrapper forwarding to Parser.parse_model_to_hn recovers from TypeError
            dfc3_kw_calls: list[dict[str, object]] = []

            class Dfc3RunnerKwargs:
                def _parse_model_to_hn(
                    self,
                    onnx_model,
                    net_name=None,
                    start_node_names=None,
                    end_node_names=None,
                    net_input_shapes=None,
                ):
                    return (onnx_model, net_name)

                def translate_onnx_model(self, onnx_model, net_name=None, **kwargs):
                    dfc3_kw_calls.append(dict(kwargs))
                    return self._parse_model_to_hn(onnx_model, net_name=net_name, **kwargs)

                def save_har(self, path):
                    Path(path).write_bytes(b"har")

            with (
                patch.object(hailo_conv.Converter, "_configure_sdk_path"),
                patch.object(hailo_conv, "ClientRunner", return_value=Dfc3RunnerKwargs()),
            ):
                hailo_conv.Converter(dfc3_cfg).onnx2har(onnx_path=onnx_file, output_har_path=out_har)
            self.assertEqual(len(dfc3_kw_calls), 2)
            self.assertIn("disable_onnx_simplifier", dfc3_kw_calls[0])
            self.assertNotIn("disable_onnx_simplifier", dfc3_kw_calls[1])

    def test_hailo_compiler_optimization_level_field_and_zero_level_support(self):
        from app.vendors.hailo import HailoAdapter
        from vendor_containers.hailo.cmon.app import converter as hailo_conv

        adapter = HailoAdapter()
        compile_field = next(
            (f for f in adapter.config_fields if f["key"] == "compile.compiler_optimization_level"),
            None,
        )
        self.assertIsNotNone(compile_field)
        self.assertEqual(compile_field["type"], "select")
        self.assertEqual(compile_field["options"], ["0", "1", "2", "max"])
        self.assertEqual(compile_field["default"], "max")
        self.assertEqual(compile_field["section"], "Compile")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            har_file = root / "model.optimized.har"
            har_file.write_bytes(b"har")
            hef_file = root / "output" / "model.hef"
            cfg = {
                "project": {"workdir": str(root)},
                "compile": {"compiler_optimization_level": 0},
                "output": {"directory": str(root / "output"), "name": "model"},
            }
            fake_runner = Mock()
            fake_runner.compile.return_value = b"hef"
            with (
                patch.object(hailo_conv.Converter, "_configure_sdk_path"),
                patch.object(hailo_conv.Converter, "profile_har", return_value=(None, None)),
                patch.object(hailo_conv, "ClientRunner", return_value=fake_runner),
            ):
                conv = hailo_conv.Converter(cfg)
                conv.compile_har(input_har_path=har_file, output_hef_path=hef_file)

            fake_runner.load_model_script.assert_called_once_with(
                "performance_param(compiler_optimization_level=0)\n"
            )

    def test_synthetic_calibration_auto_generation_manifest_and_ui_export_validation(self):
        import json
        from PIL import Image
        import numpy as np
        from app.core.calibration_pipeline import SYNTHETIC_CALIBRATION_BADGE
        from app.core.history_db import get_conversion, list_conversions
        from app.vendors.deepx import DeepxAdapter
        from app.vendors.hailo import HailoAdapter
        from app.vendors.nxp import NxpAdapter
        from app.vendors.qaihub import QaiHubAdapter
        from app.vendors.qualcomm import QualcommAdapter

        vendor_specs = [
            ("qualcomm", QualcommAdapter, ["model.cpp", "model.bin"]),
            ("hailo", HailoAdapter, ["model.hef"]),
            ("nxp", NxpAdapter, ["model.tflite"]),
            ("deepx", DeepxAdapter, ["model.dxnn"]),
        ]

        # 1. ConversionJob automatically generates synthetic calibration for NCHW & NHWC inputs
        # across all 4 local vendors when only an .onnx file is uploaded, and records calibration_source="synthetic"
        for slug, adapter_cls, expected_outputs in vendor_specs:
            for shape, layout_name in (([1, 3, 16, 20], "NCHW"), ([1, 16, 20, 3], "NHWC")):
                with self.subTest(vendor=slug, layout=layout_name), tempfile.TemporaryDirectory() as tmp:
                    cmon = Path(tmp)

                    class LocalAdapter(adapter_cls):
                        @property
                        def active_config_path(self):
                            return cmon / "config.yaml"

                    adapter = LocalAdapter()
                    self.assertTrue(adapter.uses_local_calibration)
                    write_model(cmon / "models" / "net.onnx", [tensor_input("images", shape, TensorProto.FLOAT)])
                    out_dir = cmon / "output"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    for fname in expected_outputs:
                        (out_dir / fname).write_bytes(b"COMPILED_ARTIFACT")

                    runner = Mock()
                    runner.run_container.return_value = f"{slug}-cid"
                    runner.stream_logs.return_value = [b"ok\n"]
                    runner.wait.return_value = 0

                    cfg = {"model": {"path": "models/net.onnx"}, "output": {"directory": "output", "name": "model"}}
                    if slug == "hailo":
                        cfg["hardware"] = {"hw_arch": "hailo10h"}
                    elif slug == "deepx":
                        cfg["target"] = {"npu": "DX-M1"}
                    job = ConversionJob(slug, cfg)
                    job.start(adapter, lambda r=runner: r)

                    self.assertEqual(job.status, "completed", job.error)
                    self.assertEqual(job.calibration_source, "synthetic")
                    self.assertIn(SYNTHETIC_CALIBRATION_BADGE, "".join(job.logs))
                    job_cal = job._job_dir / "calibration"
                    self.assertTrue(job_cal.is_dir())
                    if slug == "hailo":
                        stacked = np.load(job_cal / "data.npy")
                        self.assertEqual(stacked.shape, (32, 16, 20, 3))
                        self.assertEqual(stacked.dtype, np.uint8)
                    elif slug == "deepx":
                        self.assertEqual(len(list(job_cal.glob("*.npy"))), 32)
                        pngs = sorted(job_cal.glob("*.png"))
                        self.assertEqual(len(pngs), 32)
                        with Image.open(pngs[0]) as im:
                            self.assertEqual(im.size, (20, 16))
                    else:
                        npys = sorted(job_cal.glob("*.npy"))
                        self.assertEqual(len(npys), 32)
                        self.assertEqual(np.load(npys[0]).shape, tuple(shape))

                    manifest = json.loads((job._job_dir / "run_manifest.json").read_text(encoding="utf-8"))
                    self.assertEqual(manifest["calibration_source"], "synthetic")
                    self.assertEqual(manifest["inputs"]["calibration_source"], "synthetic")

                    rec = get_conversion(job.run_id, db_path=cmon / "history.db")
                    self.assertIsNotNone(rec)
                    self.assertEqual(rec["calibration_source"], "synthetic")
                    self.assertEqual(len(list_conversions(search="synthetic", db_path=cmon / "history.db")), 1)

        # 2. QAI Hub skips synthetic calibration generation completely
        with tempfile.TemporaryDirectory() as qtmp:
            qcmon = Path(qtmp)

            class LocalQaiHub(QaiHubAdapter):
                @property
                def active_config_path(self):
                    return qcmon / "config.yaml"

            qadapter = LocalQaiHub()
            self.assertFalse(qadapter.uses_local_calibration)
            write_model(qcmon / "models" / "net.onnx", [tensor_input("images", [1, 3, 16, 20], TensorProto.FLOAT)])
            (qcmon / "output").mkdir(parents=True, exist_ok=True)
            (qcmon / "output" / "model.dlc").write_bytes(b"DLC")
            qrunner = Mock()
            qrunner.run_container.return_value = "qaihub-cid"
            qrunner.stream_logs.return_value = [b"ok\n"]
            qrunner.wait.return_value = 0

            qjob = ConversionJob(
                "qaihub",
                {
                    "model": {"path": "models/net.onnx"},
                    "target": {"device": "Samsung Galaxy S24 (Family)"},
                    "output": {"directory": "output", "name": "model"},
                },
            )
            qjob.start(qadapter, lambda: qrunner)
            self.assertEqual(qjob.status, "completed", qjob.error)
            self.assertIsNone(qjob.calibration_source)
            self.assertFalse((qjob._job_dir / "calibration").exists())
            qmanifest = json.loads((qjob._job_dir / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(qmanifest["calibration_source"], "not_required")

        # 3. Uploaded calibration records calibration_source="uploaded"
        with tempfile.TemporaryDirectory() as utmp:
            ucmon = Path(utmp)

            class UploadedNxp(NxpAdapter):
                @property
                def active_config_path(self):
                    return ucmon / "config.yaml"

            uadapter = UploadedNxp()
            write_model(ucmon / "models" / "net.onnx", [tensor_input("images", [1, 3, 16, 20], TensorProto.FLOAT)])
            ucal = ucmon / "calibration"
            ucal.mkdir(parents=True)
            np.save(ucal / "00000.npy", np.zeros((1, 3, 16, 20), dtype=np.float32))
            (ucmon / "output").mkdir(parents=True, exist_ok=True)
            (ucmon / "output" / "model.tflite").write_bytes(b"TFLITE")
            urunner = Mock()
            urunner.run_container.return_value = "nxp-cid"
            urunner.stream_logs.return_value = [b"ok\n"]
            urunner.wait.return_value = 0

            ujob = ConversionJob("nxp", {"model": {"path": "models/net.onnx"}, "calibration": {"directory": "calibration/"}, "output": {"directory": "output", "name": "model"}})
            ujob.start(uadapter, lambda: urunner)
            self.assertEqual(ujob.status, "completed", ujob.error)
            self.assertEqual(ujob.calibration_source, "uploaded")
            umanifest = json.loads((ujob._job_dir / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(umanifest["calibration_source"], "uploaded")

    def test_minimal_top_fields_mandatory_device_and_advanced_defaults(self):
        from app.core.config import load_config
        from app.vendors.deepx import DeepxAdapter
        from app.vendors.hailo import HailoAdapter
        from app.vendors.nxp import NxpAdapter
        from app.vendors.qaihub import QaiHubAdapter
        from app.vendors.qualcomm import QualcommAdapter

        adapters = {
            "qualcomm": QualcommAdapter(),
            "qaihub": QaiHubAdapter(),
            "hailo": HailoAdapter(),
            "nxp": NxpAdapter(),
            "deepx": DeepxAdapter(),
        }
        prep_top = [
            "calibration.preprocessing.resize_strategy",
            "calibration.preprocessing.interpolation",
            "calibration.preprocessing.pad_value",
            "calibration.preprocessing.pad_position",
            "calibration.preprocessing.color_format",
        ]
        expected_top = {
            "qualcomm": [
                "calibration.directory",
                *prep_top,
                "analytics.data_count",
                "analytics.action",
                "output.name",
            ],
            "qaihub": ["target.device", "output.name"],
            "hailo": [
                "hardware.hw_arch",
                "calibration.directory",
                *prep_top,
                "analytics.data_count",
                "analytics.dataset_directory",
                "analytics.batch_size",
                "analytics.action",
                "output.name",
            ],
            "nxp": [
                "target.soc",
                "target.runtime_profile",
                "calibration.directory",
                *prep_top,
                "analytics.data_count",
                "analytics.action",
                "output.name",
            ],
            "deepx": [
                "target.npu",
                "calibration.directory",
                *prep_top,
                "analytics.data_count",
                "analytics.action",
                "output.name",
            ],
        }
        expected_required = {
            "qualcomm": [],
            "qaihub": ["target.device"],
            "hailo": ["hardware.hw_arch"],
            "nxp": [],
            "deepx": ["target.npu"],
        }

        for slug, adp in adapters.items():
            top_keys = [f["key"] for f in adp.config_fields if not f.get("advanced", False)]
            adv_keys = [f["key"] for f in adp.config_fields if f.get("advanced", False)]
            req_keys = [f["key"] for f in adp.config_fields if f.get("required", False)]
            self.assertEqual(top_keys, expected_top[slug], f"Unexpected top fields for {slug}")
            self.assertEqual(req_keys, expected_required[slug], f"Unexpected required fields for {slug}")
            self.assertNotIn("output.directory", adv_keys)
            self.assertNotIn("output.directory", top_keys)
            self.assertIn("output.name", top_keys)
            if "calibration.directory" in top_keys:
                cal_field = next(f for f in adp.config_fields if f["key"] == "calibration.directory")
                self.assertIn("synthetic", cal_field["help"].lower())

        # Empty target device blocks config_error() and ConversionJob.start() before launching Docker
        for slug, adp_cls, empty_cfg in (
            ("hailo", HailoAdapter, {"hardware": {"hw_arch": ""}}),
            ("qaihub", QaiHubAdapter, {"target": {"device": ""}}),
            ("deepx", DeepxAdapter, {"target": {"npu": ""}}),
        ):
            adp_inst = adp_cls()
            self.assertIsNotNone(adp_inst.config_error(empty_cfg))
            self.assertFalse(adp_inst.has_advanced_config_error(empty_cfg))

            with tempfile.TemporaryDirectory() as tmp:
                cmon = Path(tmp)

                class EmptyDevAdapter(adp_cls):
                    @property
                    def active_config_path(self):
                        return cmon / "config.yaml"

                write_model(cmon / "models" / "net.onnx", [tensor_input("images", [1, 3, 32, 32], TensorProto.FLOAT)])
                runner_factory = Mock()
                job_cfg = {"model": {"path": "models/net.onnx"}, **empty_cfg}
                job = ConversionJob(slug, job_cfg)
                job.start(EmptyDevAdapter(), runner_factory)
                self.assertEqual(job.status, "failed")
                runner_factory.assert_not_called()

        # Advanced config_error() is detected as an advanced error, and count_modified_advanced_fields tracks diffs
        nxp_adp = NxpAdapter()
        self.assertEqual(nxp_adp.count_modified_advanced_fields(nxp_adp.load_template_defaults()), 0)
        self.assertEqual(
            nxp_adp.count_modified_advanced_fields(
                {"quantization": {"weights_bitwidth": 16, "act_bitwidth": 16}, "output": {"directory": "output/", "name": "custom"}}
            ),
            2,
        )
        self.assertTrue(nxp_adp.has_advanced_config_error({"quantization": {"weights_bitwidth": 8, "act_bitwidth": 16}}))

        # Exporting without specifying advanced fields populates template defaults into snapshot config.yaml
        with tempfile.TemporaryDirectory() as dtmp:
            dcmon = Path(dtmp)

            class MinimalDeepx(DeepxAdapter):
                @property
                def active_config_path(self):
                    return dcmon / "config.yaml"

            write_model(dcmon / "models" / "net.onnx", [tensor_input("images", [1, 3, 32, 32], TensorProto.FLOAT)])
            (dcmon / "output").mkdir(parents=True, exist_ok=True)
            (dcmon / "output" / "model.dxnn").write_bytes(b"DXNN")
            drunner = Mock()
            drunner.run_container.return_value = "dx-cid"
            drunner.stream_logs.return_value = [b"ok\n"]
            drunner.wait.return_value = 0

            djob = ConversionJob("deepx", {"model": {"path": "models/net.onnx"}, "target": {"npu": "DX-M1"}})
            djob.start(MinimalDeepx(), lambda: drunner)
            self.assertEqual(djob.status, "completed", djob.error)
            snap_cfg = load_config(str(djob._job_dir / "config.yaml"))
            self.assertEqual(snap_cfg["calibration"]["method"], "ema")
            self.assertEqual(snap_cfg["calibration"]["num_samples"], 32)
            self.assertTrue(snap_cfg["output"]["directory"].startswith("output/runs/"))

    def test_dynamic_batch_pinning_across_config_and_all_five_vendor_workers(self):
        from types import SimpleNamespace
        from app.core.config import load_config
        from app.core.history_db import get_conversion
        from app.vendors.deepx import DeepxAdapter
        from app.vendors.hailo import HailoAdapter
        from app.vendors.nxp import NxpAdapter
        from app.vendors.qaihub import QaiHubAdapter
        from app.vendors.qualcomm import QualcommAdapter
        from vendor_containers.deepx.cmon.app.convert import run_deepx_compile
        from vendor_containers.hailo.cmon.app import converter as hailo_conv
        from vendor_containers.qaihub.cmon.app.convert import _build_input_specs
        from vendor_containers.qualcomm.cmon.app.convert import _dynamic_batch_input_dims

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dyn_model = root / "models" / "dyn_batch.onnx"
            write_model(dyn_model, [tensor_input("images", ["batch", 3, 32, 32], TensorProto.FLOAT)])

            # 1. ConversionJob records concrete [1, 3, 32, 32] in snapshot config.yaml and history.db
            for slug, adapter_cls, out_files, extra_cfg in (
                ("qualcomm", QualcommAdapter, ["model.cpp", "model.bin"], {}),
                ("hailo", HailoAdapter, ["model.hef"], {"hardware": {"hw_arch": "hailo10h"}}),
                ("nxp", NxpAdapter, ["model.tflite"], {}),
                ("deepx", DeepxAdapter, ["model.dxnn"], {"target": {"npu": "DX-M1"}}),
                ("qaihub", QaiHubAdapter, ["model.dlc"], {"target": {"device": "Samsung Galaxy S24 (Family)"}}),
            ):
                with self.subTest(worker_job=slug), tempfile.TemporaryDirectory() as vtmp:
                    vcmon = Path(vtmp)

                    class DynAdapter(adapter_cls):
                        @property
                        def active_config_path(self):
                            return vcmon / "config.yaml"

                    write_model(vcmon / "models" / "dyn.onnx", [tensor_input("images", ["N", 3, 32, 32], TensorProto.FLOAT)])
                    (vcmon / "output").mkdir(parents=True, exist_ok=True)
                    for fname in out_files:
                        (vcmon / "output" / fname).write_bytes(b"ARTIFACT")

                    runner = Mock()
                    runner.run_container.return_value = f"{slug}-cid"
                    runner.stream_logs.return_value = [b"ok\n"]
                    runner.wait.return_value = 0

                    job = ConversionJob(slug, {"model": {"path": "models/dyn.onnx"}, "output": {"directory": "output", "name": "model"}, **extra_cfg})
                    job.start(DynAdapter(), lambda r=runner: r)
                    self.assertEqual(job.status, "completed", job.error)
                    snap = load_config(str(job._job_dir / "config.yaml"))
                    self.assertEqual(snap["model"]["inputs"][0]["shape"], [1, 3, 32, 32])
                    self.assertTrue(snap["model"]["inputs"][0]["dynamic_batch"])
                    if slug != "qaihub":
                        self.assertEqual(snap["calibration"]["input_shape"], [1, 3, 32, 32])
                    rec = get_conversion(job.run_id, db_path=vcmon / "history.db")
                    self.assertIsNotNone(rec)
                    self.assertIn("images [1, 3, 32, 32] float32", rec["io_details"])

            # 2. Qualcomm worker extracts --input_dim images 1,3,32,32
            q_dims = _dynamic_batch_input_dims(dyn_model, {"model": {"inputs": [{"name": "images", "shape": [1, 3, 32, 32], "dynamic_batch": True}]}})
            self.assertEqual(q_dims, [("images", [1, 3, 32, 32])])

            # 3. Qualcomm AI Hub _build_input_specs resolves dynamic batch to (1, 3, 32, 32)
            self.assertEqual(
                _build_input_specs({"model": {"inputs": [{"name": "images", "shape": [None, 3, 32, 32], "dtype": "float32"}]}}),
                {"images": ((1, 3, 32, 32), "float32")},
            )
            self.assertEqual(
                _build_input_specs({}, model_path=dyn_model),
                {"images": ((1, 3, 32, 32), "float32")},
            )

            # 4. Hailo onnx2har passes net_input_shapes={"images": [1, 3, 32, 32]} even without config inputs
            fake_runner = Mock()
            with (
                patch.object(hailo_conv.Converter, "_configure_sdk_path"),
                patch.object(hailo_conv, "ClientRunner", return_value=fake_runner),
            ):
                hconv = hailo_conv.Converter({"project": {"workdir": str(root)}, "hardware": {"hw_arch": "hailo10h"}, "output": {"directory": str(root / "out_h"), "name": "dyn"}})
                hconv.onnx2har(onnx_path=dyn_model, output_har_path=root / "out_h" / "dyn.parsed.har")
            self.assertEqual(fake_runner.translate_onnx_model.call_args.kwargs["net_input_shapes"], {"images": [1, 3, 32, 32]})

            # 5. NXP _prepare_saved_model passes overwrite_input_shape=["images:1,3,32,32"] to onnx2tf.convert
            fake_tf = SimpleNamespace(DType=object, float16="f16", float32="f32", int8="i8")
            fake_onnx2tf_cf = SimpleNamespace(download_test_image_data=None)
            fake_onnx2tf_mod = SimpleNamespace(download_test_image_data=None)
            fake_onnx2tf = Mock()
            fake_onnx2tf.onnx2tf = fake_onnx2tf_mod
            fake_onnx2tf.utils = SimpleNamespace(common_functions=fake_onnx2tf_cf)
            from vendor_containers.nxp.cmon.app import dataloader as nxp_dataloader

            with patch.dict("sys.modules", {
                "tensorflow": fake_tf,
                "dataloader": nxp_dataloader,
                "onnx2tf": fake_onnx2tf,
                "onnx2tf.onnx2tf": fake_onnx2tf_mod,
                "onnx2tf.utils": fake_onnx2tf.utils,
                "onnx2tf.utils.common_functions": fake_onnx2tf_cf,
            }):
                from vendor_containers.nxp.cmon.app.converter import Converter as NxpConverter

                nxp_conv = NxpConverter({"model": {"path": str(dyn_model)}, "target": {"soc": "imx8mp"}, "quantization": {"weights_bitwidth": 16, "act_bitwidth": 16}})
                nxp_conv._prepare_saved_model(root / "nxp_out")
            fake_onnx2tf.convert.assert_called_once()
            self.assertEqual(fake_onnx2tf.convert.call_args.kwargs["overwrite_input_shape"], ["images:1,3,32,32"])

            # 6. DEEPX freezes batch=1 on a temp ONNX copy before invoking dxcom
            dx_cal = root / "dx_cal"
            dx_cal.mkdir()
            from PIL import Image
            Image.new("RGB", (32, 32), (10, 20, 30)).save(dx_cal / "00000.png")
            dx_out = root / "dx_out"
            dx_out.mkdir()
            (dx_out / ".batch1_dyn_batch.dxnn").write_bytes(b"DXNN")
            with patch("vendor_containers.deepx.cmon.app.convert.subprocess.run") as mock_dx_run:
                mock_dx_run.return_value = Mock(returncode=0)
                run_deepx_compile({
                    "model": {"path": str(dyn_model)},
                    "target": {"npu": "DX-M1"},
                    "calibration": {"directory": str(dx_cal), "method": "ema", "num_samples": 1},
                    "output": {"directory": str(dx_out), "name": "model"},
                })
            dx_cmd = mock_dx_run.call_args.args[0]
            frozen_onnx = Path(dx_cmd[dx_cmd.index("-m") + 1])
            self.assertTrue(frozen_onnx.name.startswith(".batch1_"))
            frozen_model = onnx.load(str(frozen_onnx), load_external_data=False)
            self.assertEqual(frozen_model.graph.input[0].type.tensor_type.shape.dim[0].dim_value, 1)

    def test_sdk_reinstall_deletes_previous_images_artifacts_and_preempts_stuck_builds(self):
        import os
        import threading
        import time
        import zipfile
        from app.core.image_builder import get_build_lock

        with tempfile.TemporaryDirectory() as folder:
            ctx = Path(folder)
            (ctx / "Dockerfile").write_text("FROM ubuntu:22.04\n", encoding="utf-8")
            # Simulate a dirty .dockerignore and a stale .part file left by an interrupted run
            (ctx / ".dockerignore").write_text(
                "cmon/\nhailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl\n",
                encoding="utf-8",
            )
            stale_part = ctx / ".hailo.whl.abc.part"
            stale_part.write_bytes(b"partial")
            old_mtime = time.time() - 600.0
            os.utime(stale_part, (old_mtime, old_mtime))

            whl_name = "hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl"
            with zipfile.ZipFile(ctx / whl_name, "w") as zf:
                zf.writestr("pkg/__init__.py", "")

            stale_hailo_container = Mock(name="hailo_c")
            stale_hailo_container.name = "hailo-dev"
            stale_hailo_container.attrs = {"Config": {"Labels": {}}}
            stale_hailo_container.image = Mock(tags=["hailo-local:5.3.0"])

            other_container = Mock(name="other_c")
            other_container.name = "nxp-dev"
            other_container.attrs = {"Config": {"Labels": {}}}
            other_container.image = Mock(tags=["nxp-local:1.0"])

            running_hailo_worker = Mock(name="running_c")
            running_hailo_worker.name = "toedge-hailo-analytics-1"
            running_hailo_worker.status = "running"
            running_hailo_worker.attrs = {"Config": {"Labels": {"toedge.vendor": "hailo"}}}
            running_hailo_worker.image = Mock(tags=["hailo-local:5.3.0"])

            call_order: list[str] = []
            client = Mock()
            client.containers.list.return_value = [stale_hailo_container, other_container, running_hailo_worker]
            stale_hailo_container.remove.side_effect = lambda force=True: call_order.append("remove_container")
            client.images.list.return_value = [
                Mock(tags=["hailo-local:5.3.0", "hailo-local:5.3"]),
                Mock(tags=["hailo-local:3.33.0"]),
                Mock(tags=["nxp-local:1.0"]),
            ]
            client.images.remove.side_effect = lambda image, force=True: call_order.append(f"remove_image:{image}")
            client.images.prune.side_effect = lambda filters=None: call_order.append("prune_dangling")

            # 1. First install fails mid-build: removes previous images/containers first, prunes after failure
            def failing_build(**kwargs):
                call_order.append("build_start")
                # Ensure target .whl was NOT left ignored in .dockerignore during build
                active_ignore = (ctx / ".dockerignore").read_text(encoding="utf-8")
                self.assertNotIn(whl_name, active_ignore)
                return [{"error": "pip install failed"}]

            client.api.build.side_effect = failing_build
            failed_job = ImageBuildJob("hailo", ctx, "hailo-local:5.3.0", {"HAILO_WHL": whl_name})
            failed_job.start(lambda: client, wait_timeout=0.1)
            self.assertEqual(failed_job.status, "failed")
            self.assertFalse(stale_part.exists())
            other_container.remove.assert_not_called()
            self.assertEqual(
                call_order[:4],
                [
                    "remove_container",
                    "remove_image:hailo-local:5.3.0",
                    "remove_image:hailo-local:5.3",
                    "prune_dangling",
                ],
            )
            self.assertIn("build_start", call_order)
            # Other installed SDK versions and running workers are never touched by a rebuild
            self.assertNotIn("remove_image:hailo-local:3.33.0", call_order)
            running_hailo_worker.remove.assert_not_called()
            # Clean base .dockerignore is restored without the dirty .whl entry
            self.assertEqual((ctx / ".dockerignore").read_text(encoding="utf-8"), "cmon/\n")

            # 2. Preempt an actively blocked build AND recover from a wedged build lock
            unblock_first = threading.Event()

            class BlockingStream:
                def close(self):
                    unblock_first.set()

                def __iter__(self):
                    yield {"stream": "Step 1/4 : FROM ubuntu:22.04\n"}
                    unblock_first.wait(timeout=2.0)
                    yield {"stream": "after unblock\n"}

            blocking_client = Mock()
            blocking_client.containers.list.return_value = []
            blocking_client.images.list.return_value = []
            blocking_client.api.build.return_value = BlockingStream()

            stuck_job = ImageBuildJob("hailo", ctx, "hailo-local:5.3.0", {"HAILO_WHL": whl_name})
            t1 = threading.Thread(target=stuck_job.start, kwargs={"client_factory": lambda: blocking_client})
            t1.start()
            deadline = time.time() + 2.0
            while stuck_job.status != "running" and time.time() < deadline:
                time.sleep(0.01)

            fresh_client = Mock()
            fresh_client.containers.list.return_value = []
            fresh_client.images.list.return_value = [Mock(tags=["hailo-local:5.3.0"])]
            fresh_client.api.build.return_value = [{"stream": "Successfully built fresh\n"}]

            retry_job = ImageBuildJob("hailo", ctx, "hailo-local:5.3.0", {"HAILO_WHL": whl_name})
            retry_job.start(lambda: fresh_client, wait_timeout=0.5)
            t1.join(timeout=2.0)
            self.assertTrue(stuck_job.cancelled)
            self.assertEqual(stuck_job.status, "cancelled")
            self.assertEqual(retry_job.status, "completed")
            fresh_client.images.remove.assert_called_once_with(image="hailo-local:5.3.0", force=True)

            # 3. Even if an orphaned lock was left acquired, starting a new install clears it and succeeds
            wedged_lock = get_build_lock("hailo")
            self.assertTrue(wedged_lock.acquire(blocking=False))
            recover_job = ImageBuildJob("hailo", ctx, "hailo-local:5.3.0", {"HAILO_WHL": whl_name})
            recover_job.start(lambda: fresh_client, wait_timeout=0.05)
            self.assertEqual(recover_job.status, "completed")

    def test_nxp_worker_imx8mp_generic_and_imx95_neutron_compilation(self):
        from types import SimpleNamespace
        import types
        from vendor_containers.nxp.cmon.app import dataloader as nxp_dataloader

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            saved_dir = root / "saved_model"
            saved_dir.mkdir(parents=True, exist_ok=True)
            out_dir = root / "output"

            fake_converter = Mock()
            fake_converter.convert.return_value = b"GENERIC_TFLITE_BYTES"
            fake_tf = types.ModuleType("tensorflow")
            fake_tf.int8 = "int8"
            fake_tf.float16 = "float16"
            fake_tf.float32 = "float32"
            fake_tf.lite = SimpleNamespace(
                Optimize=SimpleNamespace(DEFAULT="DEFAULT"),
                OpsSet=SimpleNamespace(TFLITE_BUILTINS_INT8="TFLITE_BUILTINS_INT8"),
                TFLiteConverter=SimpleNamespace(from_saved_model=Mock(return_value=fake_converter)),
            )

            with patch.dict("sys.modules", {"tensorflow": fake_tf, "dataloader": nxp_dataloader}):
                from vendor_containers.nxp.cmon.app.converter import Converter as NxpConverter

                # 1. imx95 + FP16 is rejected immediately, and omitted target.soc defaults to imx95
                with self.assertRaises(ValueError):
                    NxpConverter({
                        "model": {"path": str(saved_dir)},
                        "target": {"soc": "imx95"},
                        "quantization": {"weights_bitwidth": 16, "act_bitwidth": 16},
                    })
                with patch("vendor_containers.nxp.cmon.app.converter.create_representative_dataset", return_value=lambda: iter([])):
                    conv_default = NxpConverter({
                        "model": {"path": str(saved_dir)},
                        "quantization": {"weights_bitwidth": 8, "act_bitwidth": 8},
                    })
                    self.assertEqual(conv_default.target_soc, "imx95")

                # 2. imx8mp exports generic .tflite without invoking Neutron
                conv_8mp = NxpConverter({
                    "model": {"path": str(saved_dir)},
                    "target": {"soc": "imx8mp"},
                    "quantization": {"weights_bitwidth": 16, "act_bitwidth": 16},
                    "output": {"directory": str(out_dir), "name": "net_8mp"},
                })
                with patch("vendor_containers.nxp.cmon.app.converter.subprocess.run") as mock_run:
                    out_8mp = conv_8mp.convert()
                mock_run.assert_not_called()
                self.assertEqual(out_8mp, out_dir / "net_8mp.tflite")
                self.assertEqual(out_8mp.read_bytes(), b"GENERIC_TFLITE_BYTES")

                # 3. imx95 exports <name>_generic.tflite and compiles <name>.tflite via neutron_compiler
                import numpy as np
                cal_dir = root / "cal"
                cal_dir.mkdir(parents=True, exist_ok=True)
                np.save(cal_dir / "00000.npy", np.zeros((1, 8, 8, 3), dtype=np.float32))
                conv_95 = NxpConverter({
                    "model": {"path": str(saved_dir)},
                    "target": {"soc": "imx95"},
                    "quantization": {"weights_bitwidth": 8, "act_bitwidth": 8},
                    "calibration": {"directory": str(cal_dir)},
                    "output": {"directory": str(out_dir), "name": "net_95"},
                })

                def fake_neutron_ok(cmd, check=False):
                    out_idx = cmd.index("--output") + 1
                    Path(cmd[out_idx]).write_bytes(b"NEUTRON_COMPILED_BYTES")
                    return Mock(returncode=0)

                with (
                    patch.object(conv_95, "_find_neutron_cli", return_value="/usr/local/bin/neutron_compiler"),
                    patch("vendor_containers.nxp.cmon.app.converter.subprocess.run", side_effect=fake_neutron_ok) as mock_run,
                ):
                    out_95 = conv_95.convert()

                mock_run.assert_called_once()
                cmd = mock_run.call_args.args[0]
                self.assertEqual(
                    cmd,
                    [
                        "/usr/local/bin/neutron_compiler",
                        "--input",
                        str(out_dir / "net_95_generic.tflite"),
                        "--output",
                        str(out_dir / "net_95.tflite"),
                        "--target",
                        "imx95",
                    ],
                )
                self.assertEqual((out_dir / "net_95_generic.tflite").read_bytes(), b"GENERIC_TFLITE_BYTES")
                self.assertEqual(out_95.read_bytes(), b"NEUTRON_COMPILED_BYTES")

                # 4. Non-zero exit code from neutron_compiler fails loudly
                with (
                    patch.object(conv_95, "_find_neutron_cli", return_value="/usr/local/bin/neutron_compiler"),
                    patch("vendor_containers.nxp.cmon.app.converter.subprocess.run", return_value=Mock(returncode=2)),
                ):
                    with self.assertRaises(RuntimeError):
                        conv_95.convert()


class NxpNeutronVersionTests(unittest.TestCase):
    def test_sdk_build_tag_and_start_build_for_nxp_versions(self):
        import os
        from app.services import sdks

        targets = sdks.sdk_targets()
        self.assertIn("nxp", targets)
        nxp_target = targets["nxp"]

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NXP_IMAGE", None)
            os.environ.pop("EIQ_NEUTRON_SDK_VERSION", None)

            tag_311, args_311 = sdks.build_target_tag(nxp_target, version="3.1.1")
            self.assertEqual(tag_311, "nxp-local:3.1.1")
            self.assertEqual(args_311, {"EIQ_NEUTRON_SDK_VERSION": "3.1.1"})

            tag_330, args_330 = sdks.build_target_tag(nxp_target, version="3.3.0")
            self.assertEqual(tag_330, "nxp-local:3.3.0")
            self.assertEqual(args_330, {"EIQ_NEUTRON_SDK_VERSION": "3.3.0"})

            with self.assertRaises(ValueError):
                sdks.build_target_tag(nxp_target, version="9.9.9")

            with patch.object(sdks, "list_installed_vendor_versions", return_value=["3.1.1"]), \
                 patch.object(sdks, "check_vendor_image", return_value=None):
                status = sdks.sdk_status(nxp_target)
            self.assertEqual(status["available_versions"], ["3.3.0", "3.1.1"])
            self.assertEqual(status["default_version"], "3.3.0")

            with patch("app.services.sdks.ImageBuildJob") as mock_job_cls, \
                 patch("app.services.sdks.Thread") as mock_thread_cls:
                sdks.start_build(nxp_target, version="3.1.1")
                mock_job_cls.assert_called_once_with(
                    "nxp",
                    nxp_target.context_dir,
                    "nxp-local:3.1.1",
                    buildargs={"EIQ_NEUTRON_SDK_VERSION": "3.1.1"},
                )
                mock_thread_cls.return_value.start.assert_called_once()

    def test_nxp_adapter_resolve_docker_image_and_config_error_for_imx95_profile(self):
        import os
        from app.services.workspace import export_block_reason
        from app.vendors.nxp import NxpAdapter

        adapter = NxpAdapter()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NXP_IMAGE", None)
            self.assertEqual(
                adapter.resolve_docker_image({"target": {"soc": "imx95", "runtime_profile": "3.1.1"}}),
                "nxp-local:3.1.1",
            )
            self.assertEqual(
                adapter.resolve_docker_image({"target": {"soc": "imx95", "runtime_profile": "3.3.0"}}),
                "nxp-local:3.3.0",
            )
            # imx8mp ignores imx95-only runtime_profile and uses default/docker_version
            self.assertEqual(
                adapter.resolve_docker_image({"target": {"soc": "imx8mp", "runtime_profile": "3.1.1"}}),
                "nxp-local:3.3.0",
            )

        # config_error enforces target.runtime_profile only when target.soc == "imx95"
        self.assertIsNone(
            adapter.config_error(
                {
                    "target": {"soc": "imx95", "runtime_profile": "3.1.1"},
                    "quantization": {"weights_bitwidth": 8, "act_bitwidth": 8},
                }
            )
        )
        self.assertIsNotNone(
            adapter.config_error(
                {
                    "target": {"soc": "imx95", "runtime_profile": "2.0.0"},
                    "quantization": {"weights_bitwidth": 8, "act_bitwidth": 8},
                }
            )
        )
        self.assertIsNone(
            adapter.config_error(
                {
                    "target": {"soc": "imx8mp", "runtime_profile": "2.0.0"},
                    "quantization": {"weights_bitwidth": 8, "act_bitwidth": 8},
                }
            )
        )

        # Readiness check queries the resolved nxp-local:3.1.1 image for imx95
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_file = root / "models" / "m.onnx"
            model_file.parent.mkdir(parents=True)
            model_file.write_bytes(b"fake-onnx")

            class LocalNxp(NxpAdapter):
                @property
                def cmon_dir(self):
                    return root

            checked_images: list[str] = []

            def fake_image_check(img: str) -> str | None:
                checked_images.append(img)
                return f"Docker image '{img}' is not installed."

            reason = export_block_reason(
                LocalNxp(),
                {
                    "model": {"path": "models/m.onnx"},
                    "target": {"soc": "imx95", "runtime_profile": "3.1.1"},
                    "quantization": {"weights_bitwidth": 8, "act_bitwidth": 8},
                },
                "3.3.0",
                None,
                image_check=fake_image_check,
            )
            self.assertEqual(checked_images, ["nxp-local:3.1.1"])
            self.assertIn("nxp-local:3.1.1", reason or "")


class SyntheticCalibrationFlaggingTests(unittest.TestCase):
    def test_synthetic_vs_uploaded_export_manifest_history_and_snapshot_flags(self):
        from PIL import Image
        from app.core.calibration_pipeline import SYNTHETIC_CALIBRATION_BADGE
        from app.core.history_db import get_conversion, list_conversions
        from app.services import exports as exports_svc
        from app.services import history as history_svc
        from app.vendors.hailo import HailoAdapter
        from app.vendors.nxp import NxpAdapter

        for slug, adapter_cls, extra_cfg, out_name in (
            ("nxp", NxpAdapter, {"target": {"soc": "imx95"}}, "model.tflite"),
            ("hailo", HailoAdapter, {"hardware": {"hw_arch": "hailo10h"}}, "model.hef"),
        ):
            with self.subTest(vendor=slug, mode="synthetic"), tempfile.TemporaryDirectory() as tmp:
                cmon = Path(tmp)

                class LocalAdapter(adapter_cls):
                    @property
                    def active_config_path(self):
                        return cmon / "config.yaml"

                adapter = LocalAdapter()
                write_model(cmon / "models" / "net.onnx", [tensor_input("images", [1, 3, 16, 16], TensorProto.FLOAT)])
                out_dir = cmon / "output"
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / out_name).write_bytes(b"ARTIFACT")

                runner = Mock()
                runner.run_container.return_value = f"{slug}-cid"
                runner.stream_logs.return_value = [b"ok\n"]
                runner.wait.return_value = 0

                cfg = {"model": {"path": "models/net.onnx"}, "output": {"directory": "output", "name": "model"}, **extra_cfg}
                job = ConversionJob(slug, cfg)
                job.start(adapter, lambda r=runner: r)
                self.assertEqual(job.status, "completed", job.error)

                manifest = json.loads((job._job_dir / "run_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["calibration_source"], "synthetic")
                self.assertIs(manifest["accuracy_validated"], False)
                self.assertEqual(manifest["synthetic_calibration_warning"], SYNTHETIC_CALIBRATION_BADGE)

                with patch.dict(exports_svc._LATEST_JOBS, {slug: job}), \
                     patch.dict(exports_svc._JOB_TIMES, {slug: (1.0, 2.0)}):
                    snap = exports_svc.export_snapshot(adapter)
                self.assertEqual(snap["calibration_source"], "synthetic")
                self.assertTrue(snap["is_synthetic"])
                self.assertEqual(snap["calibration_warning"], SYNTHETIC_CALIBRATION_BADGE)

                rows = list_conversions(db_path=cmon / "history.db")
                self.assertEqual(len(rows), 1)
                self.assertTrue(rows[0]["is_synthetic"])
                self.assertEqual(rows[0]["calibration_warning"], SYNTHETIC_CALIBRATION_BADGE)

                with patch("app.services.history.get_conversion", return_value=get_conversion(job.run_id, db_path=cmon / "history.db")):
                    detail = history_svc.run_detail(job.run_id)
                self.assertIsNotNone(detail)
                assert detail is not None
                self.assertTrue(detail["is_synthetic"])
                self.assertEqual(detail["calibration_warning"], SYNTHETIC_CALIBRATION_BADGE)

        # Uploaded-image export clears synthetic flags
        with tempfile.TemporaryDirectory() as tmp:
            cmon = Path(tmp)

            class LocalNxp(NxpAdapter):
                @property
                def active_config_path(self):
                    return cmon / "config.yaml"

            adapter = LocalNxp()
            write_model(cmon / "models" / "net.onnx", [tensor_input("images", [1, 3, 16, 16], TensorProto.FLOAT)])
            imgs_dir = cmon / "calibration" / "images"
            imgs_dir.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), (10, 20, 30)).save(imgs_dir / "img0.png")
            out_dir = cmon / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "model.tflite").write_bytes(b"ARTIFACT")

            runner = Mock()
            runner.run_container.return_value = "nxp-up-cid"
            runner.stream_logs.return_value = [b"ok\n"]
            runner.wait.return_value = 0

            job = ConversionJob("nxp", {"model": {"path": "models/net.onnx"}, "target": {"soc": "imx95"}, "output": {"directory": "output", "name": "model"}})
            job.start(adapter, lambda r=runner: r)
            self.assertEqual(job.status, "completed", job.error)

            manifest = json.loads((job._job_dir / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["calibration_source"], "uploaded")
            self.assertNotIn("accuracy_validated", manifest)

            with patch.dict(exports_svc._LATEST_JOBS, {"nxp": job}), \
                 patch.dict(exports_svc._JOB_TIMES, {"nxp": (1.0, 2.0)}):
                snap = exports_svc.export_snapshot(adapter)
            self.assertEqual(snap["calibration_source"], "uploaded")
            self.assertFalse(snap["is_synthetic"])
            self.assertIsNone(snap["calibration_warning"])

            rows = list_conversions(db_path=cmon / "history.db")
            self.assertFalse(rows[0]["is_synthetic"])
            self.assertIsNone(rows[0]["calibration_warning"])


class NxpDeploymentBundleTests(unittest.TestCase):
    def test_nxp_deployment_json_companion_and_zip_download(self):
        import io
        from types import SimpleNamespace
        import zipfile
        import numpy as np
        from fastapi.responses import FileResponse, StreamingResponse
        from app.api.downloads import build_history_download_response
        from app.core.history_db import record_conversion
        from app.vendors.nxp import NxpAdapter

        adapter = NxpAdapter()
        primary, companion = adapter.artifact_candidates(Path("/tmp/out"), "detector", {})
        self.assertEqual(primary, [Path("/tmp/out/detector.tflite")])
        self.assertEqual(companion, [Path("/tmp/out/detector_deployment.json")])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved_dir = root / "saved_model"
            saved_dir.mkdir()
            out_dir = root / "output"
            cal_dir = root / "cal"
            cal_dir.mkdir()
            np.save(cal_dir / "00000.npy", np.zeros((1, 8, 8, 3), dtype=np.float32))

            class FakeInterpreter:
                def __init__(self, model_path: str):
                    self.model_path = model_path

                def get_input_details(self):
                    return [
                        {
                            "name": "serving_default_images:0",
                            "shape": np.array([1, 8, 8, 3], dtype=np.int32),
                            "dtype": np.int8,
                            "quantization_parameters": {
                                "scales": np.array([0.00392157], dtype=np.float32),
                                "zero_points": np.array([-128], dtype=np.int32),
                            },
                        }
                    ]

                def get_output_details(self):
                    return [
                        {
                            "name": "StatefulPartitionedCall:0",
                            "shape": np.array([1, 10], dtype=np.int32),
                            "dtype": np.int8,
                            "quantization_parameters": {
                                "scales": np.array([0.125], dtype=np.float32),
                                "zero_points": np.array([0], dtype=np.int32),
                            },
                        }
                    ]

            fake_converter = Mock()
            fake_converter.convert.return_value = b"GENERIC_TFLITE_BYTES"
            fake_tf = SimpleNamespace(
                DType=object,
                int8="int8",
                float16="float16",
                float32="float32",
                lite=SimpleNamespace(
                    Optimize=SimpleNamespace(DEFAULT="DEFAULT"),
                    OpsSet=SimpleNamespace(TFLITE_BUILTINS_INT8="TFLITE_BUILTINS_INT8"),
                    TFLiteConverter=SimpleNamespace(from_saved_model=Mock(return_value=fake_converter)),
                    Interpreter=FakeInterpreter,
                ),
            )

            import sys
            nxp_app_dir = str(Path(__file__).resolve().parents[1] / "vendor_containers" / "nxp" / "cmon" / "app")
            if nxp_app_dir not in sys.path:
                sys.path.insert(0, nxp_app_dir)
            import dataloader as nxp_dataloader  # type: ignore

            with patch.dict("sys.modules", {"tensorflow": fake_tf, "dataloader": nxp_dataloader}):
                from vendor_containers.nxp.cmon.app.converter import Converter as NxpConverter

                # 1. imx8mp deployment JSON
                conv_8mp = NxpConverter(
                    {
                        "model": {"path": str(saved_dir)},
                        "target": {"soc": "imx8mp"},
                        "quantization": {"weights_bitwidth": 16, "act_bitwidth": 16},
                        "calibration": {"normalization": {"preset": "imagenet"}},
                        "output": {"directory": str(out_dir), "name": "net_8mp"},
                    }
                )
                conv_8mp.convert()
                dep_8mp_path = out_dir / "net_8mp_deployment.json"
                self.assertTrue(dep_8mp_path.is_file())
                dep_8mp = json.loads(dep_8mp_path.read_text(encoding="utf-8"))
                self.assertEqual(dep_8mp["target_soc"], "imx8mp")
                self.assertEqual(dep_8mp["model_file"], "net_8mp.tflite")
                self.assertIsNone(dep_8mp["runtime"]["neutron_sdk_version"])
                self.assertEqual(dep_8mp["runtime"]["delegate_path"], "/usr/lib/libvx_delegate.so")
                self.assertIn("--external_delegate_path=/usr/lib/libvx_delegate.so", dep_8mp["board_benchmark_command"])
                self.assertEqual(dep_8mp["inputs"][0]["name"], "serving_default_images:0")
                self.assertEqual(dep_8mp["inputs"][0]["shape"], [1, 8, 8, 3])
                self.assertEqual(dep_8mp["inputs"][0]["dtype"], "int8")
                self.assertEqual(dep_8mp["inputs"][0]["quantization"]["zero_points"], [-128])
                self.assertEqual(dep_8mp["outputs"][0]["name"], "StatefulPartitionedCall:0")

                # 2. imx95 deployment JSON (inspected from _generic.tflite before Neutron compile)
                conv_95 = NxpConverter(
                    {
                        "model": {"path": str(saved_dir)},
                        "target": {"soc": "imx95"},
                        "quantization": {"weights_bitwidth": 8, "act_bitwidth": 8},
                        "calibration": {"directory": str(cal_dir)},
                        "output": {"directory": str(out_dir), "name": "net_95"},
                    }
                )

                def fake_neutron_ok(cmd, check=False):
                    Path(cmd[cmd.index("--output") + 1]).write_bytes(b"NEUTRON_BYTES")
                    return Mock(returncode=0)

                with (
                    patch.object(conv_95, "_find_neutron_cli", return_value="/usr/local/bin/neutron_compiler"),
                    patch.object(conv_95, "_detect_neutron_sdk_version", return_value="3.3.0"),
                    patch("vendor_containers.nxp.cmon.app.converter.subprocess.run", side_effect=fake_neutron_ok),
                ):
                    conv_95.convert()

                dep_95 = json.loads((out_dir / "net_95_deployment.json").read_text(encoding="utf-8"))
                self.assertEqual(dep_95["target_soc"], "imx95")
                self.assertEqual(dep_95["model_file"], "net_95.tflite")
                self.assertEqual(dep_95["runtime"]["neutron_sdk_version"], "3.3.0")
                self.assertEqual(dep_95["runtime"]["delegate_path"], "/usr/lib/libneutron_delegate.so")
                self.assertIn("--external_delegate_path=/usr/lib/libneutron_delegate.so", dep_95["board_benchmark_command"])

            # 3. History download: zip when .tflite + _deployment.json both exist; FileResponse for legacy single .tflite
            db_path = root / "history.db"
            rec_bundle = record_conversion(
                run_id="nxp-bundle-1",
                vendor_slug="nxp",
                vendor_name="NXP eIQ",
                original_model_name="net.onnx",
                io_details="images [1,3,8,8]",
                settings_summary="INT8 · imx95",
                status="completed",
                artifact_name="net_95.tflite",
                artifact_paths=[str(out_dir / "net_95.tflite"), str(out_dir / "net_95_deployment.json")],
                db_path=db_path,
            )
            resp_zip = build_history_download_response(rec_bundle["id"], db_path=db_path)
            self.assertIsInstance(resp_zip, StreamingResponse)
            self.assertEqual(resp_zip.media_type, "application/zip")

            async def _collect(streaming_resp):
                buf = bytearray()
                async for chunk in streaming_resp.body_iterator:
                    buf.extend(chunk)
                return bytes(buf)

            import asyncio
            zip_bytes = asyncio.run(_collect(resp_zip))
            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                self.assertEqual(sorted(zf.namelist()), ["net_95.tflite", "net_95_deployment.json"])

            rec_legacy = record_conversion(
                run_id="nxp-legacy-1",
                vendor_slug="nxp",
                vendor_name="NXP eIQ",
                original_model_name="net.onnx",
                io_details="images [1,3,8,8]",
                settings_summary="FP16 · imx8mp",
                status="completed",
                artifact_name="net_8mp.tflite",
                artifact_paths=[str(out_dir / "net_8mp.tflite")],
                db_path=db_path,
            )
            resp_single = build_history_download_response(rec_legacy["id"], db_path=db_path)
            self.assertIsInstance(resp_single, FileResponse)


if __name__ == '__main__':
    unittest.main()
