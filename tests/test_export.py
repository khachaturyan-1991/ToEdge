import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from app.core.converter import ConversionJob
from app.core.docker_runner import DockerRunner
from app.vendors.qualcomm import QualcommAdapter
import onnx
from onnx import helper, TensorProto

def write_model(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    value = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3])
    onnx.save(helper.make_model(helper.make_graph([], "test", [value], [value])), str(path))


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
        from app.core.converter import _EXPORT_LOCK
        with _EXPORT_LOCK:
            job = ConversionJob('qualcomm', {})
            job.start(Mock())
            self.assertIn('Another export', job.error)

    def test_host_mount_translation(self):
        with patch('app.core.docker_runner.docker.from_env') as factory, patch('app.core.docker_runner.Path.exists', return_value=True), patch.dict('os.environ', HOSTNAME='ui'):
            factory.return_value.containers.get.return_value.attrs = {'Mounts': [
                {'Type': 'bind', 'Source': '/host/cmon', 'Destination': '/workspace/cmon'}]}
            runner = DockerRunner()
            self.assertEqual(runner.host_path('/workspace/cmon/output'), '/host/cmon/output')
            with self.assertRaises(ValueError):
                runner.host_path('/unmounted/path')


if __name__ == '__main__':
    unittest.main()
