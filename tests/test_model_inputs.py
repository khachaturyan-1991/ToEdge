import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import onnx
from onnx import helper, TensorProto

from app.core.model_inputs import (
    config_with_inputs,
    extract_shape_hw_and_layout,
    inspect_inputs,
    normalize_inputs_batch,
    resolve_effective_shape,
    static_input_error,
)
from app.core.converter import ConversionJob
from app.vendors.qualcomm import QualcommAdapter
from app.core.config import save_config, load_config


class InputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = self.root / 'model.onnx'

    def model(self, specs, initializers=()):
        values = [helper.make_tensor_value_info(name, dtype, shape) for name, dtype, shape in specs]
        output = helper.make_tensor_value_info('result', TensorProto.FLOAT, [1])
        graph = helper.make_graph([helper.make_node('Identity', [values[0].name], ['result'])], 'test', values, [output], list(initializers))
        onnx.save(helper.make_model(graph), self.path)
        return inspect_inputs(self.path)

    def test_multiple_names_shapes_types_and_yaml(self):
        inputs = self.model([('image', TensorProto.FLOAT, [1, 3, 4, 4]), ('mask', TensorProto.INT64, [1, 4, 4])])
        self.assertEqual(inputs, [{'name': 'image', 'shape': [1, 3, 4, 4], 'dtype': 'float32'}, {'name': 'mask', 'shape': [1, 4, 4], 'dtype': 'int64'}])
        cfg = config_with_inputs({'calibration': {'input_shape': [9], 'dtype': 'float16', 'directory': 'samples'}}, 'model.onnx', inputs)
        self.assertNotIn('input_shape', cfg['calibration'])
        self.assertNotIn('dtype', cfg['calibration'])
        save_config(cfg, str(self.root / 'config.yaml'))
        self.assertEqual(load_config(str(self.root / 'config.yaml'))['model']['inputs'], inputs)
        self.assertIn('multiple inputs', QualcommAdapter().input_error(inputs))

    def test_single_input_legacy_values_are_derived(self):
        inputs = self.model([('x', TensorProto.FLOAT16, [2, 8])])
        cfg = config_with_inputs({}, 'model.onnx', inputs)
        self.assertEqual(cfg['calibration'], {'input_shape': [2, 8], 'dtype': 'float16'})
        self.assertIsNone(QualcommAdapter().input_error(inputs))

    def test_dynamic_unknown_zero_and_unknown_rank(self):
        # Dynamic axis 0 resolves to batch 1 and passes static validation
        for raw_shape in ([None, 3, 64, 64], ['N', 3, 64, 64]):
            with self.subTest(dynamic_batch_shape=raw_shape):
                inputs = self.model([('x', TensorProto.FLOAT, raw_shape)])
                self.assertEqual(inputs[0]['shape'], [1, 3, 64, 64])
                self.assertTrue(inputs[0].get('dynamic_batch'))
                self.assertIsNone(static_input_error(inputs))
                self.assertIsNone(QualcommAdapter().input_error(inputs))
                self.assertEqual(extract_shape_hw_and_layout(raw_shape), (64, 64, 'NCHW'))

        # Static batch > 1 is preserved without setting dynamic_batch
        static_4 = self.model([('x', TensorProto.FLOAT, [4, 3, 64, 64])])
        self.assertEqual(static_4[0]['shape'], [4, 3, 64, 64])
        self.assertNotIn('dynamic_batch', static_4[0])

        # Helper direct checks
        self.assertEqual(resolve_effective_shape(['batch', 3, 224, 224]), [1, 3, 224, 224])
        self.assertEqual(resolve_effective_shape([None, 3, 224, 224]), [1, 3, 224, 224])
        self.assertEqual(resolve_effective_shape([4, 3, 224, 224]), [4, 3, 224, 224])
        normed = normalize_inputs_batch([{'name': 'x', 'shape': ['N', 3, 64, 64], 'dtype': 'float32'}])
        self.assertEqual(normed[0]['shape'], [1, 3, 64, 64])
        self.assertTrue(normed[0]['dynamic_batch'])

        # Dynamic spatial/channel dims, zero/negative dims, scalar, and unknown rank still fail
        for bad_shape in ([1, 3, -1, 64], [1, 'C', 64, 64], [0, 3, 64, 64], [-1, 3, 64, 64], [], None):
            with self.subTest(bad_shape=bad_shape):
                bad_inputs = [{'name': 'x', 'shape': bad_shape, 'dtype': 'float32'}]
                self.assertTrue(static_input_error(bad_inputs))
                self.assertTrue(QualcommAdapter().input_error(bad_inputs))

    def test_initializer_is_not_runtime_input(self):
        weight = helper.make_tensor('weight', TensorProto.FLOAT, [1], [1])
        inputs = self.model([('x', TensorProto.FLOAT, [1]), ('weight', TensorProto.FLOAT, [1])], [weight])
        self.assertEqual([i['name'] for i in inputs], ['x'])

    def test_corrupt_file(self):
        self.path.write_bytes(b'not onnx')
        with self.assertRaises(Exception):
            inspect_inputs(self.path)

    def test_backend_reinspects_and_blocks_before_docker(self):
        for specs in ([('x', TensorProto.FLOAT, [1, 'channels'])], [('x', TensorProto.FLOAT, [1]), ('y', TensorProto.FLOAT, [1])]):
            self.model(specs)
            adapter = Mock(active_config_path=self.root / 'config.yaml')
            adapter.input_error.side_effect = QualcommAdapter().input_error
            factory = Mock()
            job = ConversionJob('qualcomm', {'model': {'path': 'model.onnx', 'inputs': [{'name': 'fake', 'shape': [1], 'dtype': 'float32'}]}})
            job.start(adapter, factory)
            self.assertEqual(job.status, 'failed')
            factory.assert_not_called()
            self.assertFalse((self.root / 'output').exists())


if __name__ == '__main__':
    unittest.main()
