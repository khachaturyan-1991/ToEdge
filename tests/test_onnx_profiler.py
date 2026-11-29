"""Unit tests for ONNX profiler container execution, JSON extraction, and local fallback."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from app.core.onnx_profiler import run_onnx_profiler
from vendor_containers.onnx.cmon.app.profiler import Profiler


def _create_conv_onnx(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 16, 16])
    out = helper.make_tensor_value_info("feat", TensorProto.FLOAT, [1, 4, 16, 16])
    weights = numpy_helper.from_array(
        np.ones((4, 3, 3, 3), dtype=np.float32),
        name="conv_w",
    )
    node = helper.make_node(
        "Conv",
        inputs=["images", "conv_w"],
        outputs=["feat"],
        kernel_shape=[3, 3],
        pads=[1, 1, 1, 1],
    )
    graph = helper.make_graph([node], "conv_net", [inp], [out], initializer=[weights])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(path))


class OnnxProfilerTests(unittest.TestCase):
    def test_profiler_methods_and_container_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmon_dir = Path(tmp)
            rel_model = "models/abc123/test_conv.onnx"
            model_file = cmon_dir / rel_model
            _create_conv_onnx(model_file)

            # 1. Direct Profiler class verification
            prof = Profiler(model_file)
            io_info = prof.get_io()
            self.assertEqual(len(io_info["inputs"]), 1)
            self.assertEqual(io_info["inputs"][0]["name"], "images")
            self.assertEqual(io_info["outputs"][0]["name"], "feat")

            params = prof.count_params()
            self.assertEqual(params["total_params"], 4 * 3 * 3 * 3)
            self.assertEqual(params["total_bytes"], 4 * 3 * 3 * 3 * 4)

            ops = prof.summarize_ops()
            self.assertEqual(ops["total_nodes"], 1)
            self.assertEqual(ops["op_counts"], {"Conv": 1})

            shapes = prof.infer_shapes()
            self.assertFalse(shapes["has_dynamic_shapes"])

            # 2. Container runner execution with mocked DockerRunner
            expected_report = prof.profile()
            runner = Mock()
            runner.run_container.return_value = "onnx-worker-1"
            runner.stream_logs.return_value = [
                b"Starting profiler...\n",
                json.dumps(expected_report).encode("utf-8"),
            ]
            runner.wait.return_value = 0

            res = run_onnx_profiler(
                cmon_dir,
                rel_model,
                simplify=True,
                runner_factory=lambda: runner,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["source"], "container")
            self.assertEqual(res["profile"]["params"]["total_params"], 108)
            self.assertEqual(res["simplified_rel_path"], "models/abc123/test_conv.simplified.onnx")
            cmd = runner.run_container.call_args.kwargs["command"]
            self.assertIn("/opt/onnx_profiler/app/profiler.py", cmd)
            self.assertIn("--simplify-out", cmd)
            self.assertIn("/workspace/cmon/models/abc123/test_conv.simplified.onnx", cmd)
            runner.remove.assert_called_once_with("onnx-worker-1")
            runner.close.assert_called_once()

    def test_missing_image_or_docker_error_falls_back_gracefully(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmon_dir = Path(tmp)
            rel_model = "models/fallback/net.onnx"
            _create_conv_onnx(cmon_dir / rel_model)

            failing_runner = Mock()
            failing_runner.run_container.side_effect = RuntimeError("No such image: onnx-local:1.0")

            res = run_onnx_profiler(
                cmon_dir,
                rel_model,
                simplify=False,
                runner_factory=lambda: failing_runner,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["source"], "local_fallback")
            self.assertEqual(res["profile"]["params"]["total_params"], 108)
            self.assertIn("onnx-local:1.0", res["warning"])


if __name__ == "__main__":
    unittest.main()
