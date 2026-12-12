import contextlib
import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.core.docker_runner import DockerRunner, is_docker_gpu_available
from vendor_containers.hailo.cmon.app import converter as hailo_converter
from vendor_containers.hailo.cmon.app import main as hailo_main


class HailoPreflightStep1Tests(unittest.TestCase):
    def test_tensorflow_imported_before_hailo_sdk_client(self):
        src = (
            Path(__file__).resolve().parents[1]
            / "vendor_containers/hailo/cmon/app/converter.py"
        ).read_text(encoding="utf-8")
        tf_idx = src.index("import tensorflow as tf")
        hailo_idx = src.index("from hailo_sdk_client import ClientRunner")
        self.assertLess(tf_idx, hailo_idx)

    def test_dockerfile_keeps_cpu_default_and_exposes_gpu_env(self):
        dockerfile = (
            Path(__file__).resolve().parents[1]
            / "vendor_containers/hailo/Dockerfile"
        ).read_text(encoding="utf-8")
        self.assertIn("ARG BASE_IMAGE=ubuntu:22.04", dockerfile)
        self.assertIn("FROM ${BASE_IMAGE}", dockerfile)
        self.assertIn("NVIDIA_VISIBLE_DEVICES=all", dockerfile)
        self.assertIn("NVIDIA_DRIVER_CAPABILITIES=compute,utility", dockerfile)

    def test_docker_runner_gpu_device_request_and_cpu_fallback(self):
        fake_client = MagicMock()
        fake_client.info.return_value = {"Runtimes": {"nvidia": {}, "runc": {}}}
        self.assertTrue(is_docker_gpu_available(fake_client))
        fake_client.info.return_value = {"Runtimes": {"runc": {}}}
        self.assertFalse(is_docker_gpu_available(fake_client))

        runner = DockerRunner.__new__(DockerRunner)
        runner.client = fake_client
        runner.host_path = lambda p: p
        fake_client.containers.run.return_value = SimpleNamespace(id="cid-1")

        # use_gpu=False omits device_requests
        runner.run_container("hailo-local:5.3", command=["echo"], volumes={}, use_gpu=False)
        _, kwargs_cpu = fake_client.containers.run.call_args
        self.assertNotIn("device_requests", kwargs_cpu)

        # use_gpu=True attaches DeviceRequest(count=-1, capabilities=[["gpu"]])
        fake_client.containers.run.reset_mock()
        runner.run_container("hailo-local:5.3", command=["echo"], volumes={}, use_gpu=True)
        _, kwargs_gpu = fake_client.containers.run.call_args
        self.assertIn("device_requests", kwargs_gpu)
        self.assertEqual(len(kwargs_gpu["device_requests"]), 1)
        req = kwargs_gpu["device_requests"][0]
        self.assertEqual(req["Count"], -1)
        self.assertEqual(req["Capabilities"], [["gpu"]])

        # If GPU launch fails, falls back gracefully to CPU without device_requests
        fake_client.containers.run.reset_mock()
        fake_client.containers.run.side_effect = [
            RuntimeError("nvidia runtime not found"),
            SimpleNamespace(id="cid-fallback"),
        ]
        cid = runner.run_container("hailo-local:5.3", command=["echo"], volumes={}, use_gpu=True)
        self.assertEqual(cid, "cid-fallback")
        self.assertEqual(fake_client.containers.run.call_count, 2)
        self.assertNotIn("device_requests", fake_client.containers.run.call_args_list[1].kwargs)

    def test_preflight_cli_json_schema_gpu_and_cpu(self):
        fake_tf_gpu = SimpleNamespace(
            __version__="2.16.1",
            config=SimpleNamespace(
                list_physical_devices=lambda kind: [SimpleNamespace(name="/physical_device:GPU:0")]
                if kind == "GPU"
                else []
            ),
        )
        with (
            patch.object(hailo_converter, "tf", fake_tf_gpu),
            patch.object(hailo_converter, "_detect_hailo_sdk_version", return_value="5.3.0"),
            patch.object(hailo_converter, "_read_linux_ram_gb", return_value=(64.0, 48.0)),
            patch.object(hailo_converter.platform, "machine", return_value="x86_64"),
            patch("sys.argv", ["main.py", "--preflight"]),
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                hailo_main.main()
        data_gpu = json.loads(buf.getvalue())
        self.assertEqual(data_gpu["execution_mode"], "gpu")
        self.assertTrue(data_gpu["gpu_available"])
        self.assertEqual(data_gpu["tf_gpus"], ["/physical_device:GPU:0"])
        self.assertEqual(data_gpu["hailo_sdk_version"], "5.3.0")
        self.assertEqual(data_gpu["tensorflow_version"], "2.16.1")
        self.assertEqual(data_gpu["ram_total_gb"], 64.0)
        self.assertEqual(data_gpu["warnings"], [])

        with (
            patch.object(hailo_converter, "tf", None),
            patch.object(hailo_converter, "_detect_hailo_sdk_version", return_value="5.3.0"),
            patch.object(hailo_converter, "_read_linux_ram_gb", return_value=(12.0, 8.0)),
            patch.object(hailo_converter.platform, "machine", return_value="aarch64"),
        ):
            data_cpu = hailo_converter.collect_hailo_preflight()
        self.assertEqual(data_cpu["execution_mode"], "cpu")
        self.assertFalse(data_cpu["gpu_available"])
        self.assertEqual(data_cpu["tf_gpus"], [])
        self.assertTrue(any("16 GB" in w for w in data_cpu["warnings"]))
        self.assertTrue(any("Non-x86_64" in w for w in data_cpu["warnings"]))
        self.assertTrue(any("CPU-only" in w for w in data_cpu["warnings"]))

    def test_resolve_effective_hailo_optimization_matrix_and_parity(self):
        from app.vendors.hailo import resolve_effective_hailo_optimization as host_resolve
        from vendor_containers.hailo.cmon.app.converter import (
            resolve_effective_hailo_optimization as worker_resolve,
        )

        for req in (0, 1, 2, 3, 4):
            for ds in (0, 64, 256, 1024):
                for gpu in (False, True):
                    self.assertEqual(host_resolve(req, ds, gpu), worker_resolve(req, ds, gpu))

        # GPU + 1024 imgs -> level 2 matches cleanly
        r_gpu_ok = host_resolve(2, 1024, True)
        self.assertEqual(r_gpu_ok["effective_optimization_level"], 2)
        self.assertFalse(r_gpu_ok["differs"])

        # GPU + 64 imgs -> level 2 capped to 1
        r_gpu_cap = host_resolve(2, 64, True)
        self.assertEqual(r_gpu_cap["effective_optimization_level"], 1)
        self.assertTrue(r_gpu_cap["differs"])

        # CPU + 64 imgs -> level 2 drops to 0
        r_cpu_cap = host_resolve(2, 64, False)
        self.assertEqual(r_cpu_cap["effective_optimization_level"], 0)
        self.assertTrue(r_cpu_cap["differs"])

        # GPU + 256 imgs -> level 3 matches cleanly
        r_gpu_3 = host_resolve(3, 256, True)
        self.assertEqual(r_gpu_3["effective_optimization_level"], 3)
        self.assertFalse(r_gpu_3["differs"])

        # GPU + 64 imgs -> level 3 capped to 1
        r_gpu_3_low = host_resolve(3, 64, True)
        self.assertEqual(r_gpu_3_low["effective_optimization_level"], 1)
        self.assertTrue(r_gpu_3_low["differs"])

    def test_hailo_adapter_preflight_cache_and_evaluate_effective_settings(self):
        from app.vendors import hailo as hailo_mod
        from app.vendors.base import VendorAdapter

        class _DummyAdapter(VendorAdapter):
            @property
            def name(self): return "Dummy"
            @property
            def slug(self): return "dummy"
            @property
            def config_fields(self): return []
            def docker_image(self): return "dummy:1"
            def docker_command(self, config_path): return ["echo"]
            def input_error(self, inputs): return None

        dummy = _DummyAdapter()
        self.assertFalse(dummy.supports_preflight)
        self.assertIsNone(dummy.run_preflight())
        self.assertIsNone(dummy.evaluate_effective_settings({}, None, None))

        hailo_mod._PREFLIGHT_CACHE.clear()
        adapter = hailo_mod.HailoAdapter()
        self.assertTrue(adapter.supports_preflight)

        fake_runner = MagicMock()
        fake_runner.run_container.return_value = "pf-cid"
        fake_runner.stream_logs.return_value = [
            json.dumps(
                {
                    "python_version": "3.10.12",
                    "hailo_sdk_version": "5.3.0",
                    "tensorflow_version": "2.16.1",
                    "arch": "x86_64",
                    "ram_total_gb": 32.0,
                    "ram_available_gb": 24.0,
                    "tf_gpus": ["/physical_device:GPU:0"],
                    "gpu_available": True,
                    "execution_mode": "gpu",
                    "warnings": [],
                }
            ).encode("utf-8")
        ]
        fake_runner.wait.return_value = 0

        with (
            patch("app.core.docker_runner.DockerRunner", return_value=fake_runner),
            patch("app.core.docker_runner.is_docker_gpu_available", return_value=True),
            patch(
                "app.core.docker_runner.inspect_image_provenance",
                return_value={"repo_digests": ["hailo-local@sha256:111"]},
            ),
        ):
            res1 = adapter.run_preflight()
            res2 = adapter.run_preflight()
            self.assertEqual(res1["execution_mode"], "gpu")
            self.assertEqual(res2, res1)
            # Second call served from cache keyed by image digest
            self.assertEqual(fake_runner.run_container.call_count, 1)

            # force_refresh bypasses cache
            adapter.run_preflight(force_refresh=True)
            self.assertEqual(fake_runner.run_container.call_count, 2)

        eff_gpu = adapter.evaluate_effective_settings(
            {"optimize": {"flavor": {"optimization_level": 2}}},
            res1,
            dataset_size=1024,
        )
        self.assertEqual(eff_gpu["effective_optimization_level"], 2)
        self.assertFalse(eff_gpu["differs"])

        eff_cpu = adapter.evaluate_effective_settings(
            {"optimize": {"flavor": {"optimization_level": 2}}},
            {"gpu_available": False},
            dataset_size=64,
        )
        self.assertEqual(eff_cpu["effective_optimization_level"], 0)
        self.assertTrue(eff_cpu["differs"])


if __name__ == "__main__":
    unittest.main()
