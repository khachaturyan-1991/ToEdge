"""Regression tests for defects found in the 2026-12 software review (see docs/reviews/)."""
import os
import tempfile
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import onnx
from onnx import TensorProto, helper


def _tiny_model(path: Path) -> None:
    inp = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 8, 8])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, 8, 8])
    graph = helper.make_graph([helper.make_node("Identity", ["image"], ["out"])], "g", [inp], [out])
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), str(path))


class _FakeBuildClient:
    """Docker client double that records image removals and fails the build."""

    def __init__(self, image_tags: list[list[str]], containers: list | None = None):
        self.removed: list[str] = []
        outer = self

        class Images:
            def list(self):
                return [SimpleNamespace(tags=tags) for tags in image_tags]

            def remove(self, image, force=False):
                outer.removed.append(image)

            def prune(self, filters=None):
                return {}

        class Api:
            def build(self, **kwargs):
                return iter([{"error": "simulated build failure"}])

        class Containers:
            def list(self, all=True):
                return list(containers or [])

        self.images = Images()
        self.api = Api()
        self.containers = Containers()

    def close(self):
        pass


class ImageRebuildKeepsOtherVersionsTests(unittest.TestCase):
    """C1: installing one SDK version must not delete the other installed versions."""

    def test_failed_build_of_new_version_keeps_previous_versions(self):
        from app.core.image_builder import ImageBuildJob

        client = _FakeBuildClient([["qairt-local:2.45"], ["qairt-local:2.50.0"]])
        with tempfile.TemporaryDirectory() as tmp:
            ctx = Path(tmp)
            (ctx / "Dockerfile").write_text("FROM scratch\n")
            job = ImageBuildJob("qualcomm", ctx, "qairt-local:2.52.0")
            job.start(client_factory=lambda: client)

        self.assertEqual(job.status, "failed")
        self.assertEqual(client.removed, [])  # 2.52.0 was not installed; 2.45 and 2.50.0 are kept

    def test_rebuild_removes_target_and_its_aliases_only(self):
        from app.core.image_builder import ImageBuildJob

        client = _FakeBuildClient([["hailo-local:5.3.0", "hailo-local:5.3"], ["hailo-local:3.33.0"]])
        with tempfile.TemporaryDirectory() as tmp:
            ctx = Path(tmp)
            (ctx / "Dockerfile").write_text("FROM scratch\n")
            ImageBuildJob("hailo", ctx, "hailo-local:5.3.0").start(client_factory=lambda: client)

        self.assertEqual(sorted(client.removed), ["hailo-local:5.3", "hailo-local:5.3.0"])

    def test_running_containers_are_never_removed(self):
        from app.core.image_builder import ImageBuildJob

        running = Mock(status="running", attrs={"Config": {"Labels": {"toedge.vendor": "hailo"}}})
        running.name = "toedge-hailo-export"
        running.image = SimpleNamespace(tags=["hailo-local:5.3.0"])
        stopped = Mock(status="exited", attrs={"Config": {"Labels": {"toedge.vendor": "hailo"}}})
        stopped.name = "hailo-dev"
        stopped.image = SimpleNamespace(tags=["hailo-local:5.3.0"])
        client = _FakeBuildClient([["hailo-local:5.3.0"]], containers=[running, stopped])
        with tempfile.TemporaryDirectory() as tmp:
            ctx = Path(tmp)
            (ctx / "Dockerfile").write_text("FROM scratch\n")
            ImageBuildJob("hailo", ctx, "hailo-local:5.3.0").start(client_factory=lambda: client)

        running.remove.assert_not_called()
        stopped.remove.assert_called_once_with(force=True)


class ImageRebuildWaitsForAnalyticsTests(unittest.TestCase):
    """C6: a rebuild must not pull the image out from under a running analytics worker."""

    def test_build_is_refused_while_analytics_uses_the_image(self):
        from app.core import analytics
        from app.core.image_builder import ImageBuildJob

        busy = SimpleNamespace(status="running", target_image="onnx-local:1.0", vendor_slug="nxp")
        client = _FakeBuildClient([["onnx-local:1.0"]])
        with tempfile.TemporaryDirectory() as tmp, patch.dict(analytics._ACTIVE_ANALYTICS_JOBS, {"nxp": busy}):
            ctx = Path(tmp)
            (ctx / "Dockerfile").write_text("FROM scratch\n")
            job = ImageBuildJob("onnx", ctx, "onnx-local:1.0")
            job.start(client_factory=lambda: client)

        self.assertEqual(job.status, "failed")
        self.assertIn("layer-noise analysis", job.error)
        self.assertEqual(client.removed, [])

    def test_build_of_unrelated_image_is_allowed(self):
        from app.core import analytics
        from app.core.image_builder import ImageBuildJob

        busy = SimpleNamespace(status="running", target_image="onnx-local:1.0", vendor_slug="nxp")
        client = _FakeBuildClient([])
        with tempfile.TemporaryDirectory() as tmp, patch.dict(analytics._ACTIVE_ANALYTICS_JOBS, {"nxp": busy}):
            ctx = Path(tmp)
            (ctx / "Dockerfile").write_text("FROM scratch\n")
            job = ImageBuildJob("hailo", ctx, "hailo-local:5.3.0")
            job.start(client_factory=lambda: client)

        self.assertNotIn("layer-noise analysis", job.error or "")


class _Runner:
    """Runner double whose container status is controlled by the test."""

    def __init__(self, status: dict):
        self._status = status
        self.stopped: list[str] = []

    def container_status(self, cid):
        return self._status["value"]

    def stop(self, cid, timeout=3):
        self.stopped.append(cid)

    def remove(self, cid):
        pass

    def close(self):
        pass


class OrphanedRunTests(unittest.TestCase):
    """C2: a run still running when the UI restarted must be finalized once its worker exits."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.root = self.base / "vendor_containers" / "nxp" / "cmon"
        (self.root / "output").mkdir(parents=True)
        self.db = self.base / "history.db"
        self.status = {"value": ("running", None)}
        from app.core import converter

        converter.write_active_run_state(
            self.root,
            {
                "run_id": "a" * 32,
                "vendor_slug": "nxp",
                "container_id": "c1",
                "job_dir": str(self.root / "output" / ".jobs" / ("a" * 32)),
                "effective_config": {
                    "model": {"path": "models/x/m.onnx"},
                    "output": {"directory": "output", "name": "model"},
                },
                "status": "running",
            },
        )
        self._env = patch.dict(os.environ, {"TOEDGE_HISTORY_DB": str(self.db)})
        self._env.start()

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()

    def _factory(self):
        return _Runner(self.status)

    def test_periodic_reconcile_leaves_live_worker_and_finalizes_after_exit(self):
        from app.core import converter, history_db

        with patch.object(converter, "PROJECT_ROOT", self.base):
            self.assertEqual(converter.reconcile_orphaned_runs(runner_factory=self._factory), [])
            self.assertIsNotNone(converter.read_active_run_state(self.root))

            self.status["value"] = ("exited", 0)
            finalized = converter.reconcile_orphaned_runs(runner_factory=self._factory)

        self.assertEqual([r["run_id"] for r in finalized], ["a" * 32])
        self.assertIsNone(converter.read_active_run_state(self.root))
        self.assertEqual(len(history_db.list_conversions(db_path=self.db)), 1)

    def test_periodic_reconcile_skips_vendor_with_job_in_flight(self):
        from app.core import converter

        self.status["value"] = ("exited", 0)
        lock = converter.get_export_lock("nxp")
        self.assertTrue(lock.acquire(blocking=False))
        try:
            with patch.object(converter, "PROJECT_ROOT", self.base):
                self.assertEqual(converter.reconcile_orphaned_runs(runner_factory=self._factory), [])
        finally:
            lock.release()
        self.assertIsNotNone(converter.read_active_run_state(self.root))

    def test_cancel_of_already_exited_orphan_records_history_instead_of_discarding(self):
        from app.core import converter, history_db

        self.status["value"] = ("exited", 0)
        res = converter.cancel_active_workspace_run(self.root, runner_factory=self._factory, vendor_slug="nxp")

        self.assertNotEqual(res["status"], "cancelled")
        self.assertIsNone(converter.read_active_run_state(self.root))
        self.assertEqual(len(history_db.list_conversions(db_path=self.db)), 1)

    def test_cancel_of_live_orphan_still_stops_it(self):
        from app.core import converter

        runner = _Runner(self.status)
        with patch.object(converter, "_terminate_worker_container", return_value=True) as terminate:
            res = converter.cancel_active_workspace_run(self.root, runner_factory=lambda: runner, vendor_slug="nxp")
        terminate.assert_called_once()
        self.assertEqual(res["status"], "cancelled")


class MetricLinesSurviveLongLogsTests(unittest.TestCase):
    """C4: metrics must not be lost when more than 1000 log chunks follow them."""

    def test_metric_line_kept_after_log_deque_rotates(self):
        from app.core.converter import ConversionJob, extract_performance_details

        job = ConversionJob("hailo", {})
        for text in ["HAILO_METRICS: latency_ms=2.5 fps=", "400 source=compiler_estimate\n"]:
            job.logs.append(text)
            job._capture_metric_lines(text)
        for i in range(1500):
            job.logs.append(f"post-processing line {i}\n")
            job._capture_metric_lines(f"post-processing line {i}\n")
        job._capture_metric_lines("", flush=True)

        self.assertIsNone(extract_performance_details(job.logs)["fps"])
        self.assertEqual(extract_performance_details(job._metric_lines)["fps"], 400.0)

    def test_unterminated_last_line_is_flushed(self):
        from app.core.converter import ConversionJob

        job = ConversionJob("qaihub", {})
        job.logs = deque(maxlen=1000)
        job._capture_metric_lines("QAIHUB_METRICS: latency_ms=1.0 fps=na")
        self.assertEqual(job._metric_lines, [])
        job._capture_metric_lines("", flush=True)
        self.assertEqual(len(job._metric_lines), 1)


class HailoPreflightUsesSelectedVersionTests(unittest.TestCase):
    """C5: preflight must probe the SDK version selected in the config, with the worker code mounted."""

    def test_preflight_probes_selected_image_with_worker_code(self):
        from app.vendors import hailo as hailo_mod
        from app.vendors.hailo import HailoAdapter

        runner = Mock()
        runner.run_container.return_value = "cid"
        runner.stream_logs.return_value = [b'{"execution_mode": "cpu"}\n']
        runner.wait.return_value = 0
        hailo_mod._PREFLIGHT_CACHE.clear()
        with (
            patch("app.core.docker_runner.DockerRunner", return_value=runner),
            patch("app.core.docker_runner.inspect_image_provenance", return_value={}),
            patch("app.core.docker_runner.is_docker_gpu_available", return_value=False),
            patch.dict(os.environ, {"HAILO_IMAGE": "hailo-local:5.3"}),
        ):
            adapter = HailoAdapter()
            result = adapter.run_preflight(force_refresh=True, config={"docker_version": "3.33.0"})

        self.assertEqual(result, {"execution_mode": "cpu"})
        image = runner.run_container.call_args.args[0]
        kwargs = runner.run_container.call_args.kwargs
        self.assertEqual(image, "hailo-local:3.33.0")
        self.assertEqual(kwargs["working_dir"], "/workspace/cmon")
        mounts = list(kwargs["volumes"].values())
        self.assertEqual(mounts, [{"bind": "/workspace/cmon/app", "mode": "ro"}])


class HistoryFailuresAreReportedTests(unittest.TestCase):
    """C7: a failure to record history must be visible instead of silently swallowed."""

    def test_record_history_failure_is_logged(self):
        from app.core import converter

        job = converter.ConversionJob("nxp", {"model": {"path": "models/m.onnx"}})
        job.status = "failed"
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(converter, "record_conversion", side_effect=OSError("disk full")), \
             self.assertLogs("app.core.converter", level="ERROR"):
            job._record_history(None, Path(tmp), None, None, "b" * 32)
        self.assertTrue(any("could not record this run in history" in line for line in job.logs))


class HostHeaderAllowlistTests(unittest.TestCase):
    """R-a: without a token, only loopback Host names are accepted (DNS-rebinding guard)."""

    def test_loopback_hosts_are_allowed(self):
        from app.main import is_allowed_host

        for host in ("localhost:8080", "127.0.0.1:8080", "[::1]:8080", "127.0.0.1", "app.localhost:8080"):
            self.assertTrue(is_allowed_host(host, {}), host)

    def test_foreign_hosts_are_rejected_unless_allow_listed(self):
        from app.main import is_allowed_host

        self.assertFalse(is_allowed_host("evil.example:8080", {}))
        self.assertFalse(is_allowed_host("", {}))
        self.assertFalse(is_allowed_host(None, {}))
        self.assertTrue(is_allowed_host("toedge.lan:8080", {"TOEDGE_ALLOWED_HOSTS": "toedge.lan, other"}))


class ConfigChangeCostTests(unittest.TestCase):
    """P1: unchanged models are not re-read or re-hashed on every config change."""

    def test_inspect_inputs_is_cached_until_the_file_changes(self):
        from app.core import model_inputs

        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "m.onnx"
            _tiny_model(model)
            model_inputs._INSPECT_CACHE.clear()
            with patch.object(model_inputs, "_inspect_inputs_uncached", wraps=model_inputs._inspect_inputs_uncached) as load:
                first = model_inputs.inspect_inputs(model)
                first[0]["name"] = "mutated by caller"
                second = model_inputs.inspect_inputs(model)
                self.assertEqual(load.call_count, 1)
                self.assertEqual(second[0]["name"], "image")

                os.utime(model, ns=(model.stat().st_atime_ns, model.stat().st_mtime_ns + 1_000_000))
                model_inputs.inspect_inputs(model)
                self.assertEqual(load.call_count, 2)

    def test_file_hash_is_cached_and_invalidated_on_change(self):
        from app.core import converter

        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "data.bin"
            f.write_bytes(b"one")
            converter._FILE_SHA_CACHE.clear()
            with patch.object(converter, "_hash_file_uncached", wraps=converter._hash_file_uncached) as hasher:
                h1 = converter._compute_file_sha256(f)
                self.assertEqual(converter._compute_file_sha256(f), h1)
                self.assertEqual(hasher.call_count, 1)
                f.write_bytes(b"two!")
                self.assertNotEqual(converter._compute_file_sha256(f), h1)
                self.assertEqual(hasher.call_count, 2)

    def test_image_check_is_cached_briefly_and_invalidated(self):
        from app.core import docker_runner

        client = Mock()
        docker_runner.invalidate_image_check_cache()
        with patch.object(docker_runner.docker, "from_env", return_value=client) as from_env:
            self.assertIsNone(docker_runner.check_vendor_image("hailo-local:5.3"))
            self.assertIsNone(docker_runner.check_vendor_image("hailo-local:5.3"))
            self.assertEqual(from_env.call_count, 1)
            docker_runner.invalidate_image_check_cache()
            docker_runner.check_vendor_image("hailo-local:5.3")
            self.assertEqual(from_env.call_count, 2)
        docker_runner.invalidate_image_check_cache()


if __name__ == "__main__":
    unittest.main()
