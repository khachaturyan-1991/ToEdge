"""Run ONNX model profiling and optional onnxsim simplification via onnx-local:1.0 (with local fallback)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

from app.core.docker_runner import DockerRunner
from app.core.model_inputs import local_model_path
from vendor_containers.onnx.cmon.app.profiler import Profiler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ONNX_PROFILER_APP_DIR = PROJECT_ROOT / "vendor_containers" / "onnx" / "cmon" / "app"


def onnx_docker_image() -> str:
    """Return the configured Docker image tag for the ONNX profiler/simplifier container."""
    return (os.environ.get("ONNX_IMAGE") or "").strip() or "onnx-local:1.0"


def onnx_context_dir() -> Path:
    """Return the build context directory for the optional ONNX profiler/simplifier utility container."""
    return PROJECT_ROOT / "vendor_containers" / "onnx"


def is_local_onnxsim_available() -> bool:
    """Return True if the `onnxsim` package is importable in the local UI Python process."""
    try:
        import onnxsim  # noqa: F401
        return True
    except Exception:
        return False


def _extract_json_payload(raw_output: str) -> dict:
    """Parse JSON output produced by `python -m app.profiler --json`, ignoring leading log lines."""
    text = (raw_output or "").strip()
    if not text:
        raise ValueError("Empty output from ONNX profiler container.")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def format_param_bytes(num_bytes: int) -> str:
    """Format byte size into a concise human-readable unit."""
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def run_onnx_profiler(
    cmon_dir: Path,
    relative_model_path: str,
    simplify: bool = False,
    runner_factory=DockerRunner,
) -> dict:
    """
    Profile an uploaded ONNX model inside the `onnx-local:1.0` container.

    Mounts `cmon_dir` at `/workspace/cmon` and runs `python -m app.profiler --model ... --json`.
     keeps the original `.onnx` model untouched; if `simplify=True`, writes `<stem>.simplified.onnx`
    in the same model directory. Falls back to in-process `Profiler` if `onnx-local:1.0` or Docker
    is unavailable.
    """
    raw_model_path = str(relative_model_path or "").strip()
    if not raw_model_path:
        return {
            "ok": False,
            "source": "error",
            "profile": None,
            "simplified_rel_path": None,
            "warning": "No model path provided.",
        }

    try:
        host_model = local_model_path(cmon_dir, raw_model_path)
        rel_path_obj = host_model.resolve().relative_to(Path(cmon_dir).resolve())
    except ValueError as exc:
        return {
            "ok": False,
            "source": "error",
            "profile": None,
            "simplified_rel_path": None,
            "warning": f"Invalid model path: {exc}",
        }
    simplified_rel = (
        rel_path_obj.with_name(f"{rel_path_obj.stem}.simplified.onnx").as_posix()
        if simplify
        else None
    )

    container_model_path = f"/workspace/cmon/{rel_path_obj.as_posix()}"
    profiler_script = (
        "/opt/onnx_profiler/app/profiler.py"
        if ONNX_PROFILER_APP_DIR.is_dir()
        else "/workspace/cmon/app/profiler.py"
    )
    command = ["python", profiler_script, "--model", container_model_path, "--json"]
    if simplified_rel:
        command.extend(["--simplify-out", f"/workspace/cmon/{simplified_rel}"])

    runner = None
    container_id = None
    container_error: str | None = None
    try:
        runner = runner_factory()
        volumes = {
            str(cmon_dir): {"bind": "/workspace/cmon", "mode": "rw"},
        }
        if ONNX_PROFILER_APP_DIR.is_dir():
            volumes[str(ONNX_PROFILER_APP_DIR)] = {"bind": "/opt/onnx_profiler/app", "mode": "ro"}

        container_id = runner.run_container(
            onnx_docker_image(),
            command=command,
            volumes=volumes,
            environment={
                "PYTHONUNBUFFERED": "1",
                "PYTHONPATH": "/opt/onnx_profiler:/workspace/cmon",
                "CMON_ROOT": "/workspace/cmon",
            },
            working_dir="/workspace/cmon",
            name=f"toedge-onnx-prof-{uuid4().hex[:8]}",
        )
        chunks: list[str] = []
        for chunk in runner.stream_logs(container_id):
            chunks.append(chunk.decode("utf-8", errors="replace"))
        exit_code = runner.wait(container_id)
        output_text = "".join(chunks)
        if exit_code != 0:
            raise RuntimeError(
                f"ONNX profiler container exited with code {exit_code}: {output_text.strip()}"
            )
        report = _extract_json_payload(output_text)
        return {
            "ok": True,
            "source": "container",
            "profile": report,
            "simplified_rel_path": simplified_rel,
            "warning": None,
        }
    except Exception as exc:
        container_error = str(exc)
    finally:
        if runner is not None:
            if container_id is not None:
                try:
                    runner.remove(container_id)
                except Exception:
                    pass
            try:
                runner.close()
            except Exception:
                pass

    # Graceful in-process fallback so profiling still works when onnx-local:1.0 is not built yet.
    try:
        profiler = Profiler(host_model)
        report = profiler.profile()
        actual_simplified_rel: str | None = None
        warning_msg = (
            f"ONNX utility container '{onnx_docker_image()}' unavailable ({container_error}); "
            "used local ONNX inspection."
        )
        if simplified_rel:
            try:
                host_simplified = local_model_path(cmon_dir, simplified_rel)
                profiler.simplify(host_simplified)
                actual_simplified_rel = simplified_rel
            except Exception as simp_exc:
                warning_msg = (
                    f"Model profiled locally; simplification skipped ({simp_exc}). "
                    "Build the ONNX Utilities container on /install (or run 'make build-onnx') to enable onnxsim."
                )
        return {
            "ok": True,
            "source": "local_fallback",
            "profile": report,
            "simplified_rel_path": actual_simplified_rel,
            "warning": warning_msg,
        }
    except Exception as fallback_exc:
        return {
            "ok": False,
            "source": "error",
            "profile": None,
            "simplified_rel_path": None,
            "warning": f"ONNX profiling failed: {fallback_exc}",
        }
