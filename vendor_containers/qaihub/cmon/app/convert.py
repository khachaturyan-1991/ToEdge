#!/usr/bin/env python3
"""Qualcomm AI Hub (qai-hub) conversion and profiling entrypoint."""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import yaml

CMON_ROOT = Path("/workspace/cmon") if Path("/workspace/cmon").is_dir() else Path(__file__).resolve().parent.parent
CONTAINER_CMON_PREFIXES = (Path("/workspace/cmon"), Path("/cmon"))

RUNTIME_EXTENSIONS: dict[str, str] = {
    "qnn_dlc": ".dlc",
    "precompiled_qnn_onnx": ".onnx",
    "tflite": ".tflite",
    "onnx": ".onnx",
}

LEGACY_RUNTIME_ALIASES: dict[str, str] = {
    "qnn_context_binary": "precompiled_qnn_onnx",
}


def resolve_path(value: str | Path) -> Path:
    """Resolve relative or container-mounted (/workspace/cmon, /cmon) paths against CMON_ROOT."""
    path = Path(value).expanduser()
    if path.is_absolute():
        for prefix in CONTAINER_CMON_PREFIXES:
            try:
                return CMON_ROOT / path.relative_to(prefix)
            except ValueError:
                continue
        return path
    return CMON_ROOT / path


def load_yaml(config_path: str | Path) -> dict:
    resolved = resolve_path(config_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with resolved.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def ensure_qaihub_token() -> Path:
    client_ini = Path.home() / ".qai_hub" / "client.ini"
    token = (os.environ.get("QAI_HUB_API_TOKEN") or "").strip()
    if token and not client_ini.is_file():
        client_ini.parent.mkdir(parents=True, exist_ok=True)
        client_ini.write_text(
            "[api]\n"
            f"api_token = {token}\n"
            "api_url = https://app.aihub.qualcomm.com\n"
            "web_url = https://app.aihub.qualcomm.com\n",
            encoding="utf-8",
        )
        client_ini.chmod(0o600)
    if not client_ini.is_file() and not token:
        raise RuntimeError(
            "Qualcomm AI Hub API token is not configured. "
            "Save it in the UI or run `qai-hub configure --api_token <TOKEN>`."
        )
    return client_ini


def _build_input_specs(cfg: dict, model_path: Path | None = None) -> dict[str, tuple[tuple[int, ...], str]] | None:
    inputs = (cfg.get("model") or {}).get("inputs") or []
    specs: dict[str, tuple[tuple[int, ...], str]] = {}
    for inp in inputs:
        name = str(inp.get("name") or "").strip()
        raw_shape = inp.get("shape")
        dtype = str(inp.get("dtype") or "float32").strip()
        if name and isinstance(raw_shape, list) and len(raw_shape) >= 1:
            dims = list(raw_shape)
            if dims[0] is None or isinstance(dims[0], str):
                dims[0] = 1
            if all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in dims):
                specs[name] = (tuple(dims), dtype)
    if specs:
        return specs
    if model_path is not None and model_path.is_file():
        import onnx
        from onnx import TensorProto

        model = onnx.load(str(model_path), load_external_data=False)
        initializers = {t.name for t in model.graph.initializer}
        initializers.update(t.values.name for t in model.graph.sparse_initializer)
        for val in model.graph.input:
            if val.name in initializers or not val.type.HasField("tensor_type"):
                continue
            tensor = val.type.tensor_type
            if not tensor.HasField("shape") or not tensor.shape.dim:
                continue
            dims = [
                d.dim_value if d.WhichOneof("value") == "dim_value" else None
                for d in tensor.shape.dim
            ]
            if dims and dims[0] is None:
                dims[0] = 1
            if all(isinstance(d, int) and d > 0 for d in dims):
                dt = TensorProto.DataType.Name(tensor.elem_type).lower()
                dt = {"float": "float32", "double": "float64", "bool": "bool"}.get(dt, dt)
                specs[val.name] = (tuple(int(d) for d in dims), dt)
    return specs or None


LEGACY_DEVICE_ALIASES: dict[str, str] = {
    "QCS6490 (Proxy)": "Dragonwing RB3 Gen 2 Vision Kit",
    "RB3 Gen 2 (Proxy)": "Dragonwing RB3 Gen 2 Vision Kit",
}


def _normalize_device_name(raw_device: object) -> str:
    """Extract a clean device name even if a serialized Quasar `{value, label}` dict string is passed."""
    if isinstance(raw_device, dict):
        name = str(raw_device.get("label") or raw_device.get("value") or "").strip()
        return LEGACY_DEVICE_ALIASES.get(name, name)
    text = str(raw_device or "").strip()
    if text.startswith("{") and text.endswith("}"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, dict):
                name = str(parsed.get("label") or parsed.get("value") or "").strip()
                return LEGACY_DEVICE_ALIASES.get(name, name)
        except (ValueError, SyntaxError):
            pass
    return LEGACY_DEVICE_ALIASES.get(text, text)


def _extract_latency_and_fps(profile_data: dict) -> tuple[float | None, float | None]:
    """Extract estimated inference latency (ms) and throughput (FPS) from a qai-hub profile dict."""
    if not isinstance(profile_data, dict):
        return None, None
    exec_summary = profile_data.get("execution_summary")
    est_us = None
    if isinstance(exec_summary, dict):
        est_us = exec_summary.get("estimated_inference_time")
    if est_us is None:
        est_us = profile_data.get("estimated_inference_time")
    try:
        est_us_val = float(est_us)
    except (TypeError, ValueError):
        return None, None
    if est_us_val <= 0:
        return None, None
    latency_ms = est_us_val / 1000.0
    fps = 1_000_000.0 / est_us_val
    return latency_ms, fps


def _wait_with_timeout(job, timeout_s: int | None) -> None:
    """Wait for a Qualcomm AI Hub job with an optional timeout (falling back if the SDK signature has no timeout)."""
    if timeout_s is not None and timeout_s > 0:
        try:
            job.wait(timeout=timeout_s)
            return
        except TypeError:
            pass
    job.wait()


def _save_cloud_job_metadata(out_dir: Path, metadata: dict) -> Path:
    """Persist submitted Qualcomm AI Hub job IDs to `qaihub_jobs.json` for auditability and recovery."""
    meta_path = out_dir / "qaihub_jobs.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return meta_path


def _device_filters(name: str, chipset: str, os_version: str) -> dict:
    filters = {"attributes": [f"chipset:{chipset}"]} if chipset else {"name": name}
    if os_version:
        filters["os"] = os_version
    return filters


def run_qaihub_compile(cfg: dict) -> Path:
    """Submit a compilation job to Qualcomm AI Hub and download the target artifact."""
    ini = ensure_qaihub_token()
    model_raw = str((cfg.get("model") or {}).get("path") or "").strip()
    if not model_raw:
        raise ValueError("Model path is required in config.yaml (model.path).")
    model_path = resolve_path(model_raw)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    target_cfg = cfg.get("target") or {}
    device_name = _normalize_device_name(target_cfg.get("device")) or "Samsung Galaxy S24 (Family)"
    device_os = str(target_cfg.get("os") or "").strip()
    chipset = str(target_cfg.get("chipset") or "").strip()
    raw_runtime = str(target_cfg.get("runtime") or "qnn_dlc").strip()
    runtime = LEGACY_RUNTIME_ALIASES.get(raw_runtime, raw_runtime)
    if runtime not in RUNTIME_EXTENSIONS:
        raise ValueError(
            f"Unsupported Qualcomm AI Hub target runtime '{raw_runtime}'. "
            f"Expected one of: {', '.join(RUNTIME_EXTENSIONS.keys())}."
        )

    out_cfg = cfg.get("output") or {}
    out_dir = resolve_path(str(out_cfg.get("directory") or "output/"))
    out_name = str(out_cfg.get("name") or "model").strip() or "model"
    out_dir.mkdir(parents=True, exist_ok=True)

    import qai_hub as hub

    print(f"Using AI Hub config: {ini} (qai-hub v{hub.__version__})", flush=True)
    device = hub.Device(**_device_filters(device_name, chipset, device_os))
    selected_target = f"chipset:{chipset}" if chipset else device_name

    options = f"--target_runtime {runtime}"
    input_specs = _build_input_specs(cfg, model_path=model_path)
    print(
        f"Submitting compile job: model={model_path.name}, device={selected_target!r}, "
        f"os={device_os or 'default'}, chipset={chipset or 'auto'}, options={options!r}",
        flush=True,
    )
    raw_timeout = cfg.get("timeout_seconds") or os.environ.get("QAIHUB_TIMEOUT_SECONDS")
    timeout_s = int(float(raw_timeout)) if raw_timeout is not None and str(raw_timeout).strip() else 1800

    compile_job = hub.submit_compile_job(
        model=str(model_path),
        device=device,
        input_specs=input_specs,
        options=options,
    )
    compile_job_id = str(getattr(compile_job, "job_id", None) or getattr(compile_job, "id", "") or "unknown")
    print(f"Submitted AI Hub compile job: job_id={compile_job_id}", flush=True)
    job_meta = {
        "compile_job_id": compile_job_id,
        "profile_job_id": None,
        "device": selected_target,
        "os": device_os,
        "runtime": runtime,
    }
    _save_cloud_job_metadata(out_dir, job_meta)

    _wait_with_timeout(compile_job, timeout_s)
    status = compile_job.get_status()
    if not status.success:
        raise RuntimeError(f"Qualcomm AI Hub compile job ({compile_job_id}) failed: {status.message}")

    ext = RUNTIME_EXTENSIONS.get(runtime, ".bin")
    dest_path = out_dir / f"{out_name}{ext}"
    downloaded = Path(compile_job.download_target_model(str(dest_path)))
    print(f"Downloaded compiled artifact: {downloaded}", flush=True)

    # Profile the compiled target model to measure on-device latency and FPS.
    try:
        target_model = compile_job.get_target_model()
        profile_job = hub.submit_profile_job(model=target_model, device=device)
        profile_job_id = str(getattr(profile_job, "job_id", None) or getattr(profile_job, "id", "") or "unknown")
        print(f"Submitted AI Hub profile job: job_id={profile_job_id}", flush=True)
        job_meta["profile_job_id"] = profile_job_id
        _save_cloud_job_metadata(out_dir, job_meta)
        _wait_with_timeout(profile_job, timeout_s)
        prof_status = profile_job.get_status()
        if prof_status.success:
            profile_data = profile_job.download_profile()
            latency_ms, fps = _extract_latency_and_fps(profile_data)
            if latency_ms is not None or fps is not None:
                lat_token = f"{latency_ms:.4f}" if latency_ms is not None else "na"
                fps_token = f"{fps:.4f}" if fps is not None else "na"
                safe_dev = selected_target.replace(" ", "_")
                print(
                    f"Measured latency: {lat_token} ms | Throughput: {fps_token} FPS",
                    flush=True,
                )
                print(
                    f"QAIHUB_METRICS: latency_ms={lat_token} fps={fps_token} "
                    f"source=measured device={safe_dev} runtime={runtime}",
                    flush=True,
                )
            else:
                print("Profile completed, but estimated_inference_time was not reported.", flush=True)
        else:
            print(f"Warning: AI Hub profile job did not succeed: {prof_status.message}", flush=True)
    except Exception as exc:
        print(f"Warning: Skipping AI Hub performance profiling: {exc}", flush=True)

    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Qualcomm AI Hub worker.")
    parser.add_argument("--config", "-c", default="/workspace/cmon/config.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    output = run_qaihub_compile(cfg)
    print(f"Output: {output}", flush=True)


if __name__ == "__main__":
    main()
