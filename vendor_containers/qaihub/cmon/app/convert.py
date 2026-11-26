#!/usr/bin/env python3
"""Qualcomm AI Hub (qai-hub) conversion and profiling entrypoint."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONTAINER_CMON_PREFIXES = (
    Path("/workspace/cmon"),
    Path("/cmon"),
)


def resolve_path(value: str | Path) -> Path:
    """Resolve relative or container-mounted (/workspace/cmon, /cmon) paths against ROOT."""
    path = Path(value).expanduser()
    if path.is_absolute():
        for prefix in CONTAINER_CMON_PREFIXES:
            try:
                return ROOT / path.relative_to(prefix)
            except ValueError:
                continue
        return path
    return ROOT / path


def load_yaml(config_path: str | Path) -> dict:
    """Load YAML configuration from the resolved path."""
    resolved = resolve_path(config_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with resolved.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def ensure_qaihub_token() -> Path:
    """
    Ensure a persistent Qualcomm AI Hub token is configured in ~/.qai_hub/client.ini
    or via QAI_HUB_API_TOKEN.
    """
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
            "Run `qai-hub configure --api_token <TOKEN>` inside the container or set QAI_HUB_API_TOKEN."
        )
    return client_ini


def run_qaihub_job(cfg: dict) -> Path:
    """
    Conversion & profiling hook for Qualcomm AI Hub.

    Validates model path, target device/chipset, output directory, and AI Hub token,
    then prepares the target output path (ready for qai_hub.submit_compile_job / submit_profile_job).
    """
    model_raw = str((cfg.get("model") or {}).get("path") or "").strip()
    if not model_raw:
        raise ValueError("Model path is required in config.yaml (model.path).")
    model_path = resolve_path(model_raw)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    target_cfg = cfg.get("target") or {}
    device_name = str(target_cfg.get("device") or "Samsung Galaxy S24 (Family)").strip()
    chipset = str(target_cfg.get("chipset") or "").strip()
    runtime = str(target_cfg.get("runtime") or "qnn_dlc").strip()

    out_cfg = cfg.get("output") or {}
    out_dir = resolve_path(str(out_cfg.get("directory") or "output/"))
    out_name = str(out_cfg.get("name") or "model").strip() or "model"
    out_dir.mkdir(parents=True, exist_ok=True)

    client_ini = ensure_qaihub_token()
    print(f"Using AI Hub config: {client_ini}")
    print(
        f"Prepared AI Hub job: model={model_path.name}, "
        f"device={device_name!r}, chipset={chipset or 'auto'}, runtime={runtime}"
    )

    try:
        import qai_hub as hub  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("qai-hub package is not installed in this container.") from exc

    # Stub/hook: wire hub.submit_compile_job / hub.submit_profile_job here.
    placeholder = out_dir / f"{out_name}.qaihub_job.yaml"
    placeholder.write_text(
        yaml.safe_dump(
            {
                "model": str(model_path),
                "target": {"device": device_name, "chipset": chipset, "runtime": runtime},
                "status": "stub_ready",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return placeholder


def main() -> None:
    parser = argparse.ArgumentParser(description="Qualcomm AI Hub conversion & profiling worker.")
    parser.add_argument(
        "--config",
        "-c",
        default="/workspace/cmon/config.yaml",
        help="Path to YAML config file.",
    )
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    output = run_qaihub_job(cfg)
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
