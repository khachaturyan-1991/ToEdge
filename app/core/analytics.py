"""Vendor-agnostic pre-compile layer noise & sensitivity analytics job runner."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from threading import Lock, Timer
import time
from typing import Callable
from uuid import uuid4

from app.core.calibration_pipeline import ALLOWED_IMAGE_EXTS, detect_calibration_source
from app.core.config import save_config
from app.core.converter import (
    DEFAULT_JOB_TIMEOUT_SECONDS,
    MAX_RETAINED_JOBS,
    _compute_dir_sha256,
    _compute_file_sha256,
    _prune_old_subdirs,
    _terminate_worker_container,
    collect_protected_workspace_subdirs,
    get_export_lock,
    reconcile_workspace_active_run,
    snapshot_job_inputs,
)
from app.core.docker_runner import (
    DockerRunner,
    check_vendor_image,
    format_docker_error,
    inspect_image_provenance,
    is_docker_gpu_available,
    normalize_workspace_ownership,
)
from app.core.model_inputs import config_with_inputs, inspect_inputs, local_model_path
from app.core.workspace_paths import is_approved_artifact_path, resolve_cmon_path
from app.vendors.base import VendorAdapter

_ANALYTICS_GUARD = Lock()
_ACTIVE_ANALYTICS_JOBS: dict[str, "AnalyticsJob"] = {}
_DEFAULT_CHECK_VENDOR_IMAGE = check_vendor_image


def is_vendor_analytics_running(vendor_slug: str) -> bool:
    """Return True if an active AnalyticsJob is currently running for `vendor_slug`."""
    with _ANALYTICS_GUARD:
        job = _ACTIVE_ANALYTICS_JOBS.get(vendor_slug)
        return job is not None and job.status == "running"


def get_active_analytics_job(vendor_slug: str) -> "AnalyticsJob | None":
    """Return the currently registered AnalyticsJob for `vendor_slug`, or None."""
    with _ANALYTICS_GUARD:
        return _ACTIVE_ANALYTICS_JOBS.get(vendor_slug)


def list_active_analytics_jobs() -> list["AnalyticsJob"]:
    """Return a snapshot list of all currently registered AnalyticsJob instances."""
    with _ANALYTICS_GUARD:
        return list(_ACTIVE_ANALYTICS_JOBS.values())


def cancel_active_analytics(vendor_slug: str, runner_factory=DockerRunner) -> bool:
    """Cancel any active AnalyticsJob for `vendor_slug`."""
    job = get_active_analytics_job(vendor_slug)
    if job is None:
        return False
    return job.cancel(runner_factory=runner_factory)


def _resolve_cmon_root(adapter) -> Path | None:
    cmon_dir = getattr(adapter, "cmon_dir", None)
    if isinstance(cmon_dir, Path):
        return cmon_dir
    active_cfg = getattr(adapter, "active_config_path", None)
    return active_cfg.parent if isinstance(active_cfg, Path) else None


def _resolve_target_arch(config: dict | None) -> str | None:
    cfg = config if isinstance(config, dict) else {}
    hw = cfg.get("hardware") if isinstance(cfg.get("hardware"), dict) else {}
    tgt = cfg.get("target") if isinstance(cfg.get("target"), dict) else {}
    for candidate in (
        hw.get("hw_arch"),
        tgt.get("soc"),
        tgt.get("npu"),
        tgt.get("device"),
    ):
        if candidate is not None and str(candidate).strip():
            return str(candidate).strip()
    return None


def _canonicalize_config_for_identity(config: dict | None) -> dict:
    """Strip ephemeral/UI-only keys so effective_config_hash reflects compilation & analysis inputs."""
    cfg = deepcopy(config) if isinstance(config, dict) else {}
    for ephemeral in ("timeout_seconds", "output", "outputs", "project", "docker_version"):
        cfg.pop(ephemeral, None)
    return cfg


def _compute_dataset_hash(root: Path | None, config: dict | None) -> str | None:
    """Hash calibration dataset contents (data.npy, *.npy, or images/) plus calibration.preprocessing."""
    cfg = config if isinstance(config, dict) else {}
    cal_cfg = cfg.get("calibration") if isinstance(cfg.get("calibration"), dict) else {}
    prep_cfg = cal_cfg.get("preprocessing") if isinstance(cal_cfg.get("preprocessing"), dict) else {}
    raw_cal_dir = str(cal_cfg.get("directory") or "calibration/").strip() or "calibration/"

    content_hash: str | None = None
    if root is not None:
        try:
            cal_dir = resolve_cmon_path(root, raw_cal_dir)
        except Exception:
            cal_dir = None
        if cal_dir is not None and cal_dir.is_dir():
            data_npy = cal_dir / "data.npy"
            if data_npy.is_file():
                content_hash = _compute_file_sha256(data_npy)
            else:
                npy_files = sorted(p for p in cal_dir.glob("*.npy") if p.is_file())
                if npy_files:
                    digest = hashlib.sha256()
                    for p in npy_files:
                        digest.update(p.name.encode("utf-8") + b"\0")
                        f_hash = _compute_file_sha256(p) or ""
                        digest.update(f_hash.encode("utf-8") + b"\n")
                    content_hash = digest.hexdigest()
                else:
                    content_hash = _compute_dir_sha256(cal_dir / "images")

    if content_hash is None and not prep_cfg:
        return None
    combined = hashlib.sha256()
    combined.update(json.dumps({"content": content_hash, "preprocessing": prep_cfg}, sort_keys=True).encode("utf-8"))
    return combined.hexdigest()


def _hash_dataset_dir(root: Path | None, raw_dir: str, prep_cfg: dict) -> str | None:
    content_hash: str | None = None
    if root is not None and raw_dir:
        try:
            ds_dir = resolve_cmon_path(root, raw_dir)
        except Exception:
            ds_dir = None
        if ds_dir is not None and ds_dir.is_dir():
            data_npy = ds_dir / "data.npy"
            if data_npy.is_file():
                content_hash = _compute_file_sha256(data_npy)
            else:
                npy_files = sorted(p for p in ds_dir.glob("*.npy") if p.is_file())
                if npy_files:
                    digest = hashlib.sha256()
                    for p in npy_files:
                        digest.update(p.name.encode("utf-8") + b"\0")
                        f_hash = _compute_file_sha256(p) or ""
                        digest.update(f_hash.encode("utf-8") + b"\n")
                    content_hash = digest.hexdigest()
                else:
                    content_hash = _compute_dir_sha256(ds_dir / "images")
    if content_hash is None and not prep_cfg:
        return None
    combined = hashlib.sha256()
    combined.update(
        json.dumps({"content": content_hash, "preprocessing": prep_cfg}, sort_keys=True).encode("utf-8")
    )
    return combined.hexdigest()


def detect_analytics_dataset_provenance(root: Path | None, config: dict | None) -> dict[str, object]:
    """
    Determine whether analytics uses a separate analysis dataset, reused calibration data,
    or synthetic/random data (`smoke_test_only`).
    """
    cfg = config if isinstance(config, dict) else {}
    cal_cfg = cfg.get("calibration") if isinstance(cfg.get("calibration"), dict) else {}
    prep_cfg = cal_cfg.get("preprocessing") if isinstance(cal_cfg.get("preprocessing"), dict) else {}
    analytics_cfg = cfg.get("analytics") if isinstance(cfg.get("analytics"), dict) else {}

    raw_sep = str(analytics_cfg.get("dataset_directory") or "").strip()
    if raw_sep and root is not None:
        try:
            sep_dir = resolve_cmon_path(root, raw_sep)
        except Exception:
            sep_dir = None
        if sep_dir is not None and sep_dir.is_dir():
            has_sep = (sep_dir / "data.npy").is_file() or any(
                p.is_file() for p in sep_dir.glob("*.npy")
            ) or (
                (sep_dir / "images").is_dir()
                and any(
                    p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS
                    for p in (sep_dir / "images").iterdir()
                )
            )
            if has_sep:
                return {
                    "analysis_dataset_source": "separate",
                    "is_synthetic": False,
                    "smoke_test_only": False,
                    "analysis_dataset_hash": _hash_dataset_dir(root, raw_sep, prep_cfg),
                }

    inputs_cfg = cfg.get("inputs") if isinstance(cfg.get("inputs"), dict) else {}
    cal_inp = inputs_cfg.get("calibration") if isinstance(inputs_cfg.get("calibration"), dict) else {}
    if str(cal_inp.get("mode") or "").strip().lower() == "random":
        return {
            "analysis_dataset_source": "synthetic_random",
            "is_synthetic": True,
            "smoke_test_only": True,
            "analysis_dataset_hash": None,
        }

    raw_cal_dir = str(cal_cfg.get("directory") or "calibration/").strip() or "calibration/"
    is_synth = False
    if root is not None:
        try:
            cal_dir = resolve_cmon_path(root, raw_cal_dir)
            is_synth = detect_calibration_source(cal_dir) == "synthetic"
        except Exception:
            is_synth = False

    if is_synth:
        return {
            "analysis_dataset_source": "synthetic_random",
            "is_synthetic": True,
            "smoke_test_only": True,
            "analysis_dataset_hash": None,
        }

    return {
        "analysis_dataset_source": "reused_calibration",
        "is_synthetic": False,
        "smoke_test_only": False,
        "analysis_dataset_hash": None,
    }


def build_analytics_run_identity(
    adapter,
    config: dict | None,
    *,
    image_digest: str | None = None,
) -> dict:
    """Build a deterministic provenance identity dict for an analytics report/summary."""
    cfg = deepcopy(config) if isinstance(config, dict) else {}
    # Merge vendor template defaults first so partial configs match UI-hydrated configs.
    tpl_path = getattr(adapter, "config_template_path", None)
    if isinstance(tpl_path, Path) and tpl_path.is_file():
        try:
            import yaml as _yaml

            tpl_data = _yaml.safe_load(tpl_path.read_text(encoding="utf-8"))
            if isinstance(tpl_data, dict):
                def _merge_missing(dst: dict, src: dict) -> None:
                    for k, v in src.items():
                        if k not in dst:
                            dst[k] = deepcopy(v)
                        elif isinstance(dst[k], dict) and isinstance(v, dict):
                            _merge_missing(dst[k], v)

                _merge_missing(cfg, tpl_data)
        except Exception:
            pass
    if hasattr(adapter, "apply_config_defaults") and callable(adapter.apply_config_defaults):
        try:
            adapter.apply_config_defaults(cfg)
        except Exception:
            pass
    slug = str(getattr(adapter, "slug", "") or "")
    root = _resolve_cmon_root(adapter)

    raw_model_path = str((cfg.get("model") or {}).get("path") or "").strip() if isinstance(cfg.get("model"), dict) else ""
    model_file: Path | None = None
    if root is not None and raw_model_path:
        try:
            model_file = local_model_path(root, raw_model_path)
        except Exception:
            model_file = None
    model_sha256 = _compute_file_sha256(model_file)

    dataset_hash = _compute_dataset_hash(root, cfg)
    ds_prov = detect_analytics_dataset_provenance(root, cfg)

    canon_cfg = _canonicalize_config_for_identity(cfg)
    effective_config_hash = hashlib.sha256(
        json.dumps(canon_cfg, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()

    effective_script_sha256: str | None = None
    build_script_fn = getattr(adapter, "build_effective_script", None)
    if callable(build_script_fn):
        try:
            script_payload = build_script_fn(cfg)
            if isinstance(script_payload, dict) and isinstance(script_payload.get("effective_text"), str):
                effective_script_sha256 = hashlib.sha256(
                    script_payload["effective_text"].encode("utf-8")
                ).hexdigest()
        except Exception:
            effective_script_sha256 = None

    if hasattr(adapter, "analytics_docker_image") and callable(adapter.analytics_docker_image):
        raw_img = adapter.analytics_docker_image()
        sdk_image = raw_img if isinstance(raw_img, str) and raw_img.strip() else str(adapter.docker_image())
    else:
        sdk_image = str(adapter.docker_image())

    core_identity = {
        "vendor": slug,
        "model_sha256": model_sha256,
        "dataset_hash": dataset_hash,
        "analysis_dataset_source": ds_prov["analysis_dataset_source"],
        "is_synthetic": ds_prov["is_synthetic"],
        "analysis_dataset_hash": ds_prov["analysis_dataset_hash"],
        "effective_config_hash": effective_config_hash,
        "effective_script_sha256": effective_script_sha256,
        "sdk_image": sdk_image,
        "sdk_image_digest": image_digest,
        "target_arch": _resolve_target_arch(cfg),
    }
    fingerprint = hashlib.sha256(
        json.dumps(core_identity, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {**core_identity, "fingerprint": fingerprint}


def evaluate_analytics_freshness(
    adapter,
    config: dict | None,
    summary: dict | None,
    *,
    image_digest: str | None = None,
) -> dict:
    """Compare an existing analytics summary's `run_identity` against the current workspace inputs."""
    current_identity = build_analytics_run_identity(adapter, config, image_digest=image_digest)
    if not isinstance(summary, dict):
        return {
            "is_stale": False,
            "stale_reasons": [],
            "current_identity": current_identity,
            "report_identity": None,
        }

    report_identity = summary.get("run_identity")
    if not isinstance(report_identity, dict):
        return {
            "is_stale": True,
            "stale_reasons": ["Report predates run-identity tracking (legacy summary)"],
            "current_identity": current_identity,
            "report_identity": None,
        }

    reasons: list[str] = []
    if report_identity.get("model_sha256") != current_identity.get("model_sha256"):
        reasons.append("Model file changed")
    if report_identity.get("dataset_hash") != current_identity.get("dataset_hash") or (
        report_identity.get("analysis_dataset_hash") != current_identity.get("analysis_dataset_hash")
    ):
        reasons.append("Calibration dataset or preprocessing changed")
    if report_identity.get("effective_script_sha256") != current_identity.get("effective_script_sha256"):
        reasons.append("Effective model script changed")
    if report_identity.get("effective_config_hash") != current_identity.get("effective_config_hash"):
        reasons.append("Configuration changed")
    if report_identity.get("sdk_image") != current_identity.get("sdk_image") or (
        image_digest is not None
        and report_identity.get("sdk_image_digest") != current_identity.get("sdk_image_digest")
    ):
        reasons.append("SDK image changed")
    if report_identity.get("target_arch") != current_identity.get("target_arch"):
        reasons.append("Target architecture changed")

    return {
        "is_stale": bool(reasons),
        "stale_reasons": reasons,
        "current_identity": current_identity,
        "report_identity": report_identity,
    }


def load_analytics_state(
    adapter,
    config: dict | None = None,
    *,
    image_digest: str | None = None,
) -> dict:
    """Load `analytics_summary.json` together with freshness metadata without mutating disk."""
    summary = load_analytics_summary(adapter, config)
    freshness = evaluate_analytics_freshness(adapter, config, summary, image_digest=image_digest)
    return {
        "summary": summary,
        **freshness,
    }


def load_analytics_summary(adapter, config: dict | None = None) -> dict | None:
    """
    Safely read `<output_dir>/analytics_summary.json` for `adapter` and `config`.
    Returns None if analytics is unsupported, the file is missing/outside workspace, or JSON is corrupt.
    """
    if adapter is None or not getattr(adapter, "supports_analytics", False):
        return None
    summary_fn = getattr(adapter, "analytics_summary_path", None)
    if not callable(summary_fn):
        return None
    try:
        summary_path = summary_fn(config or {})
    except Exception:
        return None
    if summary_path is None or not isinstance(summary_path, Path):
        return None
    cmon_dir = getattr(adapter, "cmon_dir", None)
    if not isinstance(cmon_dir, Path):
        active_cfg = getattr(adapter, "active_config_path", None)
        cmon_dir = active_cfg.parent if isinstance(active_cfg, Path) else None
    extra_roots = (cmon_dir,) if isinstance(cmon_dir, Path) else ()
    if not is_approved_artifact_path(summary_path, extra_roots=extra_roots):
        return None
    if not summary_path.is_file() or summary_path.is_symlink():
        return None
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _has_local_calibration_data(root: Path, config: dict) -> bool:
    """Return True if local calibration tensors/images (or random mode) exist for `config` under `root`."""
    inputs_cfg = config.get("inputs")
    if isinstance(inputs_cfg, dict) and isinstance(inputs_cfg.get("calibration"), dict):
        mode = str(inputs_cfg["calibration"].get("mode") or "").strip().lower()
        if mode == "random":
            return True
        raw_cal_path = str(inputs_cfg["calibration"].get("path") or "").strip()
        if raw_cal_path:
            try:
                cal_file = resolve_cmon_path(root, raw_cal_path)
                if cal_file.is_file() and cal_file.stat().st_size > 0:
                    return True
            except Exception:
                pass

    raw_cal_dir = (
        str((config.get("calibration") or {}).get("directory") or "calibration/").strip()
        or "calibration/"
    )
    try:
        cal_dir = resolve_cmon_path(root, raw_cal_dir)
    except Exception:
        return False

    if not cal_dir.is_dir():
        return False
    if any(p.is_file() and p.stat().st_size > 0 for p in cal_dir.glob("*.npy")):
        return True
    images_dir = cal_dir / "images"
    if images_dir.is_dir() and any(
        p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS and p.stat().st_size > 0
        for p in images_dir.iterdir()
    ):
        return True
    return False


def _atomic_copy_file(src: Path, dst: Path) -> None:
    """Atomically copy `src` to `dst` inside `dst.parent`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dst.parent),
        prefix=f".{dst.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class AnalyticsJob:
    """
    Execute a vendor's `--analyze-only` worker container on an isolated config snapshot.

    Shares `get_export_lock(slug)` with `ConversionJob` to prevent concurrent workspace access
    and intentionally never writes rows to `jobs/history.db`.
    """

    def __init__(
        self,
        vendor_slug: str,
        config: dict,
        *,
        on_log: Callable[[str], None] | None = None,
        timeout_seconds: float | None = None,
    ):
        self.vendor_slug = vendor_slug
        self.config = deepcopy(config)
        self._original_config = deepcopy(config)
        self.status = "pending"
        self.logs: deque[str] = deque(maxlen=1000)
        self.error: str | None = None
        self.container_id: str | None = None
        self.target_image: str | None = None
        self.run_id: str | None = None
        self.report_path: Path | None = None
        self.summary_path: Path | None = None
        self.summary: dict | None = None
        self.calibration_source: str | None = None
        self.cancel_requested: bool = False
        self._on_log = on_log
        self._timed_out: bool = False
        self._active_runner = None
        self._workspace_root: Path | None = None
        self._job_dir: Path | None = None

        if timeout_seconds is not None:
            self.timeout_seconds = float(timeout_seconds)
        elif self.config.get("timeout_seconds") is not None:
            self.timeout_seconds = float(self.config["timeout_seconds"])
        elif (os.environ.get("TOEDGE_JOB_TIMEOUT_SECONDS") or "").strip():
            self.timeout_seconds = float(os.environ["TOEDGE_JOB_TIMEOUT_SECONDS"])
        else:
            self.timeout_seconds = DEFAULT_JOB_TIMEOUT_SECONDS

    def _append_log(self, text: str) -> None:
        self.logs.append(text)
        if callable(self._on_log):
            try:
                self._on_log(text)
            except Exception:
                pass

    def cancel(self, runner_factory=DockerRunner) -> bool:
        """Request cancellation of this analytics job and stop/remove its worker container if running."""
        self.cancel_requested = True
        cid = self.container_id
        runner = self._active_runner
        owns_runner = False
        terminated = True
        try:
            if cid:
                if runner is None:
                    try:
                        runner = runner_factory()
                        owns_runner = True
                    except Exception:
                        runner = None
                terminated = _terminate_worker_container(runner, cid)
            if not terminated:
                self.status = "unknown"
                self.error = f"Cancellation requested, but could not confirm worker '{cid}' stopped."
                return False
            if self.status in ("pending", "running", "unknown"):
                self.status = "cancelled"
                self.error = "Analysis cancelled by user."
            return True
        finally:
            if owns_runner and runner is not None:
                try:
                    runner.close()
                except Exception:
                    pass

    def _on_deadline_expired(self) -> None:
        self._timed_out = True
        if self.container_id and self._active_runner is not None:
            _terminate_worker_container(self._active_runner, self.container_id)

    def start(
        self,
        adapter,
        runner_factory=DockerRunner,
        image_checker: Callable[[str], str | None] | None = None,
    ) -> None:
        slug = str(getattr(adapter, "slug", None) or self.vendor_slug)
        self.vendor_slug = slug
        export_lock = get_export_lock(slug)
        if not export_lock.acquire(blocking=False):
            self.status = "failed"
            self.error = f"Another {slug} export or analysis is already running. Wait for it to finish."
            return

        runner = None
        finished = False
        cleaned_up_container = False
        root: Path | None = None
        final_report_path: Path | None = None
        final_summary_path: Path | None = None
        job_id = uuid4().hex
        self.run_id = job_id
        start_ns = time.time_ns()
        start_mono = time.monotonic()
        watchdog: Timer | None = None

        with _ANALYTICS_GUARD:
            _ACTIVE_ANALYTICS_JOBS[slug] = self

        try:
            self.status = "running"
            if not getattr(adapter, "supports_analytics", False):
                raise ValueError(f"Vendor '{slug}' does not support layer noise analytics.")

            raw_model_path = str((self.config.get("model") or {}).get("path") or "").strip()
            if not raw_model_path:
                raise ValueError("Select an ONNX model before running analysis.")

            root = adapter.active_config_path.parent
            self._workspace_root = root
            model_file = local_model_path(root, raw_model_path)
            inputs = inspect_inputs(model_file)
            inp_error = adapter.input_error(inputs)
            if inp_error:
                raise ValueError(inp_error)

            from app.vendors import get_vendor_adapter

            real_adapter = (
                adapter
                if isinstance(adapter, VendorAdapter)
                else get_vendor_adapter(slug)
            )
            if real_adapter is not None and hasattr(real_adapter, "apply_config_defaults"):
                real_adapter.apply_config_defaults(self.config, advanced_only=True)

            if hasattr(adapter, "config_error") and callable(adapter.config_error):
                cfg_error = adapter.config_error(self.config)
                if isinstance(cfg_error, str) and cfg_error.strip():
                    raise ValueError(cfg_error)

            # Resolve target analytics Docker image via adapter.analytics_docker_image() and verify availability
            if hasattr(adapter, "analytics_docker_image") and callable(adapter.analytics_docker_image):
                raw_analytics_img = adapter.analytics_docker_image()
                analytics_image = (
                    raw_analytics_img
                    if isinstance(raw_analytics_img, str) and raw_analytics_img.strip()
                    else adapter.docker_image()
                )
            else:
                analytics_image = adapter.docker_image()

            base_vendor_image = (
                adapter.docker_image()
                if hasattr(adapter, "docker_image") and callable(adapter.docker_image)
                else analytics_image
            )
            if (
                analytics_image == base_vendor_image
                and hasattr(adapter, "resolve_docker_image")
                and callable(adapter.resolve_docker_image)
            ):
                resolved_img = adapter.resolve_docker_image(self.config)
                target_image = resolved_img if isinstance(resolved_img, str) else analytics_image
            else:
                target_image = analytics_image
            self.target_image = target_image

            effective_checker = image_checker
            if effective_checker is None and (
                runner_factory is DockerRunner
                or check_vendor_image is not _DEFAULT_CHECK_VENDOR_IMAGE
            ):
                effective_checker = check_vendor_image
            if callable(effective_checker):
                img_err = effective_checker(target_image)
                if isinstance(img_err, str) and img_err.strip():
                    req_lbl_fn = getattr(adapter, "analytics_image_requirement_label", None)
                    req_lbl = req_lbl_fn() if callable(req_lbl_fn) else None
                    if isinstance(req_lbl, str) and req_lbl.strip():
                        raise RuntimeError(
                            f"Analytics requires {req_lbl} — install it on /install first."
                        )
                    raise RuntimeError(img_err)

            uses_local_cal = (
                real_adapter.uses_local_calibration
                if real_adapter is not None
                else True
            )
            if uses_local_cal and not _has_local_calibration_data(root, self.config):
                raise ValueError(
                    "Calibration data not found. Upload calibration images before running layer noise analysis."
                )

            final_report_path = adapter.analytics_report_path(self.config)
            if final_report_path is None or not isinstance(final_report_path, Path):
                raise ValueError(f"Vendor '{slug}' did not provide a valid analytics_report_path.")
            if not is_approved_artifact_path(final_report_path, extra_roots=(root,)):
                raise ValueError("Analytics report path is outside the approved workspace directory.")

            final_summary_path = (
                adapter.analytics_summary_path(self.config)
                if hasattr(adapter, "analytics_summary_path") and callable(adapter.analytics_summary_path)
                else None
            )
            if final_summary_path is not None and not is_approved_artifact_path(
                final_summary_path, extra_roots=(root,)
            ):
                raise ValueError("Analytics summary path is outside the approved workspace directory.")

            self._original_config = deepcopy(self.config)

            runner = runner_factory()
            self._active_runner = runner

            # Ensure no leftover background export container is still running on this workspace
            reconcile_workspace_active_run(root, runner=runner)

            if self.cancel_requested:
                self.status = "cancelled"
                self.error = "Analysis cancelled by user."
                return

            if real_adapter is not None and hasattr(real_adapter, "sync_config_with_inputs"):
                self.config = real_adapter.sync_config_with_inputs(self.config, raw_model_path, inputs)
            else:
                self.config = config_with_inputs(self.config, raw_model_path, inputs)

            job_dir = root / "output" / ".jobs" / f"analytics_{job_id}"
            job_dir.mkdir(parents=True, exist_ok=True)
            self._job_dir = job_dir

            self.config = snapshot_job_inputs(self.config, root, job_dir)

            if uses_local_cal:
                dst_cal = job_dir / "calibration"
                self.calibration_source = detect_calibration_source(dst_cal) if dst_cal.is_dir() else "uploaded"
                if (
                    real_adapter is not None
                    and (dst_cal / "images").is_dir()
                    and any(
                        p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS
                        for p in (dst_cal / "images").rglob("*")
                    )
                ):
                    real_adapter.prepare_calibration(self.config, dest_dir=dst_cal)
                if dst_cal.is_dir():
                    rel_cal = dst_cal.relative_to(root).as_posix()
                    self.config.setdefault("calibration", {})["directory"] = rel_cal
                    if (
                        isinstance(self.config.get("inputs"), dict)
                        and isinstance(self.config["inputs"].get("calibration"), dict)
                        and (dst_cal / "data.npy").is_file()
                    ):
                        self.config["inputs"]["calibration"]["mode"] = "npy"
                        self.config["inputs"]["calibration"]["path"] = f"{rel_cal}/data.npy"

            snapshot = job_dir / "config.yaml"
            save_config(self.config, str(snapshot))

            protected_jobs, _, _ = collect_protected_workspace_subdirs(
                root,
                current_job_dir=job_dir,
                current_model_dir=model_file.parent,
            )
            for warn in _prune_old_subdirs(
                root / "output" / ".jobs",
                keep=MAX_RETAINED_JOBS,
                protected=protected_jobs,
            ):
                self._append_log(f"Warning: {warn}\n")

            container_snapshot_path = Path("/workspace/cmon") / snapshot.relative_to(root)
            command = adapter.analytics_docker_command(container_snapshot_path)
            if not command:
                raise ValueError(f"Vendor '{slug}' did not provide an analytics_docker_command.")

            container_name = f"toedge-analytics-{slug}-{job_id[:8]}"
            labels = {
                "toedge.managed": "true",
                "toedge.job_kind": "analytics",
                "toedge.run_id": job_id,
                "toedge.vendor_slug": slug,
                "toedge.workspace": str(root.resolve()),
            }
            raw_volumes = (
                adapter.docker_volumes(job_dir)
                if hasattr(adapter, "docker_volumes") and callable(adapter.docker_volumes)
                else None
            )
            volumes = (
                dict(raw_volumes)
                if isinstance(raw_volumes, dict) and raw_volumes
                else {str(root): {"bind": "/workspace/cmon", "mode": "rw"}}
            )
            run_kwargs: dict[str, object] = dict(
                command=command,
                volumes=volumes,
                environment={"PYTHONUNBUFFERED": "1", "CMON_ROOT": "/workspace/cmon"},
                working_dir="/workspace/cmon",
                name=container_name,
            )
            if isinstance(runner, DockerRunner) or (getattr(runner, "supports_labels", None) is True):
                run_kwargs["labels"] = labels
            if slug == "hailo" and isinstance(runner, DockerRunner):
                run_kwargs["use_gpu"] = is_docker_gpu_available(getattr(runner, "client", None))

            resolved_digest: str | None = None
            try:
                prov = inspect_image_provenance(target_image)
                if isinstance(prov, dict):
                    digests = prov.get("repo_digests")
                    if isinstance(digests, list) and digests:
                        resolved_digest = str(digests[0])
                    elif prov.get("image_id"):
                        resolved_digest = str(prov["image_id"])
            except Exception:
                resolved_digest = None
            run_identity = build_analytics_run_identity(
                adapter,
                self._original_config,
                image_digest=resolved_digest,
            )

            self.container_id = runner.run_container(target_image, **run_kwargs)

            if self.timeout_seconds and self.timeout_seconds > 0:
                watchdog = Timer(self.timeout_seconds, self._on_deadline_expired)
                watchdog.daemon = True
                watchdog.start()

            for chunk in runner.stream_logs(self.container_id):
                decoded = (
                    chunk.decode("utf-8", errors="replace")
                    if isinstance(chunk, (bytes, bytearray))
                    else str(chunk)
                )
                self._append_log(decoded)
                if self.cancel_requested:
                    break
                if self.timeout_seconds and (time.monotonic() - start_mono) > self.timeout_seconds:
                    self._timed_out = True
                    break

            if self.cancel_requested:
                terminated = _terminate_worker_container(runner, self.container_id)
                cleaned_up_container = terminated
                if not terminated:
                    self.status = "unknown"
                    self.error = (
                        f"Cancellation requested, but could not confirm worker '{self.container_id}' stopped."
                    )
                    return
                self.status = "cancelled"
                self.error = "Analysis cancelled by user."
                return

            if self._timed_out or (self.timeout_seconds and (time.monotonic() - start_mono) > self.timeout_seconds):
                self._timed_out = True
                terminated = _terminate_worker_container(runner, self.container_id)
                cleaned_up_container = terminated
                raise TimeoutError(f"Analysis timed out after {self.timeout_seconds:.1f}s.")

            remaining_timeout = (
                max(0.1, self.timeout_seconds - (time.monotonic() - start_mono))
                if self.timeout_seconds
                else None
            )
            try:
                code = runner.wait(self.container_id, timeout=remaining_timeout)
            except TypeError:
                code = runner.wait(self.container_id)

            if self.cancel_requested:
                terminated = _terminate_worker_container(runner, self.container_id)
                cleaned_up_container = terminated
                if not terminated:
                    self.status = "unknown"
                    self.error = (
                        f"Cancellation requested, but could not confirm worker '{self.container_id}' stopped."
                    )
                    return
                self.status = "cancelled"
                self.error = "Analysis cancelled by user."
                return

            if self._timed_out:
                terminated = _terminate_worker_container(runner, self.container_id)
                cleaned_up_container = terminated
                raise TimeoutError(f"Analysis timed out after {self.timeout_seconds:.1f}s.")

            finished = True
            if code:
                raise RuntimeError(f"Analysis failed (exit code {code}). See the log for details.")

            # Promote staged report & summary from isolated per-run output dir into configured output dir
            staged_report = adapter.analytics_report_path(self.config)
            promoted_from_stage = False
            if (
                isinstance(staged_report, Path)
                and staged_report.is_file()
                and staged_report.stat().st_size > 0
            ):
                if staged_report.resolve() != final_report_path.resolve():
                    _atomic_copy_file(staged_report, final_report_path)
                    promoted_from_stage = True

            staged_summary = (
                adapter.analytics_summary_path(self.config)
                if hasattr(adapter, "analytics_summary_path") and callable(adapter.analytics_summary_path)
                else None
            )
            if (
                isinstance(staged_summary, Path)
                and isinstance(final_summary_path, Path)
                and staged_summary.is_file()
                and staged_summary.stat().st_size > 0
            ):
                if staged_summary.resolve() != final_summary_path.resolve():
                    _atomic_copy_file(staged_summary, final_summary_path)
            elif promoted_from_stage and isinstance(final_summary_path, Path) and final_summary_path.is_file():
                final_summary_path.unlink(missing_ok=True)

            if not final_report_path.is_file() or final_report_path.stat().st_size <= 0:
                raise RuntimeError(
                    "Analysis container exited 0 but did not produce analytics_report.html."
                )
            if isinstance(runner, DockerRunner) and final_report_path.stat().st_mtime_ns < start_ns:
                raise RuntimeError(
                    "Analysis container exited 0 without updating analytics_report.html."
                )

            if isinstance(final_summary_path, Path) and final_summary_path.is_file():
                try:
                    existing_summary = json.loads(final_summary_path.read_text(encoding="utf-8"))
                    if not isinstance(existing_summary, dict):
                        existing_summary = {}
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    existing_summary = {}
                existing_summary["run_identity"] = run_identity
                provenance = detect_analytics_dataset_provenance(root, self._original_config)
                if provenance.get("is_synthetic") or existing_summary.get("is_synthetic"):
                    existing_summary["is_synthetic"] = True
                    existing_summary["smoke_test_only"] = True
                    if not existing_summary.get("dataset_source"):
                        existing_summary["dataset_source"] = str(
                            provenance.get("analysis_dataset_source") or "synthetic_random"
                        )
                else:
                    existing_summary.setdefault("is_synthetic", False)
                    if not existing_summary.get("dataset_source"):
                        existing_summary["dataset_source"] = provenance.get("analysis_dataset_source")
                fd, tmp_name = tempfile.mkstemp(
                    dir=str(final_summary_path.parent),
                    prefix=".analytics_summary.",
                    suffix=".tmp",
                )
                tmp_sum = Path(tmp_name)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        json.dump(existing_summary, f, indent=2)
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(tmp_sum, final_summary_path)
                except Exception:
                    tmp_sum.unlink(missing_ok=True)
                    raise

            self.report_path = final_report_path
            self.summary_path = (
                final_summary_path
                if isinstance(final_summary_path, Path) and final_summary_path.is_file()
                else None
            )
            self.summary = load_analytics_summary(adapter, self._original_config)
            self.status = "completed"
        except Exception as exc:
            if self.cancel_requested:
                terminated = True
                if self.container_id and not cleaned_up_container:
                    terminated = _terminate_worker_container(runner, self.container_id)
                    cleaned_up_container = terminated
                if terminated:
                    self.status = "cancelled"
                    self.error = "Analysis cancelled by user."
                else:
                    self.status = "unknown"
                    self.error = (
                        f"Cancellation requested, but could not confirm worker '{self.container_id}' stopped."
                    )
            elif self._timed_out or isinstance(exc, TimeoutError):
                terminated = True
                if self.container_id and not cleaned_up_container:
                    terminated = _terminate_worker_container(runner, self.container_id)
                    cleaned_up_container = terminated
                if terminated:
                    self.status = "failed"
                    self.error = f"Analysis timed out after {self.timeout_seconds:.1f}s."
                else:
                    self.status = "unknown"
                    self.error = (
                        f"Analysis timed out after {self.timeout_seconds:.1f}s, "
                        f"and worker '{self.container_id}' could not be stopped."
                    )
            else:
                if self.container_id and not finished and not cleaned_up_container:
                    _terminate_worker_container(runner, self.container_id)
                    cleaned_up_container = True
                self.status = "failed"
                self.error = format_docker_error(exc)
        finally:
            if watchdog is not None:
                watchdog.cancel()
            with _ANALYTICS_GUARD:
                if _ACTIVE_ANALYTICS_JOBS.get(slug) is self:
                    _ACTIVE_ANALYTICS_JOBS.pop(slug, None)
            self._active_runner = None
            if root is not None and isinstance(root, Path):
                scoped_paths: list[Path] = []
                if self._job_dir is not None and self._job_dir.exists():
                    scoped_paths.append(self._job_dir)
                run_out_raw = str((self.config.get("output") or {}).get("directory") or "").strip()
                if run_out_raw:
                    try:
                        scoped_paths.append(resolve_cmon_path(root, run_out_raw))
                    except Exception:
                        pass
                if final_report_path is not None and final_report_path.parent.exists():
                    scoped_paths.append(final_report_path.parent)
                for target_p in scoped_paths:
                    normalize_workspace_ownership(target_p, reference_path=root)
            if runner is not None:
                try:
                    if finished and not cleaned_up_container and self.container_id:
                        runner.remove(self.container_id)
                except Exception as exc:
                    self._append_log(f"Could not remove stopped worker: {exc}\n")
                finally:
                    try:
                        runner.close()
                    except Exception as exc:
                        self._append_log(f"Could not close Docker client: {exc}\n")
            export_lock.release()


def run_vendor_analytics(
    adapter,
    config: dict,
    *,
    on_log: Callable[[str], None] | None = None,
    runner_factory=DockerRunner,
    image_checker: Callable[[str], str | None] | None = None,
    timeout_seconds: float | None = None,
) -> AnalyticsJob:
    """Convenience helper to instantiate and execute an `AnalyticsJob` synchronously."""
    slug = str(getattr(adapter, "slug", None) or "vendor")
    job = AnalyticsJob(
        slug,
        config,
        on_log=on_log,
        timeout_seconds=timeout_seconds,
    )
    job.start(adapter, runner_factory=runner_factory, image_checker=image_checker)
    return job
