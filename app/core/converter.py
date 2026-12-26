"""Run a snapshot of the vendor configuration in a dedicated worker container."""
from collections import deque
from copy import deepcopy
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
from threading import Lock, Timer
import time
from uuid import uuid4

from app.core.calibration_pipeline import (
    ALLOWED_IMAGE_EXTS,
    DEFAULT_SYNTHETIC_SAMPLES,
    SYNTHETIC_CALIBRATION_BADGE,
    detect_calibration_source,
    generate_synthetic_calibration_dataset,
)
from app.core.config import load_config, save_config
from app.core.docker_runner import (
    DockerRunner,
    format_docker_error,
    inspect_image_provenance,
    is_docker_gpu_available,
    normalize_workspace_ownership,
)
from app.core.file_cache import StatCache, file_stat_key, tree_stat_key
from app.core.history_db import (
    PROJECT_ROOT,
    discover_artifacts,
    format_io_details,
    list_conversions,
    record_conversion,
    stage_run_artifacts,
    summarize_settings,
)
from app.core.model_inputs import (
    config_with_inputs,
    extract_shape_hw_and_layout,
    inspect_inputs,
    local_model_path,
)
from app.core.workspace_paths import resolve_cmon_path
from app.vendors.base import VendorAdapter

logger = logging.getLogger(__name__)

_VENDOR_LOCKS_GUARD = Lock()
_VENDOR_LOCKS: dict[str, Lock] = {}
_ACTIVE_JOBS: dict[str, "ConversionJob"] = {}
MAX_RETAINED_JOBS = 10
MAX_RETAINED_MODELS = 5
DEFAULT_JOB_TIMEOUT_SECONDS = 3600.0
ACTIVE_RUN_FILENAME = ".active_run.json"


def get_export_lock(vendor_slug: str) -> Lock:
    """Return the per-vendor export lock so different vendors can export concurrently."""
    with _VENDOR_LOCKS_GUARD:
        lock = _VENDOR_LOCKS.get(vendor_slug)
        if lock is None:
            lock = Lock()
            _VENDOR_LOCKS[vendor_slug] = lock
        return lock


def is_vendor_export_running(vendor_slug: str) -> bool:
    """Return True if an active ConversionJob is currently registered and running for `vendor_slug`."""
    with _VENDOR_LOCKS_GUARD:
        job = _ACTIVE_JOBS.get(vendor_slug)
        return job is not None and job.status == "running"


def _hardlink_or_copy(src: str | Path, dst: str | Path) -> None:
    """Create a hardlink from `src` to `dst` when on the same filesystem, falling back to `shutil.copy2`."""
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        dst_path.unlink()
    try:
        os.link(src_path, dst_path)
    except OSError:
        shutil.copy2(src_path, dst_path)


def snapshot_job_inputs(config: dict, root: Path, job_dir: Path) -> dict:
    """
    Create an immutable per-job snapshot of calibration tensors/images and model scripts inside `job_dir`
    and return an updated config dict pointing to the job-scoped paths.
    """
    updated = deepcopy(config)

    # 1. Snapshot calibration directory (if present on disk)
    cal_cfg = updated.get("calibration")
    if isinstance(cal_cfg, dict) and cal_cfg.get("directory"):
        src_cal = resolve_cmon_path(root, str(cal_cfg["directory"]))
        if src_cal.is_dir():
            dst_cal = job_dir / "calibration"
            shutil.copytree(src_cal, dst_cal, copy_function=_hardlink_or_copy, dirs_exist_ok=True)
            rel_cal = dst_cal.relative_to(root).as_posix()
            cal_cfg["directory"] = rel_cal
            inputs_cfg = updated.get("inputs")
            if isinstance(inputs_cfg, dict) and isinstance(inputs_cfg.get("calibration"), dict):
                if (dst_cal / "data.npy").is_file():
                    inputs_cfg["calibration"]["path"] = (dst_cal / "data.npy").relative_to(root).as_posix()
    elif isinstance(updated.get("inputs"), dict) and isinstance(updated["inputs"].get("calibration"), dict):
        raw_cal_path = str(updated["inputs"]["calibration"].get("path") or "").strip()
        if raw_cal_path:
            src_cal_file = resolve_cmon_path(root, raw_cal_path)
            if src_cal_file.is_file():
                dst_cal_file = job_dir / "calibration" / src_cal_file.name
                _hardlink_or_copy(src_cal_file, dst_cal_file)
                updated["inputs"]["calibration"]["path"] = dst_cal_file.relative_to(root).as_posix()

    # 2. Snapshot Hailo optimize.model_script and compile.model_script (if present on disk)
    for section_key in ("optimize", "compile"):
        sec = updated.get(section_key)
        if isinstance(sec, dict) and sec.get("model_script"):
            raw_script = str(sec["model_script"]).strip()
            if raw_script:
                src_script = resolve_cmon_path(root, raw_script)
                if not src_script.is_file() and raw_script == "model_script.alls":
                    bundled_alls = PROJECT_ROOT / "vendor_containers" / "hailo" / "cmon" / "model_script.alls"
                    if bundled_alls.is_file():
                        src_script = bundled_alls
                if src_script.is_file():
                    dst_script = job_dir / f"{section_key}_{src_script.name}"
                    _hardlink_or_copy(src_script, dst_script)
                    sec["model_script"] = dst_script.relative_to(root).as_posix()

    # 3. Isolate output directory per run under <base_output_dir>/runs/<job_id>
    out_cfg = updated.setdefault("output", {})
    if isinstance(out_cfg, dict):
        base_out_raw = str(out_cfg.get("directory") or "output").strip() or "output"
        out_name = str(out_cfg.get("name") or "model").strip() or "model"
        base_out_dir = resolve_cmon_path(root, base_out_raw)
        run_out_dir = base_out_dir / "runs" / job_dir.name
        run_out_dir.mkdir(parents=True, exist_ok=True)
        try:
            run_out_rel = run_out_dir.relative_to(root.resolve()).as_posix()
        except ValueError:
            try:
                run_out_rel = run_out_dir.relative_to(root).as_posix()
            except ValueError:
                run_out_rel = str(run_out_dir)
        out_cfg["_base_directory"] = base_out_raw
        out_cfg["directory"] = run_out_rel
        outputs_cfg = updated.get("outputs")
        if isinstance(outputs_cfg, dict):
            outputs_cfg["parsed_har"] = f"{run_out_rel}/{out_name}.parsed.har"
            outputs_cfg["optimized_har"] = f"{run_out_rel}/{out_name}.optimized.har"
            outputs_cfg["hef"] = f"{run_out_rel}/{out_name}.hef"

    return updated


def collect_protected_workspace_subdirs(
    root: Path,
    *,
    current_job_dir: Path | None = None,
    current_model_dir: Path | None = None,
    db_path: Path | str | None = None,
) -> tuple[set[Path], set[Path], set[str]]:
    """
    Collect `(protected_job_dirs, protected_model_dirs, protected_model_names)` for `root`
    by inspecting active `config.yaml`, persisted `.active_run.json`, in-flight `_ACTIVE_JOBS`,
    SQLite conversion history records, and `run_manifest.json` files of retained jobs.
    """
    protected_jobs: set[Path] = set()
    protected_models: set[Path] = set()
    protected_model_names: set[str] = set()

    if current_job_dir is not None:
        protected_jobs.add(current_job_dir.resolve())
    if current_model_dir is not None:
        protected_models.add(current_model_dir.resolve())

    def _protect_model_rel(raw_rel: str | None) -> None:
        rel_str = str(raw_rel or "").strip()
        if not rel_str:
            return
        try:
            m_path = resolve_cmon_path(root, rel_str)
            models_root = (root / "models").resolve()
            m_resolved = m_path.resolve()
            rel_to_models = m_resolved.relative_to(models_root)
            if rel_to_models.parts:
                protected_models.add((models_root / rel_to_models.parts[0]).resolve())
            else:
                protected_models.add(m_resolved.parent)
        except Exception:
            pass
        base_name = Path(rel_str.replace("\\", "/")).name
        if base_name:
            protected_model_names.add(base_name)

    # 1. Active config.yaml on disk
    active_cfg_path = root / "config.yaml"
    if active_cfg_path.is_file():
        try:
            active_cfg = load_config(active_cfg_path)
            _protect_model_rel((active_cfg.get("model") or {}).get("path"))
            _protect_model_rel((active_cfg.get("inputs") or {}).get("onnx"))
        except Exception:
            pass

    # 2. Persisted .active_run.json
    active_state = read_active_run_state(root)
    if isinstance(active_state, dict):
        jdir = active_state.get("job_dir")
        if jdir:
            protected_jobs.add(Path(jdir).resolve())
        rid = str(active_state.get("run_id") or "").strip()
        if rid:
            protected_jobs.add((root / "output" / ".jobs" / rid).resolve())

    # 3. In-memory active jobs (export and analytics)
    with _VENDOR_LOCKS_GUARD:
        active_jobs_list: list[object] = list(_ACTIVE_JOBS.values())
    try:
        from app.core.analytics import list_active_analytics_jobs

        active_jobs_list.extend(list_active_analytics_jobs())
    except Exception:
        pass
    for job in active_jobs_list:
        job_dir_attr = getattr(job, "_job_dir", None)
        if isinstance(job_dir_attr, Path):
            protected_jobs.add(job_dir_attr.resolve())
        job_run_id = getattr(job, "run_id", None)
        if job_run_id:
            protected_jobs.add((root / "output" / ".jobs" / str(job_run_id)).resolve())
            protected_jobs.add((root / "output" / ".jobs" / f"analytics_{job_run_id}").resolve())
        job_cfg = getattr(job, "config", None)
        if isinstance(job_cfg, dict):
            _protect_model_rel((job_cfg.get("model") or {}).get("path"))

    # 4. SQLite history records
    eff_db = db_path
    if eff_db is None:
        try:
            root.resolve().relative_to(PROJECT_ROOT.resolve())
            eff_db = None
        except ValueError:
            eff_db = None if os.environ.get("TOEDGE_HISTORY_DB") else (root / "history.db")

    jobs_root = root / "output" / ".jobs"
    try:
        if eff_db is None or Path(eff_db).is_file():
            records = list_conversions(db_path=eff_db)
            for rec in records:
                rid = str(rec.get("id") or "").strip()
                if rid:
                    j_candidate = (jobs_root / rid).resolve()
                    protected_jobs.add(j_candidate)
                orig_name = str(rec.get("original_model_name") or "").strip()
                if orig_name and orig_name != "—":
                    protected_model_names.add(orig_name)
    except Exception:
        pass

    # 5. Any protected job directory's config.yaml or run_manifest.json model path
    for jpath in list(protected_jobs):
        manifest_file = jpath / "run_manifest.json"
        if manifest_file.is_file():
            try:
                mdata = json.loads(manifest_file.read_text(encoding="utf-8"))
                if isinstance(mdata, dict):
                    _protect_model_rel((mdata.get("inputs") or {}).get("model_path"))
            except Exception:
                pass
        jcfg_file = jpath / "config.yaml"
        if jcfg_file.is_file():
            try:
                jcfg = load_config(jcfg_file)
                _protect_model_rel((jcfg.get("model") or {}).get("path"))
            except Exception:
                pass

    # 6. Any model subdir containing a file whose basename is referenced by history or active config
    models_root = root / "models"
    if models_root.is_dir() and protected_model_names:
        for sub in models_root.iterdir():
            if not sub.is_dir():
                continue
            try:
                if any((sub / name).is_file() for name in protected_model_names):
                    protected_models.add(sub.resolve())
            except OSError:
                pass

    return protected_jobs, protected_models, protected_model_names


def _prune_old_subdirs(
    parent: Path,
    keep: int,
    protected: set[Path] | None = None,
) -> list[str]:
    """
    Keep the `keep` newest unreferenced subdirectories (plus all `protected` paths)
    and remove older unreferenced subdirectories, returning a list of any cleanup warnings.
    """
    warnings: list[str] = []
    if not parent.is_dir():
        return warnings
    protected_resolved = {p.resolve() for p in (protected or set())}
    subdirs = sorted(
        (d for d in parent.iterdir() if d.is_dir()),
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    retained_unprotected = 0
    for d in subdirs:
        if d.resolve() in protected_resolved:
            continue
        retained_unprotected += 1
        if retained_unprotected > keep:
            try:
                shutil.rmtree(d)
            except OSError as exc:
                warnings.append(f"Could not prune old directory '{d}': {exc}")
    return warnings


_FILE_SHA_CACHE: StatCache[str | None] = StatCache(maxsize=256)
_DIR_SHA_CACHE: StatCache[str | None] = StatCache(maxsize=32)


def _compute_file_sha256(path: Path | None) -> str | None:
    """SHA-256 of `path`, cached by file metadata so unchanged models are not re-read on every UI change."""
    if path is None or not path.is_file():
        return None
    return _FILE_SHA_CACHE.get_or_compute(file_stat_key(path), lambda: _hash_file_uncached(path))


def _hash_file_uncached(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _compute_dir_sha256(directory: Path | None) -> str | None:
    """SHA-256 over relative paths and contents of every file under `directory`, cached by metadata."""
    if directory is None or not directory.is_dir():
        return None
    return _DIR_SHA_CACHE.get_or_compute(tree_stat_key(directory), lambda: _hash_dir_uncached(directory))


def _hash_dir_uncached(directory: Path) -> str | None:
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    if not files:
        return None
    digest = hashlib.sha256()
    for p in files:
        rel = p.relative_to(directory).as_posix().encode("utf-8")
        digest.update(rel + b"\0")
        with p.open("rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
    return digest.hexdigest()


def _get_git_revision(repo_root: Path = PROJECT_ROOT) -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=2,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return None


def build_run_manifest(
    *,
    run_id: str,
    vendor_slug: str,
    status: str,
    effective_config: dict,
    model_file: Path | None,
    root: Path | None,
    image_provenance: dict,
    artifact_name: str,
    artifact_paths: list[str],
    latency_ms: float | None,
    fps: float | None,
    metric_source: str | None = None,
    metric_meta: dict | None = None,
    calibration_source: str | None = None,
    requested_settings: dict | None = None,
    effective_settings: dict | None = None,
    preflight_env: dict | None = None,
) -> dict:
    """Construct a per-run provenance manifest capturing toolchain, input hashes, and effective config."""
    cal_sha = None
    script_sha = None
    resolved_cal_source = str(calibration_source).strip().lower() if calibration_source else None
    if root is not None:
        cal_raw = str((effective_config.get("calibration") or {}).get("directory") or "").strip()
        if cal_raw:
            try:
                cal_path = resolve_cmon_path(root, cal_raw)
                cal_sha = _compute_dir_sha256(cal_path)
                if resolved_cal_source is None:
                    detected = detect_calibration_source(cal_path)
                    if detected in ("uploaded", "synthetic"):
                        resolved_cal_source = detected
            except Exception:
                pass
        opt_script = str((effective_config.get("optimize") or {}).get("model_script") or "").strip()
        if opt_script:
            try:
                script_sha = _compute_file_sha256(resolve_cmon_path(root, opt_script))
            except Exception:
                pass

    if resolved_cal_source is None:
        from app.vendors import get_vendor_adapter

        adp = get_vendor_adapter(vendor_slug)
        if adp is not None and not adp.uses_local_calibration:
            resolved_cal_source = "not_required"
        else:
            resolved_cal_source = "none"

    manifest = {
        "run_id": run_id,
        "vendor_slug": vendor_slug,
        "status": status,
        "recorded_at_unix": time.time(),
        "git_revision": _get_git_revision(),
        "docker": image_provenance,
        "calibration_source": resolved_cal_source,
        "inputs": {
            "model_path": str((effective_config.get("model") or {}).get("path") or ""),
            "model_sha256": _compute_file_sha256(model_file),
            "calibration_sha256": cal_sha,
            "calibration_source": resolved_cal_source,
            "model_script_sha256": script_sha,
        },
        "effective_config": effective_config,
        "outputs": {
            "artifact_name": artifact_name,
            "artifact_paths": list(artifact_paths),
            "latency_ms": latency_ms,
            "fps": fps,
            "metric_source": metric_source,
            "metric_meta": dict(metric_meta) if isinstance(metric_meta, dict) else {},
        },
    }
    if resolved_cal_source == "synthetic":
        manifest["accuracy_validated"] = False
        manifest["synthetic_calibration_warning"] = SYNTHETIC_CALIBRATION_BADGE
    if requested_settings is not None:
        manifest["requested_settings"] = dict(requested_settings)
    if effective_settings is not None:
        manifest["effective_settings"] = dict(effective_settings)
    if preflight_env is not None:
        manifest["preflight_env"] = dict(preflight_env)
    return manifest


_METRIC_MARKER = "_METRICS"


def extract_performance_details(logs) -> dict:
    """
    Parse structured performance metrics and provenance from worker stdout logs.

    Recognizes `QAIHUB_METRICS:`, `HAILO_METRICS:`, and `TOEDGE_METRICS:` lines with
    `latency_ms=<num|na> fps=<num|na>` and optional key=value tokens (`source=estimated|measured`,
    `device=...`, `runtime=...`). Keeps missing latency or FPS as `None` rather than inventing values.
    """
    text = "".join(logs) if not isinstance(logs, str) else logs
    json_matches = list(re.finditer(r"HAILO_METRICS_JSON:\s*(\{[^\r\n]+\})", text))
    if json_matches:
        try:
            payload_obj = json.loads(json_matches[-1].group(1))
        except json.JSONDecodeError:
            payload_obj = None
        if isinstance(payload_obj, dict):
            def _num(raw: object) -> float | None:
                if isinstance(raw, bool) or raw is None:
                    return None
                try:
                    val = float(raw)
                    return val if val > 0 else None
                except (TypeError, ValueError):
                    return None

            lat_j = _num(payload_obj.get("latency_ms"))
            fps_j = _num(payload_obj.get("fps"))
            src_j = str(payload_obj.get("source") or "").strip().lower() or (
                "compiler_estimate" if (lat_j is not None or fps_j is not None) else "unavailable"
            )
            meta_j: dict[str, object] = {
                "source": src_j,
                "units": {"latency": "ms", "throughput": "fps"},
            }
            for k in (
                "device",
                "runtime",
                "runtime_data_attempted",
                "runtime_data_used",
                "fallback_reason",
                "unavailable_reason",
                "measurement_scope",
                "measurement_scope_note",
            ):
                if k in payload_obj and payload_obj[k] is not None:
                    meta_j[k] = (
                        str(payload_obj[k]).replace("_", " ")
                        if k == "device"
                        else payload_obj[k]
                    )
            meta_j.setdefault("measurement_scope", "model_device_only")
            meta_j.setdefault(
                "measurement_scope_note",
                "Model/device inference only — excludes camera capture, host preprocessing, host-device transfer, and post-processing.",
            )
            return {
                "latency_ms": lat_j,
                "fps": fps_j,
                "metric_source": src_j,
                "metric_meta": meta_j,
            }

    matches = list(
        re.finditer(
            r"(TOEDGE_METRICS|QAIHUB_METRICS|HAILO_METRICS):\s*([^\r\n]+)",
            text,
        )
    )
    if not matches:
        return {
            "latency_ms": None,
            "fps": None,
            "metric_source": None,
            "metric_meta": {},
        }
    prefix, payload = matches[-1].group(1), matches[-1].group(2)
    tokens: dict[str, str] = {}
    for kv in re.finditer(r"([a-zA-Z0-9_]+)=([^\s]+)", payload):
        tokens[kv.group(1).lower()] = kv.group(2).strip()

    def _parse_num(raw: str | None) -> float | None:
        if not raw or raw.lower() in ("na", "none", "null", "-"):
            return None
        try:
            val = float(raw)
            return val if val > 0 else None
        except ValueError:
            return None

    latency_ms = _parse_num(tokens.get("latency_ms"))
    fps = _parse_num(tokens.get("fps"))
    default_source = (
        "hardware_measured"
        if prefix == "QAIHUB_METRICS"
        else "compiler_estimate"
        if prefix == "HAILO_METRICS"
        else "compiler_estimate"
    )
    source = tokens.get("source") or (default_source if (latency_ms is not None or fps is not None) else None)
    meta: dict[str, object] = {}
    if source:
        meta["source"] = source
        meta["units"] = {"latency": "ms", "throughput": "fps"}
        meta["measurement_scope"] = tokens.get("measurement_scope") or "model_device_only"
        meta["measurement_scope_note"] = (
            "Model/device inference only — excludes camera capture, host preprocessing, "
            "host-device transfer, and post-processing."
        )
    for extra_key in ("device", "runtime", "batch", "context_count"):
        if extra_key in tokens:
            meta[extra_key] = tokens[extra_key].replace("_", " ") if extra_key == "device" else tokens[extra_key]

    return {
        "latency_ms": latency_ms,
        "fps": fps,
        "metric_source": source,
        "metric_meta": meta,
    }


def extract_performance_metrics(logs) -> tuple[float | None, float | None]:
    """Parse `(latency_ms, fps)` from worker stdout logs (`QAIHUB_METRICS:`, `HAILO_METRICS:`, or `TOEDGE_METRICS:`)."""
    details = extract_performance_details(logs)
    return details["latency_ms"], details["fps"]


def active_run_file_path(root: Path) -> Path:
    """Return the path to the persisted active-run state file for a vendor workspace."""
    return Path(root) / "output" / ACTIVE_RUN_FILENAME


def write_active_run_state(root: Path, state: dict) -> Path:
    """Atomically persist active run metadata (`run_id`, `vendor_slug`, `container_id`, `status`, paths)."""
    target = active_run_file_path(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{ACTIVE_RUN_FILENAME}.{uuid4().hex}.tmp"
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(target)
    job_dir_str = state.get("job_dir")
    if job_dir_str:
        job_state_path = Path(job_dir_str) / "run_state.json"
        if job_state_path.parent.is_dir():
            job_state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return target


def read_active_run_state(root: Path) -> dict | None:
    """Read the persisted active-run state dict for `root`, or None if no active/unreconciled run exists."""
    target = active_run_file_path(root)
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def clear_active_run_state(root: Path | None, expected_run_id: str | None = None) -> None:
    """Remove `.active_run.json` from `root` (if it matches `expected_run_id` when specified)."""
    if root is None or not isinstance(root, Path):
        return
    target = active_run_file_path(root)
    if not target.is_file():
        return
    if expected_run_id is not None:
        current = read_active_run_state(root)
        if current and current.get("run_id") not in (None, expected_run_id):
            return
    try:
        target.unlink()
    except OSError:
        pass


def _terminate_worker_container(runner, container_id: str | None) -> bool:
    """Stop and remove `container_id` via `runner`, returning True only if stop or remove succeeded (or container is not_found)."""
    if not runner or not container_id:
        return False
    stopped = False
    removed = False
    if hasattr(runner, "stop") and callable(runner.stop):
        try:
            runner.stop(container_id)
            stopped = True
        except Exception as exc:
            if "not found" in str(exc).lower() or "no such container" in str(exc).lower():
                stopped = True
    if hasattr(runner, "remove") and callable(runner.remove):
        try:
            runner.remove(container_id)
            removed = True
        except Exception as exc:
            if "not found" in str(exc).lower() or "no such container" in str(exc).lower():
                removed = True
    if stopped or removed:
        return True
    if hasattr(runner, "container_status") and callable(runner.container_status):
        try:
            c_status, _ = runner.container_status(container_id)
            if c_status in ("exited", "dead", "not_found"):
                return True
        except Exception:
            pass
    return False


def _finalize_reconciled_run(root: Path, state: dict, exit_code: int | None) -> None:
    """Stage artifacts, write run_manifest.json, and record a history row for a recovered worker run."""
    run_id = str(state.get("run_id") or "").strip()
    if not run_id:
        return
    vendor_slug = str(state.get("vendor_slug") or "vendor").strip()
    job_dir_str = state.get("job_dir")
    job_dir = Path(job_dir_str) if job_dir_str else (root / "output" / ".jobs" / run_id)
    cfg: dict = {}
    if (job_dir / "config.yaml").is_file():
        try:
            cfg = load_config(job_dir / "config.yaml")
        except Exception:
            cfg = {}
    if not cfg and isinstance(state.get("effective_config"), dict):
        cfg = dict(state["effective_config"])

    from app.vendors import get_vendor_adapter

    adapter = get_vendor_adapter(vendor_slug)
    vendor_name = (
        adapter.card_title
        if adapter is not None
        else str(state.get("vendor_name") or vendor_slug.capitalize())
    )

    raw_model_path = str((cfg.get("model") or {}).get("path") or state.get("model_path") or "").strip()
    model_file = None
    if raw_model_path:
        try:
            candidate = resolve_cmon_path(root, raw_model_path)
            if candidate.is_file():
                model_file = candidate
        except Exception:
            pass

    base_out_raw = str((cfg.get("output") or {}).get("_base_directory") or "output")
    artifact_name = "—"
    artifact_paths: list[str] = []
    status = "completed" if exit_code == 0 else "failed"
    if status == "completed":
        try:
            artifact_name, artifact_paths = stage_run_artifacts(
                vendor_slug,
                root,
                cfg,
                run_id,
                base_out_dir_raw=base_out_raw,
                min_mtime_ns=None,
                allow_preexisting_fallback=True,
            )
            if not artifact_paths:
                status = "failed"
                artifact_name = "—"
        except Exception:
            status = "failed"
            artifact_name = "—"
            artifact_paths = []

    state["status"] = status
    state["artifact_name"] = artifact_name
    state["artifact_paths"] = artifact_paths

    try:
        root.resolve().relative_to(PROJECT_ROOT.resolve())
        db_path = None
    except ValueError:
        db_path = None if os.environ.get("TOEDGE_HISTORY_DB") else (root / "history.db")

    cal_source_rec = str(state.get("calibration_source") or "").strip().lower() or None
    if cal_source_rec is None and (job_dir / "calibration").is_dir():
        detected = detect_calibration_source(job_dir / "calibration")
        if detected in ("uploaded", "synthetic"):
            cal_source_rec = detected

    if job_dir.is_dir():
        try:
            manifest = build_run_manifest(
                run_id=run_id,
                vendor_slug=vendor_slug,
                status=status,
                effective_config=cfg,
                model_file=model_file,
                root=root,
                image_provenance=state.get("image_provenance") or {"image": "", "image_id": None, "repo_digests": [], "labels": {}, "sdk_version": None},
                artifact_name=artifact_name,
                artifact_paths=artifact_paths,
                latency_ms=None,
                fps=None,
                calibration_source=cal_source_rec,
            )
            (job_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        except Exception:
            pass

    try:
        original_model_name = Path(raw_model_path).name if raw_model_path else "—"
        io_details = format_io_details(model_file, (cfg.get("model") or {}).get("inputs"))
        settings_summary = summarize_settings(vendor_slug, cfg)
        recipe_json_str: str | None = None
        try:
            from app.services.recipes import build_recipe
            adp = get_vendor_adapter(vendor_slug)
            if adp is not None:
                recipe_json_str = json.dumps(build_recipe(adp, cfg))
        except Exception:
            recipe_json_str = None
        record_conversion(
            run_id=run_id,
            vendor_slug=vendor_slug,
            vendor_name=vendor_name,
            original_model_name=original_model_name,
            io_details=io_details,
            settings_summary=settings_summary,
            status=status,
            artifact_name=artifact_name,
            artifact_paths=artifact_paths,
            calibration_source=cal_source_rec,
            recipe_json=recipe_json_str,
            db_path=db_path,
        )
    except Exception:
        logger.exception("Could not record history for reconciled %s run %s", vendor_slug, run_id)


_LIVE_CONTAINER_STATES = ("running", "restarting", "paused", "created")


def _safe_container_status(runner, container_id: str) -> tuple[str, int | None]:
    """Return `(status, exit_code)` for `container_id`, or `("unknown", None)` when Docker cannot tell."""
    status_fn = getattr(runner, "container_status", None)
    if not callable(status_fn):
        return "unknown", None
    try:
        c_status, exit_code = status_fn(container_id)
    except Exception:
        return "unknown", None
    return str(c_status), exit_code


def reconcile_workspace_active_run(
    root: Path,
    runner=None,
    runner_factory=DockerRunner,
    *,
    force_cancel: bool = False,
    finalize_exited_on_cancel: bool = False,
) -> dict | None:
    """
    Reconcile any persisted `.active_run.json` in `root`.

    - If `force_cancel=True`, stops and removes the owned container and clears `.active_run.json`
      only when container termination is confirmed (failing closed if Docker/stop fails).
      With `finalize_exited_on_cancel=True`, a worker that has already exited is finalized
      (artifacts staged, history recorded) instead of being discarded as cancelled.
    - If the container has already exited (`exited`, `dead`, `not_found`), removes the container,
      stages artifacts, writes `run_manifest.json`, records history, and clears `.active_run.json`.
    - If the container is still `running` (or its status cannot be verified because Docker is
      unreachable), raises `RuntimeError` to prevent an unsafe retry collision on the same workspace.
    """
    state = read_active_run_state(root)
    if not state:
        return None

    run_id = str(state.get("run_id") or "unknown")
    vendor_slug = str(state.get("vendor_slug") or "vendor")
    container_id = state.get("container_id")
    owns_runner = False
    active_runner = runner

    try:
        if active_runner is None:
            active_runner = runner_factory()
            owns_runner = True

        if force_cancel and finalize_exited_on_cancel and container_id:
            c_status, exit_code = _safe_container_status(active_runner, container_id)
            if c_status in ("exited", "dead"):
                try:
                    active_runner.remove(container_id)
                except Exception:
                    pass
                _finalize_reconciled_run(root, state, exit_code)
                clear_active_run_state(root, expected_run_id=run_id)
                return state

        if force_cancel:
            if container_id:
                terminated = _terminate_worker_container(active_runner, container_id)
                if not terminated:
                    state["status"] = "unknown"
                    state["error"] = f"Failed to stop or remove worker container '{container_id}'."
                    write_active_run_state(root, state)
                    raise RuntimeError(
                        f"Could not stop worker container '{container_id}' (run {run_id[:8]}). "
                        "Active run state preserved to prevent an unsafe retry collision."
                    )
            clear_active_run_state(root, expected_run_id=run_id)
            state["status"] = "cancelled"
            return state

        if not container_id:
            clear_active_run_state(root, expected_run_id=run_id)
            return state

        if hasattr(active_runner, "container_status") and callable(active_runner.container_status):
            c_status, exit_code = active_runner.container_status(container_id)
        else:
            c_status, exit_code = "not_found", 0

        if c_status in _LIVE_CONTAINER_STATES:
            raise RuntimeError(
                f"Previous {vendor_slug} worker container '{container_id}' (run {run_id[:8]}) is still running. "
                "Wait for it to finish or cancel it before starting a new export."
            )

        if c_status in ("exited", "dead"):
            try:
                active_runner.remove(container_id)
            except Exception:
                pass
            _finalize_reconciled_run(root, state, exit_code)
            clear_active_run_state(root, expected_run_id=run_id)
            return state

        if c_status == "not_found":
            # A vanished container has no confirmed exit code, so it is recorded as failed
            _finalize_reconciled_run(root, state, 1)
            clear_active_run_state(root, expected_run_id=run_id)
            state["status"] = "reaped"
            return state

        raise RuntimeError(
            f"Cannot verify status of previous {vendor_slug} worker '{container_id}' (run {run_id[:8]}, status={c_status!r}). "
            "Reconcile or cancel the active job before retrying."
        )
    except RuntimeError:
        raise
    except Exception as exc:
        state["status"] = "unknown"
        state["error"] = format_docker_error(exc)
        write_active_run_state(root, state)
        raise RuntimeError(
            f"Cannot verify or stop previous {vendor_slug} worker '{container_id}' (run {run_id[:8]}): "
            f"{format_docker_error(exc)}. Reconcile or cancel the active job before retrying."
        ) from exc
    finally:
        if owns_runner and active_runner is not None:
            try:
                active_runner.close()
            except Exception:
                pass


def cancel_active_workspace_run(
    root: Path,
    runner_factory=DockerRunner,
    *,
    vendor_slug: str | None = None,
) -> dict | None:
    """Force-cancel and clean up only the active or unknown run belonging to `root` (or `vendor_slug`)."""
    root_resolved = Path(root).resolve()
    state = read_active_run_state(root)
    target_slug = vendor_slug or (str(state.get("vendor_slug") or "").strip() if isinstance(state, dict) else "")
    target_run_id = str(state.get("run_id") or "").strip() if isinstance(state, dict) else ""

    matching_jobs: list[object] = []
    with _VENDOR_LOCKS_GUARD:
        for slug, job in list(_ACTIVE_JOBS.items()):
            job_root = job._workspace_root.resolve() if isinstance(job._workspace_root, Path) else None
            if (
                (job_root is not None and job_root == root_resolved)
                or (target_slug and slug == target_slug)
                or (target_run_id and job.run_id == target_run_id)
            ):
                matching_jobs.append(job)

    try:
        from app.core.analytics import list_active_analytics_jobs

        for ajob in list_active_analytics_jobs():
            ajob_root = ajob._workspace_root.resolve() if isinstance(ajob._workspace_root, Path) else None
            if (
                (ajob_root is not None and ajob_root == root_resolved)
                or (target_slug and ajob.vendor_slug == target_slug)
                or (target_run_id and ajob.run_id == target_run_id)
            ):
                matching_jobs.append(ajob)
    except Exception:
        pass

    for job in matching_jobs:
        job.cancel(runner_factory=runner_factory)

    # With no in-process job owning the run (e.g. after a UI restart), a worker that already
    # finished must be finalized rather than silently dropped.
    return reconcile_workspace_active_run(
        root,
        runner_factory=runner_factory,
        force_cancel=True,
        finalize_exited_on_cancel=not matching_jobs,
    )


def reconcile_all_active_runs(runner_factory=DockerRunner) -> list[dict]:
    """Scan all vendor workspaces on startup and reconcile any leftover `.active_run.json` records."""
    reconciled: list[dict] = []
    vc_dir = PROJECT_ROOT / "vendor_containers"
    if not vc_dir.is_dir():
        return reconciled
    for cmon_dir in sorted(vc_dir.glob("*/cmon")):
        if not active_run_file_path(cmon_dir).is_file():
            continue
        try:
            res = reconcile_workspace_active_run(cmon_dir, runner_factory=runner_factory, force_cancel=False)
            if res:
                reconciled.append(res)
        except Exception:
            state = read_active_run_state(cmon_dir)
            if state:
                reconciled.append(state)
    return reconciled


def reconcile_orphaned_runs(runner_factory=DockerRunner) -> list[dict]:
    """
    Finalize persisted runs whose worker has exited and that no in-process job owns.

    Runs that were still running when the UI restarted are otherwise never finalized. Holding the
    vendor's export lock (non-blocking) guarantees no `ConversionJob`/`AnalyticsJob` is mid-flight,
    so this never races a job that finalizes its own run. Live workers are left untouched.
    """
    finalized: list[dict] = []
    vc_dir = PROJECT_ROOT / "vendor_containers"
    if not vc_dir.is_dir():
        return finalized
    for cmon_dir in sorted(vc_dir.glob("*/cmon")):
        if not active_run_file_path(cmon_dir).is_file():
            continue
        state = read_active_run_state(cmon_dir)
        slug = str((state or {}).get("vendor_slug") or "").strip()
        if not slug:
            continue
        lock = get_export_lock(slug)
        if not lock.acquire(blocking=False):
            continue
        try:
            res = reconcile_workspace_active_run(cmon_dir, runner_factory=runner_factory)
            if res:
                finalized.append(res)
        except RuntimeError:
            continue  # still running or Docker unreachable: try again on the next tick
        finally:
            lock.release()
    return finalized


def shutdown_active_jobs(runner_factory=DockerRunner) -> list[str]:
    """Stop and remove all currently running owned worker containers on application shutdown."""
    cancelled_ids: list[str] = []
    with _VENDOR_LOCKS_GUARD:
        jobs: list[object] = list(_ACTIVE_JOBS.values())
    try:
        from app.core.analytics import list_active_analytics_jobs

        jobs.extend(list_active_analytics_jobs())
    except Exception:
        pass
    for job in jobs:
        if job.cancel(runner_factory=runner_factory) and getattr(job, "run_id", None):
            cancelled_ids.append(str(job.run_id))

    vc_dir = PROJECT_ROOT / "vendor_containers"
    if vc_dir.is_dir():
        for cmon_dir in sorted(vc_dir.glob("*/cmon")):
            if active_run_file_path(cmon_dir).is_file():
                try:
                    res = reconcile_workspace_active_run(cmon_dir, runner_factory=runner_factory, force_cancel=True)
                    if res and res.get("run_id") and res["run_id"] not in cancelled_ids:
                        cancelled_ids.append(str(res["run_id"]))
                except Exception:
                    pass
    return cancelled_ids


class ConversionJob:
    def __init__(self, vendor_slug: str, config: dict, timeout_seconds: float | None = None):
        self.vendor_slug = vendor_slug
        self.config = deepcopy(config)
        self.status = 'pending'
        self.logs = deque(maxlen=1000)
        # Metric marker lines are kept outside the bounded log deque so long runs never lose them.
        self._metric_lines: list[str] = []
        self._partial_line = ''
        self.error = None
        self.container_id = None
        self.run_id: str | None = None
        self.latency_ms: float | None = None
        self.fps: float | None = None
        self.metric_source: str | None = None
        self.metric_meta: dict = {}
        self.calibration_source: str | None = None
        self.cancel_requested: bool = False
        self._timed_out: bool = False
        self._active_runner = None
        self._workspace_root: Path | None = None
        self._job_dir: Path | None = None
        self._image_provenance: dict = {}
        self._staged_artifact_name: str = '—'
        self._staged_artifact_paths: list[str] = []

        if timeout_seconds is not None:
            self.timeout_seconds = float(timeout_seconds)
        elif self.config.get('timeout_seconds') is not None:
            self.timeout_seconds = float(self.config['timeout_seconds'])
        elif (os.environ.get('TOEDGE_JOB_TIMEOUT_SECONDS') or '').strip():
            self.timeout_seconds = float(os.environ['TOEDGE_JOB_TIMEOUT_SECONDS'])
        else:
            self.timeout_seconds = DEFAULT_JOB_TIMEOUT_SECONDS

    def cancel(self, runner_factory=DockerRunner) -> bool:
        """Request cancellation of this job and stop/remove its worker container if running."""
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
                self.status = 'unknown'
                self.error = f"Cancellation requested, but could not confirm worker '{cid}' stopped."
                if self._workspace_root is not None:
                    state = read_active_run_state(self._workspace_root) or {
                        'run_id': self.run_id,
                        'vendor_slug': self.vendor_slug,
                        'container_id': cid,
                        'workspace_root': str(self._workspace_root.resolve()),
                    }
                    state['status'] = 'unknown'
                    state['error'] = self.error
                    write_active_run_state(self._workspace_root, state)
                return False
            if self.status in ('pending', 'running', 'unknown'):
                self.status = 'cancelled'
                self.error = 'Export cancelled by user.'
            if self._workspace_root is not None:
                clear_active_run_state(self._workspace_root, expected_run_id=self.run_id)
            return True
        finally:
            if owns_runner and runner is not None:
                try:
                    runner.close()
                except Exception:
                    pass

    def _on_deadline_expired(self) -> None:
        """Watchdog callback invoked when the job exceeds `self.timeout_seconds`."""
        self._timed_out = True
        if self.container_id and self._active_runner is not None:
            _terminate_worker_container(self._active_runner, self.container_id)

    def start(self, adapter, runner_factory=DockerRunner):
        export_lock = get_export_lock(self.vendor_slug)
        if not export_lock.acquire(blocking=False):
            self.status = 'failed'
            self.error = f'Another {self.vendor_slug} export is running. Wait for it to finish.'
            return
        runner = None
        finished = False
        cleaned_up_container = False
        root = None
        model_file = None
        inputs = None
        job_id = uuid4().hex
        self.run_id = job_id
        start_ns = time.time_ns()
        start_mono = time.monotonic()
        watchdog: Timer | None = None
        with _VENDOR_LOCKS_GUARD:
            _ACTIVE_JOBS[self.vendor_slug] = self
        try:
            self.status = 'running'
            if not str(self.config.get('model', {}).get('path', '')).strip():
                raise ValueError('Enter a model path before exporting.')
            root = adapter.active_config_path.parent
            self._workspace_root = root
            model_file = local_model_path(root, self.config['model']['path'])
            inputs = inspect_inputs(model_file)
            error = adapter.input_error(inputs)
            if error:
                raise ValueError(error)

            from app.vendors import get_vendor_adapter

            real_adapter = (
                adapter
                if isinstance(adapter, VendorAdapter)
                else get_vendor_adapter(self.vendor_slug)
            )
            if real_adapter is not None and hasattr(real_adapter, 'apply_config_defaults'):
                real_adapter.apply_config_defaults(self.config, advanced_only=True)

            if hasattr(adapter, 'config_error') and callable(adapter.config_error):
                cfg_error = adapter.config_error(self.config)
                if isinstance(cfg_error, str) and cfg_error.strip():
                    raise ValueError(cfg_error)
            runner = runner_factory()
            self._active_runner = runner

            # Reconcile any leftover active/unknown worker on this workspace before modifying job state
            reconcile_workspace_active_run(root, runner=runner)

            if self.cancel_requested:
                self.status = 'cancelled'
                self.error = 'Export cancelled by user.'
                return

            self.config = config_with_inputs(self.config, self.config['model']['path'], inputs)
            job_dir = root / 'output' / '.jobs' / job_id
            job_dir.mkdir(parents=True)
            self._job_dir = job_dir

            uses_local_cal = (
                real_adapter.uses_local_calibration
                if real_adapter is not None
                else (self.vendor_slug in ('qualcomm', 'hailo', 'nxp', 'deepx', 'axelera'))
            )

            cal_source: str = 'none'
            if uses_local_cal:
                raw_cal_dir = (
                    str((self.config.get('calibration') or {}).get('directory') or 'calibration/').strip()
                    or 'calibration/'
                )
                src_cal = resolve_cmon_path(root, raw_cal_dir)
                cal_source = detect_calibration_source(src_cal)
                if (
                    cal_source != 'uploaded'
                    and isinstance(self.config.get('inputs'), dict)
                    and isinstance(self.config['inputs'].get('calibration'), dict)
                ):
                    raw_cal_path = str(self.config['inputs']['calibration'].get('path') or '').strip()
                    if raw_cal_path:
                        src_cal_file = resolve_cmon_path(root, raw_cal_path)
                        if (
                            src_cal_file.is_file()
                            and src_cal_file.stat().st_size > 0
                            and detect_calibration_source(src_cal_file.parent) != 'synthetic'
                        ):
                            cal_source = 'uploaded'

            self.config = snapshot_job_inputs(self.config, root, job_dir)

            if uses_local_cal:
                dst_cal = job_dir / 'calibration'
                if cal_source == 'uploaded':
                    self.calibration_source = 'uploaded'
                    if (
                        real_adapter is not None
                        and (dst_cal / 'images').is_dir()
                        and any(
                            p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS
                            for p in (dst_cal / 'images').rglob('*')
                        )
                    ):
                        real_adapter.prepare_calibration(self.config, dest_dir=dst_cal)
                    if dst_cal.is_dir():
                        rel_cal = dst_cal.relative_to(root).as_posix()
                        self.config.setdefault('calibration', {})['directory'] = rel_cal
                        if self.vendor_slug == 'hailo' and (dst_cal / 'data.npy').is_file():
                            inputs_cal = self.config.setdefault('inputs', {}).setdefault('calibration', {})
                            inputs_cal['mode'] = 'npy'
                            inputs_cal['path'] = f'{rel_cal}/data.npy'
                else:
                    if dst_cal.is_dir():
                        shutil.rmtree(dst_cal)
                    cal_fmt = (
                        real_adapter.calibration_format
                        if real_adapter is not None
                        else ('stacked_nhwc_uint8' if self.vendor_slug == 'hailo' else 'individual_nchw_float')
                    )
                    write_pngs = (
                        real_adapter.requires_calibration_pngs
                        if real_adapter is not None
                        else (self.vendor_slug == 'deepx')
                    )
                    max_samples = real_adapter.max_calibration_samples if real_adapter is not None else 1024
                    use_num = getattr(real_adapter, 'synthetic_calibration_uses_num_samples', True) if real_adapter is not None else True
                    raw_num = (self.config.get('calibration') or {}).get('num_samples') if use_num else None
                    try:
                        num_samples = int(raw_num) if raw_num is not None else DEFAULT_SYNTHETIC_SAMPLES
                    except (TypeError, ValueError):
                        num_samples = DEFAULT_SYNTHETIC_SAMPLES
                    num_samples = max(1, min(num_samples, max_samples))
                    inp0 = inputs[0]
                    try:
                        _, _, layout = extract_shape_hw_and_layout(inp0['shape'])
                    except ValueError:
                        layout = 'NCHW'
                    generated_count = generate_synthetic_calibration_dataset(
                        output_dir=dst_cal,
                        shape=inp0['shape'],
                        dtype=inp0.get('dtype', 'float32'),
                        fmt=cal_fmt,
                        num_samples=num_samples,
                        seed=42,
                        layout=layout,  # type: ignore[arg-type]
                        write_pngs=write_pngs,
                    )
                    rel_cal = dst_cal.relative_to(root).as_posix()
                    self.config.setdefault('calibration', {})['directory'] = rel_cal
                    if self.vendor_slug == 'hailo' or (
                        isinstance(self.config.get('inputs'), dict)
                        and isinstance(self.config['inputs'].get('calibration'), dict)
                    ):
                        inputs_cal = self.config.setdefault('inputs', {}).setdefault('calibration', {})
                        inputs_cal['mode'] = 'npy'
                        inputs_cal['path'] = f'{rel_cal}/data.npy'
                    self.calibration_source = 'synthetic'
                    self.logs.append(
                        f'Warning: {SYNTHETIC_CALIBRATION_BADGE} — generated {generated_count} synthetic calibration sample(s).\n'
                    )
            else:
                self.calibration_source = None

            snapshot = job_dir / 'config.yaml'
            save_config(self.config, str(snapshot))
            protected_jobs, protected_models, _ = collect_protected_workspace_subdirs(
                root,
                current_job_dir=job_dir,
                current_model_dir=model_file.parent,
            )
            for warn in _prune_old_subdirs(
                root / 'output' / '.jobs',
                keep=MAX_RETAINED_JOBS,
                protected=protected_jobs,
            ):
                self.logs.append(f'Warning: {warn}\n')
            for warn in _prune_old_subdirs(
                root / 'models',
                keep=MAX_RETAINED_MODELS,
                protected=protected_models,
            ):
                self.logs.append(f'Warning: {warn}\n')

            selected_ver = str(self.config.get('docker_version') or '').strip()
            if hasattr(adapter, 'resolve_docker_image') and callable(adapter.resolve_docker_image):
                resolved_img = adapter.resolve_docker_image(self.config)
                target_image = resolved_img if isinstance(resolved_img, str) else adapter.docker_image()
            elif selected_ver and hasattr(adapter, 'image_for_version') and callable(adapter.image_for_version):
                resolved_img = adapter.image_for_version(selected_ver)
                target_image = resolved_img if isinstance(resolved_img, str) else adapter.docker_image()
            else:
                target_image = adapter.docker_image()

            if isinstance(runner, DockerRunner):
                self._image_provenance = inspect_image_provenance(target_image)
            else:
                self._image_provenance = {
                    'image': target_image,
                    'image_id': None,
                    'repo_digests': [],
                    'labels': {},
                    'sdk_version': selected_ver or None,
                }

            container_name = f'toedge-export-{self.vendor_slug}-{job_id[:8]}'
            labels = {
                'toedge.managed': 'true',
                'toedge.run_id': job_id,
                'toedge.vendor_slug': self.vendor_slug,
                'toedge.workspace': str(root.resolve()),
            }
            run_kwargs = dict(
                command=adapter.docker_command(Path('/workspace/cmon') / snapshot.relative_to(root)),
                volumes=adapter.docker_volumes(job_dir),
                environment={'PYTHONUNBUFFERED': '1'},
                working_dir='/workspace/cmon',
                name=container_name,
            )
            if isinstance(runner, DockerRunner) or (getattr(runner, 'supports_labels', None) is True):
                run_kwargs['labels'] = labels
            if self.vendor_slug == 'hailo' and isinstance(runner, DockerRunner):
                run_kwargs['use_gpu'] = is_docker_gpu_available(getattr(runner, 'client', None))

            self.container_id = runner.run_container(target_image, **run_kwargs)

            raw_vendor_title = getattr(adapter, 'card_title', None)
            if not isinstance(raw_vendor_title, str) or not raw_vendor_title.strip():
                raw_vendor_title = getattr(adapter, 'name', None)
            vendor_display_name = (
                raw_vendor_title
                if isinstance(raw_vendor_title, str) and raw_vendor_title.strip()
                else self.vendor_slug.capitalize()
            )

            # Persist active run state BEFORE monitoring starts so crashes/restarts can recover ownership
            active_state = {
                'run_id': job_id,
                'vendor_slug': self.vendor_slug,
                'vendor_name': vendor_display_name,
                'container_id': self.container_id,
                'container_name': container_name,
                'workspace_root': str(root.resolve()),
                'job_dir': str(job_dir.resolve()),
                'output_dir': str((root / str(self.config.get('output', {}).get('directory') or 'output')).resolve()),
                'model_path': str((self.config.get('model') or {}).get('path') or ''),
                'effective_config': self.config,
                'image_provenance': self._image_provenance,
                'calibration_source': self.calibration_source,
                'status': 'running',
                'started_at': time.time(),
                'started_at_ns': start_ns,
                'timeout_seconds': self.timeout_seconds,
            }
            write_active_run_state(root, active_state)

            if self.timeout_seconds and self.timeout_seconds > 0:
                watchdog = Timer(self.timeout_seconds, self._on_deadline_expired)
                watchdog.daemon = True
                watchdog.start()

            for chunk in runner.stream_logs(self.container_id):
                text = chunk.decode('utf-8', errors='replace')
                self.logs.append(text)
                self._capture_metric_lines(text)
                if self.cancel_requested:
                    break
                if self.timeout_seconds and (time.monotonic() - start_mono) > self.timeout_seconds:
                    self._timed_out = True
                    break

            if self.cancel_requested:
                terminated = _terminate_worker_container(runner, self.container_id)
                cleaned_up_container = terminated
                if not terminated:
                    self.status = 'unknown'
                    self.error = f"Cancellation requested, but could not confirm worker '{self.container_id}' stopped."
                    active_state['status'] = 'unknown'
                    active_state['error'] = self.error
                    write_active_run_state(root, active_state)
                    return
                clear_active_run_state(root, expected_run_id=job_id)
                self.status = 'cancelled'
                self.error = 'Export cancelled by user.'
                return

            if self._timed_out or (self.timeout_seconds and (time.monotonic() - start_mono) > self.timeout_seconds):
                self._timed_out = True
                terminated = _terminate_worker_container(runner, self.container_id)
                cleaned_up_container = terminated
                if terminated:
                    clear_active_run_state(root, expected_run_id=job_id)
                else:
                    active_state['status'] = 'unknown'
                    active_state['error'] = f'Export timed out after {self.timeout_seconds:.1f}s and worker could not be stopped.'
                    write_active_run_state(root, active_state)
                raise TimeoutError(f'Export timed out after {self.timeout_seconds:.1f}s.')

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
                    self.status = 'unknown'
                    self.error = f"Cancellation requested, but could not confirm worker '{self.container_id}' stopped."
                    active_state['status'] = 'unknown'
                    active_state['error'] = self.error
                    write_active_run_state(root, active_state)
                    return
                clear_active_run_state(root, expected_run_id=job_id)
                self.status = 'cancelled'
                self.error = 'Export cancelled by user.'
                return

            if self._timed_out:
                terminated = _terminate_worker_container(runner, self.container_id)
                cleaned_up_container = terminated
                if terminated:
                    clear_active_run_state(root, expected_run_id=job_id)
                else:
                    active_state['status'] = 'unknown'
                    active_state['error'] = f'Export timed out after {self.timeout_seconds:.1f}s and worker could not be stopped.'
                    write_active_run_state(root, active_state)
                raise TimeoutError(f'Export timed out after {self.timeout_seconds:.1f}s.')

            finished = True
            clear_active_run_state(root, expected_run_id=job_id)
            if code:
                raise RuntimeError(f'Export failed (exit code {code}). See the log below.')
            require_fresh = (
                isinstance(runner, DockerRunner)
                or (getattr(runner, 'require_artifacts', None) is True)
                or isinstance(adapter, VendorAdapter)
            )
            if self.vendor_slug == 'hailo':
                job_out_dir = root / str((self.config.get('output') or {}).get('directory') or 'output')
                if job_out_dir.is_dir():
                    if snapshot.is_file() and not (job_out_dir / 'config.yaml').exists():
                        shutil.copyfile(snapshot, job_out_dir / 'config.yaml')
                    if (
                        not (job_out_dir / 'effective_compile_script.alls').is_file()
                        and not (job_out_dir / 'effective_model_script.alls').is_file()
                    ):
                        for section_key in ('compile', 'optimize'):
                            raw_script = str((self.config.get(section_key) or {}).get('model_script') or '').strip()
                            if raw_script:
                                script_src = (
                                    (root / raw_script)
                                    if not Path(raw_script).is_absolute()
                                    else Path(raw_script)
                                )
                                if script_src.is_file():
                                    shutil.copyfile(script_src, job_out_dir / 'effective_compile_script.alls')
                                    break
                    for auto_alls in sorted(job_dir.glob('*.auto.alls')):
                        dst_auto = job_out_dir / auto_alls.name
                        if auto_alls.is_file() and not dst_auto.exists():
                            shutil.copyfile(auto_alls, dst_auto)
            base_out_raw = str((self.config.get('output') or {}).get('_base_directory') or 'output')
            self._staged_artifact_name, self._staged_artifact_paths = stage_run_artifacts(
                self.vendor_slug,
                root,
                self.config,
                job_id,
                base_out_dir_raw=base_out_raw,
                min_mtime_ns=start_ns if isinstance(runner, DockerRunner) else None,
                allow_preexisting_fallback=not isinstance(runner, DockerRunner),
            )
            if require_fresh and not self._staged_artifact_paths:
                raise RuntimeError(
                    'Export container exited 0 but did not produce fresh non-empty output artifacts.'
                )
            self.status = 'completed'
        except Exception as exc:
            if self.cancel_requested:
                terminated = True
                if self.container_id and not cleaned_up_container:
                    terminated = _terminate_worker_container(runner, self.container_id)
                    cleaned_up_container = terminated
                if terminated:
                    clear_active_run_state(root, expected_run_id=job_id)
                    self.status = 'cancelled'
                    self.error = 'Export cancelled by user.'
                else:
                    self.status = 'unknown'
                    self.error = f"Cancellation requested, but could not confirm worker '{self.container_id}' stopped."
                    if root is not None:
                        st = read_active_run_state(root) or {'run_id': job_id, 'vendor_slug': self.vendor_slug, 'container_id': self.container_id}
                        st['status'] = 'unknown'
                        st['error'] = self.error
                        write_active_run_state(root, st)
            elif self._timed_out or isinstance(exc, TimeoutError):
                terminated = True
                if self.container_id and not cleaned_up_container:
                    terminated = _terminate_worker_container(runner, self.container_id)
                    cleaned_up_container = terminated
                if terminated:
                    clear_active_run_state(root, expected_run_id=job_id)
                    self.status = 'failed'
                    self.error = f'Export timed out after {self.timeout_seconds:.1f}s.'
                else:
                    self.status = 'unknown'
                    self.error = f"Export timed out after {self.timeout_seconds:.1f}s, and worker '{self.container_id}' could not be stopped."
                    if root is not None:
                        st = read_active_run_state(root) or {'run_id': job_id, 'vendor_slug': self.vendor_slug, 'container_id': self.container_id}
                        st['status'] = 'unknown'
                        st['error'] = self.error
                        write_active_run_state(root, st)
            elif self.container_id is not None and not finished:
                # Monitoring failed after container launch without confirmed container exit
                if root is not None:
                    unknown_state = read_active_run_state(root) or {
                        'run_id': job_id,
                        'vendor_slug': self.vendor_slug,
                        'container_id': self.container_id,
                        'workspace_root': str(root.resolve()),
                    }
                    unknown_state['status'] = 'unknown'
                    unknown_state['error'] = format_docker_error(exc)
                    write_active_run_state(root, unknown_state)
                self.status = 'unknown'
                self.error = (
                    f"Lost connection while monitoring worker container '{self.container_id}': "
                    f"{format_docker_error(exc)}. Worker state is unknown; reconcile or cancel before retrying."
                )
            else:
                clear_active_run_state(root, expected_run_id=job_id)
                self.error = format_docker_error(exc)
                self.status = 'failed'
        finally:
            if watchdog is not None:
                watchdog.cancel()
            with _VENDOR_LOCKS_GUARD:
                if _ACTIVE_JOBS.get(self.vendor_slug) is self:
                    _ACTIVE_JOBS.pop(self.vendor_slug, None)
            self._active_runner = None
            if root is not None and isinstance(root, Path):
                scoped_paths: list[Path] = []
                if self._job_dir is not None and self._job_dir.exists():
                    scoped_paths.append(self._job_dir)
                run_out_raw = str((self.config.get('output') or {}).get('directory') or '').strip()
                if run_out_raw:
                    try:
                        scoped_paths.append(resolve_cmon_path(root, run_out_raw))
                    except Exception:
                        pass
                for art_p in self._staged_artifact_paths:
                    try:
                        scoped_paths.append(Path(art_p))
                    except Exception:
                        pass
                for target_p in scoped_paths:
                    normalize_workspace_ownership(target_p, reference_path=root)
            self._record_history(adapter, root, model_file, inputs, job_id)
            if runner:
                try:
                    if finished and not cleaned_up_container:
                        runner.remove(self.container_id)
                except Exception as exc:
                    self.logs.append(f'Could not remove stopped worker: {exc}')
                finally:
                    try:
                        runner.close()
                    except Exception as exc:
                        self.logs.append(f'Could not close Docker client: {exc}')
            export_lock.release()

    def _capture_metric_lines(self, text: str, *, flush: bool = False) -> None:
        """Keep complete `*_METRICS*` marker lines from streamed chunks (which may split lines)."""
        buffered = self._partial_line + text
        lines = buffered.split('\n')
        self._partial_line = '' if flush else lines.pop()
        for line in lines:
            if _METRIC_MARKER in line:
                self._metric_lines.append(line + '\n')

    def _record_history(self, adapter, root: Path | None, model_file: Path | None, inputs: list[dict] | None, job_id: str) -> None:
        if root is None or not isinstance(root, Path):
            return
        try:
            raw_title = getattr(adapter, 'card_title', None) or getattr(adapter, 'name', None)
            vendor_name = raw_title if isinstance(raw_title, str) and raw_title else self.vendor_slug.capitalize()
            raw_model_path = str(self.config.get('model', {}).get('path', '') or '').strip()
            original_model_name = Path(raw_model_path).name if raw_model_path else '—'
            io_details = format_io_details(model_file, inputs or self.config.get('model', {}).get('inputs'))
            settings_summary = summarize_settings(self.vendor_slug, self.config)
            artifact_name, artifact_paths = (
                (self._staged_artifact_name, self._staged_artifact_paths)
                if self.status == 'completed'
                else ('—', [])
            )
            try:
                root.resolve().relative_to(PROJECT_ROOT.resolve())
                db_path = None
            except ValueError:
                import os
                db_path = None if os.environ.get('TOEDGE_HISTORY_DB') else (root / 'history.db')
            self._capture_metric_lines('', flush=True)
            perf = extract_performance_details(self._metric_lines or self.logs)
            latency_ms = perf["latency_ms"]
            fps = perf["fps"]
            metric_source = perf["metric_source"]
            metric_meta = perf["metric_meta"]
            self.latency_ms = latency_ms
            self.fps = fps
            self.metric_source = metric_source
            self.metric_meta = metric_meta
            if self._job_dir is not None and self._job_dir.is_dir():
                manifest = build_run_manifest(
                    run_id=job_id,
                    vendor_slug=self.vendor_slug,
                    status=self.status,
                    effective_config=self.config,
                    model_file=model_file,
                    root=root,
                    image_provenance=self._image_provenance,
                    artifact_name=artifact_name,
                    artifact_paths=artifact_paths,
                    latency_ms=latency_ms,
                    fps=fps,
                    metric_source=metric_source,
                    metric_meta=metric_meta,
                    calibration_source=self.calibration_source,
                )
                (self._job_dir / 'run_manifest.json').write_text(
                    json.dumps(manifest, indent=2),
                    encoding='utf-8',
                )
            recipe_json_str: str | None = None
            try:
                from app.services.recipes import build_recipe
                adp = get_vendor_adapter(self.vendor_slug)
                if adp is not None:
                    recipe_json_str = json.dumps(build_recipe(adp, self.config))
            except Exception:
                recipe_json_str = None
            record_conversion(
                run_id=job_id,
                vendor_slug=self.vendor_slug,
                vendor_name=vendor_name,
                original_model_name=original_model_name,
                io_details=io_details,
                settings_summary=settings_summary,
                status=self.status,
                artifact_name=artifact_name,
                artifact_paths=artifact_paths,
                fps=fps,
                latency_ms=latency_ms,
                metric_source=metric_source,
                metric_meta=metric_meta,
                calibration_source=self.calibration_source,
                recipe_json=recipe_json_str,
                db_path=db_path,
            )
        except Exception as exc:
            # A missing history row hides a finished run from /history, so never fail silently.
            logger.exception("Could not record history for %s run %s", self.vendor_slug, job_id)
            self.logs.append(f'Warning: could not record this run in history: {exc}\n')
