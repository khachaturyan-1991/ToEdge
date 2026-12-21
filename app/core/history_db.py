"""SQLite-backed conversion history store and artifact discovery helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
from uuid import uuid4

import onnx
from onnx import TensorProto

from app.core.calibration_pipeline import SYNTHETIC_CALIBRATION_BADGE
from app.core.model_inputs import normalize_inputs_batch
from app.core.workspace_paths import (
    is_approved_artifact_path,
    resolve_cmon_path,
    validate_output_name,
)
from app.vendors import get_vendor_adapter

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "jobs" / "history.db"


def resolve_db_path(db_path: Path | str | None = None) -> Path:
    """Resolve the active SQLite history database path."""
    if db_path is not None:
        return Path(db_path)
    env_override = os.environ.get("TOEDGE_HISTORY_DB", "").strip()
    if env_override:
        return Path(env_override)
    return DEFAULT_DB_PATH


def init_db(db_path: Path | str | None = None) -> Path:
    """Ensure the SQLite history database and conversions table exist (migrating older schemas)."""
    target = resolve_db_path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(target)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversions (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                vendor_slug TEXT NOT NULL,
                vendor_name TEXT NOT NULL,
                original_model_name TEXT NOT NULL,
                io_details TEXT NOT NULL,
                settings_summary TEXT NOT NULL,
                status TEXT NOT NULL,
                artifact_name TEXT NOT NULL,
                artifact_paths TEXT NOT NULL,
                fps REAL,
                latency_ms REAL,
                metric_source TEXT,
                metric_meta TEXT,
                calibration_source TEXT,
                recipe_json TEXT
            )
            """
        )
        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(conversions)").fetchall()
        }
        if "fps" not in existing_cols:
            conn.execute("ALTER TABLE conversions ADD COLUMN fps REAL")
        if "latency_ms" not in existing_cols:
            conn.execute("ALTER TABLE conversions ADD COLUMN latency_ms REAL")
        if "metric_source" not in existing_cols:
            conn.execute("ALTER TABLE conversions ADD COLUMN metric_source TEXT")
        if "metric_meta" not in existing_cols:
            conn.execute("ALTER TABLE conversions ADD COLUMN metric_meta TEXT")
        if "calibration_source" not in existing_cols:
            conn.execute("ALTER TABLE conversions ADD COLUMN calibration_source TEXT")
        if "recipe_json" not in existing_cols:
            conn.execute("ALTER TABLE conversions ADD COLUMN recipe_json TEXT")
        conn.commit()
    return target


DEFAULT_MEASUREMENT_SCOPE_NOTE = (
    "Model/device inference only — excludes camera capture, host preprocessing, "
    "host-device transfer, and post-processing."
)


def format_metric_provenance_details(
    metric_source: str | None,
    metric_meta: dict | None = None,
) -> dict[str, str | None]:
    """
    Vendor-agnostic formatter returning canonical provenance label, fallback warning,
    and measurement scope note for export status and history views.
    """
    meta = metric_meta if isinstance(metric_meta, dict) else {}
    src = str(metric_source or meta.get("source") or "").strip().lower()
    if src in ("hardware_measured", "measured"):
        label = "Hardware-measured"
    elif src in ("compiler_estimate", "estimated"):
        label = "Compiler estimate"
    elif src == "unavailable":
        label = "Unavailable"
    else:
        label = ""

    fb = str(meta.get("fallback_reason") or "").strip()
    fallback_warning = (
        f"Runtime data was NOT used (fell back to compiler estimate): {fb}"
        if fb
        else None
    )
    raw_scope = str(meta.get("measurement_scope_note") or "").strip()
    scope_note = raw_scope if raw_scope else (
        "Scope: model/device performance only — not camera-to-result application latency."
        if label
        else None
    )
    return {
        "label": label,
        "fallback_warning": fallback_warning,
        "scope_note": scope_note,
    }


def format_performance_summary(
    fps: float | None,
    latency_ms: float | None,
    metric_source: str | None = None,
    metric_meta: dict | None = None,
) -> str:
    """
    Format performance metrics with explicit provenance:
    - `hardware_measured` / legacy `measured` -> `Hardware-measured`
    - `compiler_estimate` / legacy `estimated` -> `Compiler estimate`
    - `unavailable` -> `Unavailable`
    """
    meta = metric_meta if isinstance(metric_meta, dict) else {}
    src = str(metric_source or meta.get("source") or "").strip().lower()
    if src == "unavailable" or (fps is None and latency_ms is None and meta):
        reason = str(meta.get("unavailable_reason") or meta.get("fallback_reason") or "").strip()
        ctx_parts: list[str] = []
        if meta.get("device"):
            ctx_parts.append(str(meta["device"]).replace("_", " "))
        if reason:
            ctx_parts.append(reason)
        ctx_suffix = f" ({' · '.join(ctx_parts)})" if ctx_parts else ""
        return f"Unavailable{ctx_suffix}"
    if fps is None and latency_ms is None:
        return "—"
    if src in ("hardware_measured", "measured"):
        prefix = "Hardware-measured"
    elif src in ("compiler_estimate", "estimated"):
        prefix = "Compiler estimate"
    else:
        prefix = "Profiled"
    parts: list[str] = []
    if latency_ms is not None:
        parts.append(f"{float(latency_ms):.2f} ms")
    if fps is not None:
        parts.append(f"{float(fps):.1f} FPS")
    ctx_parts = []
    if meta.get("device"):
        ctx_parts.append(str(meta["device"]).replace("_", " "))
    if meta.get("runtime"):
        ctx_parts.append(str(meta["runtime"]))
    ctx_suffix = f" ({' · '.join(ctx_parts)})" if ctx_parts else ""
    return f"{prefix}: {' · '.join(parts)}{ctx_suffix}"


def record_conversion(
    *,
    vendor_slug: str,
    vendor_name: str,
    original_model_name: str,
    io_details: str,
    settings_summary: str,
    status: str,
    artifact_name: str = "",
    artifact_paths: list[str] | None = None,
    fps: float | None = None,
    latency_ms: float | None = None,
    metric_source: str | None = None,
    metric_meta: dict | None = None,
    calibration_source: str | None = None,
    recipe_json: str | None = None,
    run_id: str | None = None,
    created_at: str | None = None,
    db_path: Path | str | None = None,
) -> dict:
    """Insert a conversion history row and return the stored record dict."""
    target = init_db(db_path)
    rec_id = run_id or uuid4().hex
    ts = created_at or datetime.now().astimezone().isoformat(timespec="seconds")
    paths_list = [str(p) for p in (artifact_paths or [])]
    fps_val = float(fps) if fps is not None else None
    lat_val = float(latency_ms) if latency_ms is not None else None
    meta_dict = dict(metric_meta) if isinstance(metric_meta, dict) else {}
    src_val = str(metric_source or meta_dict.get("source") or "").strip().lower() or None
    cal_src_val = str(calibration_source or "").strip().lower() or None
    if src_val and (fps_val is not None or lat_val is not None):
        meta_dict.setdefault("source", src_val)
        meta_dict.setdefault("units", {"latency": "ms", "throughput": "fps"})
    meta_json = json.dumps(meta_dict) if meta_dict else ""
    recipe_json_val = recipe_json.strip() if isinstance(recipe_json, str) and recipe_json.strip() else None
    with sqlite3.connect(str(target)) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO conversions (
                id, created_at, vendor_slug, vendor_name, original_model_name,
                io_details, settings_summary, status, artifact_name, artifact_paths,
                fps, latency_ms, metric_source, metric_meta, calibration_source, recipe_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec_id,
                ts,
                vendor_slug,
                vendor_name,
                original_model_name,
                io_details,
                settings_summary,
                status,
                artifact_name,
                json.dumps(paths_list),
                fps_val,
                lat_val,
                src_val,
                meta_json,
                cal_src_val,
                recipe_json_val,
            ),
        )
        conn.commit()
    return {
        "id": rec_id,
        "created_at": ts,
        "vendor_slug": vendor_slug,
        "vendor_name": vendor_name,
        "original_model_name": original_model_name,
        "io_details": io_details,
        "settings_summary": settings_summary,
        "status": status,
        "artifact_name": artifact_name,
        "artifact_paths": paths_list,
        "fps": fps_val,
        "latency_ms": lat_val,
        "metric_source": src_val,
        "metric_meta": meta_dict,
        "calibration_source": cal_src_val,
        "is_synthetic": cal_src_val == "synthetic",
        "calibration_warning": SYNTHETIC_CALIBRATION_BADGE if cal_src_val == "synthetic" else None,
        "recipe_json": recipe_json_val,
        "has_recipe": bool(recipe_json_val),
    }


def _row_to_dict(row: sqlite3.Row) -> dict:
    data = dict(row)
    try:
        raw_paths = json.loads(data.get("artifact_paths") or "[]")
        data["artifact_paths"] = [str(p) for p in raw_paths] if isinstance(raw_paths, list) else []
    except (json.JSONDecodeError, TypeError):
        data["artifact_paths"] = []
    data["fps"] = float(data["fps"]) if data.get("fps") is not None else None
    data["latency_ms"] = float(data["latency_ms"]) if data.get("latency_ms") is not None else None
    data["metric_source"] = str(data["metric_source"]).strip() if data.get("metric_source") else None
    data["calibration_source"] = (
        str(data["calibration_source"]).strip().lower() if data.get("calibration_source") else None
    )
    data["is_synthetic"] = data["calibration_source"] == "synthetic"
    data["calibration_warning"] = (
        SYNTHETIC_CALIBRATION_BADGE if data["is_synthetic"] else None
    )
    try:
        raw_meta = json.loads(data.get("metric_meta") or "{}")
        data["metric_meta"] = raw_meta if isinstance(raw_meta, dict) else {}
    except (json.JSONDecodeError, TypeError):
        data["metric_meta"] = {}
    raw_recipe = data.get("recipe_json")
    data["recipe_json"] = str(raw_recipe).strip() if isinstance(raw_recipe, str) and raw_recipe.strip() else None
    data["has_recipe"] = bool(data["recipe_json"])
    return data


def list_conversions(
    vendor_slug: str | None = None,
    search: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict]:
    """Return conversion history rows ordered newest-first, optionally filtered."""
    target = init_db(db_path)
    query = "SELECT * FROM conversions"
    clauses: list[str] = []
    params: list[str] = []

    if vendor_slug and vendor_slug.lower() != "all":
        clauses.append("vendor_slug = ?")
        params.append(vendor_slug.lower())

    if search and search.strip():
        pattern = f"%{search.strip().lower()}%"
        clauses.append(
            "("
            "LOWER(original_model_name) LIKE ? OR "
            "LOWER(io_details) LIKE ? OR "
            "LOWER(vendor_name) LIKE ? OR "
            "LOWER(settings_summary) LIKE ? OR "
            "LOWER(artifact_name) LIKE ? OR "
            "LOWER(COALESCE(calibration_source, '')) LIKE ?"
            ")"
        )
        params.extend([pattern] * 6)

    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY created_at DESC, rowid DESC"

    with sqlite3.connect(str(target)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, params).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_conversion(run_id: str, db_path: Path | str | None = None) -> dict | None:
    """Return a single conversion record by id, or None if not found."""
    target = init_db(db_path)
    with sqlite3.connect(str(target)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM conversions WHERE id = ?", (run_id,)).fetchone()
    return _row_to_dict(row) if row is not None else None


def delete_conversions(
    run_ids: list[str],
    delete_files: bool = False,
    db_path: Path | str | None = None,
) -> int:
    """Delete selected conversion records from SQLite and optionally remove their artifact files."""
    clean_ids = [str(rid).strip() for rid in run_ids if str(rid).strip()]
    if not clean_ids:
        return 0
    target = init_db(db_path)
    placeholders = ",".join("?" for _ in clean_ids)
    with sqlite3.connect(str(target)) as conn:
        conn.row_factory = sqlite3.Row
        if delete_files:
            rows = conn.execute(
                f"SELECT artifact_paths FROM conversions WHERE id IN ({placeholders})",
                clean_ids,
            ).fetchall()
            remaining_rows = conn.execute(
                f"SELECT artifact_paths FROM conversions WHERE id NOT IN ({placeholders})",
                clean_ids,
            ).fetchall()
            protected_paths: set[Path] = set()
            for rem_row in remaining_rows:
                rem_rec = _row_to_dict(rem_row)
                for rem_path_str in rem_rec["artifact_paths"]:
                    try:
                        protected_paths.add(Path(rem_path_str).resolve())
                    except OSError:
                        pass

            for row in rows:
                rec = _row_to_dict(row)
                for path_str in rec["artifact_paths"]:
                    try:
                        p = Path(path_str)
                        if not is_approved_artifact_path(p, extra_roots=(target.parent,)):
                            continue
                        if p.resolve() in protected_paths:
                            continue
                        if p.is_file() or p.is_symlink():
                            p.unlink()
                        parent = p.parent
                        manifest = parent / "artifact_manifest.json"
                        if manifest.is_file() and not any(
                            child != manifest for child in parent.iterdir()
                        ):
                            manifest.unlink()
                        if parent.is_dir() and not any(parent.iterdir()):
                            parent.rmdir()
                    except OSError:
                        pass
        cur = conn.execute(
            f"DELETE FROM conversions WHERE id IN ({placeholders})",
            clean_ids,
        )
        conn.commit()
        return cur.rowcount


def format_io_details(model_file: Path | None, inputs: list[dict] | None = None) -> str:
    """Build a human-readable summary of input and output tensors from an ONNX model."""
    in_parts: list[str] = []
    for t in normalize_inputs_batch(inputs or []):
        name = t.get("name", "?")
        shape = t.get("shape")
        dtype = t.get("dtype", "?")
        in_parts.append(f"{name} {json.dumps(shape)} {dtype}")

    out_parts: list[str] = []
    if model_file is not None and model_file.is_file():
        try:
            model = onnx.load(str(model_file), load_external_data=False)
            for out_val in model.graph.output:
                if not out_val.type.HasField("tensor_type"):
                    continue
                tensor = out_val.type.tensor_type
                dims: list[int | str | None] = []
                if tensor.HasField("shape"):
                    for dim in tensor.shape.dim:
                        kind = dim.WhichOneof("value")
                        dims.append(
                            dim.dim_value
                            if kind == "dim_value"
                            else dim.dim_param
                            if kind == "dim_param"
                            else None
                        )
                dtype = TensorProto.DataType.Name(tensor.elem_type).lower()
                dtype = {"float": "float32", "double": "float64", "bool": "bool"}.get(dtype, dtype)
                out_parts.append(f"{out_val.name} {json.dumps(dims)} {dtype}")
        except Exception:
            pass

    segments: list[str] = []
    if in_parts:
        segments.append("in: " + ", ".join(in_parts))
    if out_parts:
        segments.append("out: " + ", ".join(out_parts))
    return "\n".join(segments) if segments else "—"


def summarize_settings(vendor_slug: str, config: dict) -> str:
    """Create a concise summary of effective quantization, target, and optimization settings for a run."""
    adapter = get_vendor_adapter(vendor_slug)
    if adapter is not None:
        return adapter.summarize_settings(config)
    quant = (config or {}).get("quantization", {}) or {}
    w_bits = quant.get("weights_bitwidth")
    a_bits = quant.get("act_bitwidth")
    if w_bits is not None and a_bits is not None:
        return f"W{w_bits}/A{a_bits}"
    return "Default"


def _candidate_lists_for_vendor(
    vendor_slug: str,
    out_dir: Path,
    out_name: str,
    config: dict,
) -> tuple[list[Path], list[Path]]:
    adapter = get_vendor_adapter(vendor_slug)
    if adapter is not None:
        return adapter.artifact_candidates(out_dir, out_name, config)
    return [], []


def _is_valid_artifact(
    path: Path,
    *,
    min_mtime_ns: int | None = None,
    require_nonempty: bool = True,
) -> bool:
    if not path.is_file():
        return False
    try:
        st = path.stat()
    except OSError:
        return False
    if require_nonempty and st.st_size <= 0:
        return False
    if min_mtime_ns is not None and st.st_mtime_ns < min_mtime_ns:
        return False
    return True


def _format_artifact_display_name(
    vendor_slug: str,
    out_name: str,
    existing_primary: list[Path],
) -> str:
    adapter = get_vendor_adapter(vendor_slug)
    if adapter is not None:
        return adapter.format_artifact_name(out_name, existing_primary)
    if existing_primary:
        return existing_primary[0].name
    return out_name


def discover_artifacts(
    vendor_slug: str,
    cmon_dir: Path,
    config: dict,
    *,
    min_mtime_ns: int | None = None,
    require_nonempty: bool = True,
) -> tuple[str, list[str]]:
    """Locate compiled output files in the vendor's configured output directory, optionally enforcing freshness and non-empty size."""
    out_cfg = config.get("output", {}) or {}
    out_dir_raw = str(out_cfg.get("directory") or "output").strip() or "output"
    out_name = validate_output_name(out_cfg.get("name"), default="model")

    out_dir = resolve_cmon_path(cmon_dir, out_dir_raw).resolve()
    cmon_resolved = Path(cmon_dir).resolve()

    primary_candidates, companion_candidates = _candidate_lists_for_vendor(
        vendor_slug, out_dir, out_name, config
    )

    def _confined_valid(p: Path) -> bool:
        if not _is_valid_artifact(p, min_mtime_ns=min_mtime_ns, require_nonempty=require_nonempty):
            return False
        try:
            p.resolve().relative_to(cmon_resolved)
            return True
        except ValueError:
            return False

    existing_primary = [p.resolve() for p in primary_candidates if _confined_valid(p)]
    adapter = get_vendor_adapter(vendor_slug)
    require_all_primary = (
        adapter.require_all_primary_artifacts()
        if adapter is not None and hasattr(adapter, "require_all_primary_artifacts")
        else (vendor_slug == "qualcomm")
    )
    if not existing_primary or (require_all_primary and len(existing_primary) < len(primary_candidates)):
        existing_primary = []
        all_existing: list[Path] = []
    else:
        existing_companion = [p.resolve() for p in companion_candidates if _confined_valid(p)]
        all_existing = existing_primary + existing_companion
    artifact_name = _format_artifact_display_name(vendor_slug, out_name, existing_primary)
    return artifact_name, [str(p) for p in all_existing]


def stage_run_artifacts(
    vendor_slug: str,
    cmon_dir: Path,
    config: dict,
    run_id: str,
    *,
    base_out_dir_raw: str | None = None,
    min_mtime_ns: int | None = None,
    allow_preexisting_fallback: bool = False,
) -> tuple[str, list[str]]:
    """
    Ensure a completed run's artifacts are isolated under `<base_out_dir>/runs/<run_id>/`,
    write an `artifact_manifest.json` with SHA-256 hashes, sync a latest convenience copy
    into `<base_out_dir>/`, and return `(artifact_name, isolated_artifact_paths)`.
    """
    out_cfg = config.get("output", {}) or {}
    out_name = validate_output_name(out_cfg.get("name"), default="model")
    active_dir_raw = str(out_cfg.get("directory") or "output").strip() or "output"
    base_raw = str(base_out_dir_raw or active_dir_raw or "output").strip() or "output"

    base_out_dir = resolve_cmon_path(cmon_dir, base_raw).resolve()
    clean_run_id = validate_output_name(run_id, default="run")
    run_out_dir = (base_out_dir / "runs" / clean_run_id).resolve()

    # 1. Check run_out_dir first
    run_cfg = {**config, "output": {**out_cfg, "directory": str(run_out_dir), "name": out_name}}
    artifact_name, found_paths = discover_artifacts(
        vendor_slug,
        cmon_dir,
        run_cfg,
        min_mtime_ns=min_mtime_ns,
        require_nonempty=True,
    )

    # 2. If worker wrote to base_out_dir instead, check base_out_dir (fresh first, then fallback if allowed)
    if not found_paths:
        base_cfg = {**config, "output": {**out_cfg, "directory": str(base_out_dir), "name": out_name}}
        artifact_name, base_found = discover_artifacts(
            vendor_slug,
            cmon_dir,
            base_cfg,
            min_mtime_ns=min_mtime_ns,
            require_nonempty=True,
        )
        if not base_found and allow_preexisting_fallback:
            artifact_name, base_found = discover_artifacts(
                vendor_slug,
                cmon_dir,
                base_cfg,
                min_mtime_ns=None,
                require_nonempty=True,
            )
        if base_found:
            run_out_dir.mkdir(parents=True, exist_ok=True)
            isolated: list[str] = []
            for src_str in base_found:
                src = Path(src_str)
                dst = run_out_dir / src.name
                if src.resolve() != dst.resolve():
                    shutil.copy2(src, dst)
                isolated.append(str(dst.resolve()))
            found_paths = isolated

    if found_paths:
        run_out_dir.mkdir(parents=True, exist_ok=True)
        base_out_dir.mkdir(parents=True, exist_ok=True)
        note_text = str((out_cfg.get("note") if isinstance(out_cfg, dict) else None) or "").strip()
        if note_text:
            note_path = (run_out_dir / "note.txt").resolve()
            note_path.write_text(note_text + "\n", encoding="utf-8")
            if str(note_path) not in {str(Path(p).resolve()) for p in found_paths}:
                found_paths = [*found_paths, str(note_path)]
        manifest_entries: list[dict] = []
        for p_str in found_paths:
            p = Path(p_str)
            if not p.is_file():
                continue
            # Sync convenience latest copy to base_out_dir
            latest_dst = base_out_dir / p.name
            if p.resolve() != latest_dst.resolve():
                try:
                    shutil.copy2(p, latest_dst)
                except OSError:
                    pass
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            manifest_entries.append(
                {
                    "filename": p.name,
                    "path": str(p.resolve()),
                    "size": p.stat().st_size,
                    "sha256": digest,
                }
            )
        manifest_path = run_out_dir / "artifact_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "vendor_slug": vendor_slug,
                    "output_name": out_name,
                    "artifact_name": artifact_name,
                    "artifacts": manifest_entries,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return artifact_name, found_paths
