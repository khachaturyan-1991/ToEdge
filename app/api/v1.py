"""
JSON API for the web UI (`/api/v1`).

Handlers stay thin: they translate HTTP to calls into `app.services.*` and back. Blocking work
runs in FastAPI's threadpool (plain `def` handlers) or `run_in_threadpool`.

Mutating requests must carry `X-ToEdge-Client: web`. Browsers cannot add a custom header to a
cross-site request without a CORS preflight (which this app never grants), so this blocks CSRF
from other sites against the unauthenticated loopback mode.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from threading import Lock, Thread
from uuid import uuid4
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from app.api.downloads import build_history_download_response, build_history_recipe_response
from app.core.analytics import (
    AnalyticsJob,
    cancel_active_analytics,
    evaluate_analytics_freshness,
    get_active_analytics_job,
    is_vendor_analytics_running,
    load_analytics_state,
    load_analytics_summary,
)
from app.core.calibration_pipeline import (
    build_preprocessing_preview,
    resolve_target_hw_dtype_and_layout,
)
from app.core.config import ConfigConflictError, get_nested, load_config
from app.core.docker_runner import check_vendor_image, list_installed_vendor_versions
from app.core.history_db import delete_conversions, list_conversions
from app.core.model_inputs import local_model_path
from app.core.workspace_paths import is_approved_artifact_path
from app.services import exports, recipes, sdks, uploads
from app.services import history as history_service
from app.services import workspace as ws_service
from app.vendors import get_vendor_adapter, get_vendor_adapters
from app.vendors.base import VendorAdapter

CLIENT_HEADER = "x-toedge-client"


def require_web_client(request: Request) -> None:
    """Reject cross-site mutations: require the custom client header and a same-origin `Origin`."""
    if request.headers.get(CLIENT_HEADER) != "web":
        raise HTTPException(status_code=403, detail="Missing X-ToEdge-Client header.")
    origin = request.headers.get("origin")
    if origin and urlsplit(origin).netloc.lower() != str(request.headers.get("host") or "").lower():
        raise HTTPException(status_code=403, detail="Cross-origin request refused.")


router = APIRouter(prefix="/api/v1", tags=["v1"])
mutating = [Depends(require_web_client)]


def _adapter_or_404(slug: str) -> VendorAdapter:
    adapter = get_vendor_adapter(slug)
    if adapter is None or not adapter.enabled:
        raise HTTPException(status_code=404, detail=f"Unknown vendor '{slug}'.")
    return adapter


def _sdk_target_or_404(slug: str) -> sdks.SdkTarget:
    target = sdks.sdk_targets().get(str(slug).lower())
    if target is None:
        raise HTTPException(status_code=404, detail=f"Unknown SDK '{slug}'.")
    return target


def _bad_request(exc: Exception) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


# ---------------------------------------------------------------------------- vendors


@router.get("/vendors")
def list_vendors() -> list[dict]:
    """Vendor cards with installation readiness."""
    out = []
    for slug, adapter in get_vendor_adapters().items():
        installed = list_installed_vendor_versions(adapter.image_repo()) if adapter.enabled else []
        out.append(
            {
                "slug": slug,
                "title": adapter.card_title,
                "name": adapter.name,
                "description": adapter.description,
                "icon": adapter.icon,
                "enabled": adapter.enabled,
                "ready": bool(installed),
                "installed_versions": installed,
                "busy": adapter.enabled and exports.is_workspace_busy(adapter),
            }
        )
    return out


def workspace_payload(ws: ws_service.Workspace) -> dict:
    adapter = ws.adapter
    model_error = ws_service.model_error(adapter, ws.config)
    block_reason = ws_service.export_block_reason(adapter, ws.config, ws.docker_version, model_error)
    model_cfg = ws.config.get("model") or {}
    return {
        "vendor": {
            "slug": adapter.slug,
            "title": adapter.card_title,
            "name": adapter.name,
            "description": adapter.description,
            "icon": adapter.icon,
            "supports_analytics": bool(adapter.supports_analytics),
            "supports_preflight": bool(adapter.supports_preflight),
            "uses_local_calibration": bool(adapter.uses_local_calibration),
        },
        "sdk": {
            "version": ws.docker_version,
            "options": ws.version_options,
            "installed": ws.installed_versions,
            "image": adapter.image_for_version(ws.docker_version),
            "notice": ws_service.image_notice(ws),
        },
        "load_warning": ws.load_warning,
        "model": {
            "path": ws_service.configured_model_path(ws.config) or None,
            "inputs": model_cfg.get("inputs") or [],
            "error": model_error,
        },
        "calibration": uploads.calibration_status(ws),
        "fields": ws_service.serialize_fields(ws),
        "advanced_modified": ws_service.count_modified_advanced(ws),
        "readiness": {"ready": block_reason is None, "reason": block_reason},
        "busy": exports.is_workspace_busy(adapter),
        "export": exports.export_snapshot(adapter),
    }


@router.get("/vendors/{slug}/workspace")
def get_workspace(slug: str) -> dict:
    return workspace_payload(ws_service.open_workspace(_adapter_or_404(slug), persist=False))


class FieldChange(BaseModel):
    key: str
    value: object = None


@router.patch("/vendors/{slug}/config", dependencies=mutating)
def update_config(slug: str, change: FieldChange) -> dict:
    adapter = _adapter_or_404(slug)
    if exports.is_workspace_busy(adapter):
        raise HTTPException(status_code=409, detail=f"Settings are locked while a {adapter.name} job runs.")
    ws = ws_service.open_workspace(adapter)
    try:
        ws_service.apply_field_change(ws, change.key, change.value)
    except KeyError:
        raise HTTPException(status_code=400, detail=f"Unknown setting '{change.key}'.")
    except ConfigConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        raise _bad_request(exc)
    return workspace_payload(ws)


@router.get("/vendors/{slug}/recipe")
def export_recipe(slug: str):
    """Download the current workspace settings as a sanitized YAML recipe."""
    adapter = _adapter_or_404(slug)
    ws = ws_service.open_workspace(adapter, persist=False)
    yaml_text = recipes.dump_recipe_yaml(recipes.build_recipe(adapter, ws.config))
    return PlainTextResponse(
        content=yaml_text,
        media_type="application/x-yaml",
        headers={"Content-Disposition": f'attachment; filename="{adapter.slug}-recipe.yaml"'},
    )


@router.post("/vendors/{slug}/recipe", dependencies=mutating)
async def import_recipe(slug: str, request: Request) -> dict:
    """Validate and apply an uploaded YAML or JSON recipe to the vendor workspace."""
    adapter = _adapter_or_404(slug)
    if exports.is_workspace_busy(adapter):
        raise HTTPException(status_code=409, detail=f"Settings are locked while a {adapter.name} job runs.")

    ctype = (request.headers.get("content-type") or "").lower()
    if "multipart/form-data" in ctype:
        form = await request.form()
        file_obj = form.get("file")
        if file_obj is None or not hasattr(file_obj, "read"):
            raise HTTPException(status_code=400, detail="Missing 'file' upload in multipart form.")
        fname = str(getattr(file_obj, "filename", "") or "")
        if fname and Path(fname).suffix.lower() not in (".yaml", ".yml", ".json"):
            raise HTTPException(status_code=400, detail="Recipe file must have a .yaml, .yml, or .json extension.")
        raw = await file_obj.read()
    else:
        raw = await request.body()

    if len(raw) > 512 * 1024:
        raise HTTPException(status_code=400, detail="Recipe file exceeds 512 KiB limit.")
    if not raw.strip():
        raise HTTPException(status_code=400, detail="Recipe file is empty.")

    ws = ws_service.open_workspace(adapter)
    try:
        recipes.apply_recipe(ws, raw)
    except ConfigConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        raise _bad_request(exc)
    return workspace_payload(ws)


@router.put("/vendors/{slug}/model", dependencies=mutating)
async def upload_model(
    slug: str,
    request: Request,
    filename: str = Query(..., min_length=1),
    simplify: bool = Query(False),
) -> dict:
    """Upload an ONNX model as the raw request body (size limit enforced while streaming)."""
    adapter = _adapter_or_404(slug)
    if exports.is_workspace_busy(adapter):
        raise HTTPException(status_code=409, detail=f"Cannot upload a model while a {adapter.name} job is running.")
    ws = await run_in_threadpool(ws_service.open_workspace, adapter)
    try:
        staged = uploads.new_model_staging(ws, filename)
    except ValueError as exc:
        raise _bad_request(exc)
    try:
        await uploads.stream_to_file(
            request.stream(), staged.path, max_bytes=uploads.model_upload_limit(), label="ONNX model"
        )
    except ValueError as exc:
        shutil.rmtree(staged.staging_dir, ignore_errors=True)
        raise _bad_request(exc)
    try:
        result = await run_in_threadpool(uploads.publish_model, ws, staged, simplify=simplify)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Model upload failed: {exc}")
    return {"result": result, "workspace": workspace_payload(ws)}


@router.delete("/vendors/{slug}/model", dependencies=mutating)
async def clear_model(slug: str) -> dict:
    """Clear the selected ONNX model while keeping calibration data intact."""
    adapter = _adapter_or_404(slug)
    if exports.is_workspace_busy(adapter):
        raise HTTPException(status_code=409, detail=f"Cannot clear model while a {adapter.name} job is running.")
    ws = await run_in_threadpool(ws_service.open_workspace, adapter)
    try:
        await run_in_threadpool(uploads.clear_model, ws)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return workspace_payload(ws)


@router.post("/vendors/{slug}/calibration", dependencies=mutating)
async def upload_calibration(slug: str, request: Request) -> dict:
    """Replace the calibration set with the uploaded images (multipart `files`)."""
    adapter = _adapter_or_404(slug)
    if exports.is_workspace_busy(adapter):
        raise HTTPException(status_code=409, detail=f"Cannot modify calibration while a {adapter.name} job is running.")
    limits = uploads.calibration_limits()
    ws = await run_in_threadpool(ws_service.open_workspace, adapter)
    form = await request.form(max_files=limits.max_files + 1, max_fields=16)
    files = [f for f in form.getlist("files") if hasattr(f, "filename") and uploads.is_calibration_image(f.filename)]
    staging: Path | None = None
    try:
        if not files:
            raise ValueError("No .png, .jpg or .jpeg images found in the selection.")
        if len(files) > limits.max_files:
            raise ValueError(f"{len(files)} images selected (maximum allowed is {limits.max_files}).")
        staging = await run_in_threadpool(uploads.new_calibration_staging, ws)
        total = 0
        names = uploads.unique_image_names(f.filename for f in files)
        for upload, (unique_name, _renamed) in zip(files, names):
            size = await run_in_threadpool(_copy_upload, upload, staging / "images" / unique_name, limits.max_image_bytes)
            total += size
            if total > limits.max_total_bytes:
                raise ValueError(
                    f"Calibration images exceed the total size limit ({limits.max_total_bytes // (1024 * 1024)} MiB)."
                )
        processed = await run_in_threadpool(uploads.publish_calibration, ws, staging)
        staging = None
    except (ValueError, RuntimeError) as exc:
        raise _bad_request(exc)
    finally:
        await form.close()
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
    return {"processed": processed, "workspace": workspace_payload(ws)}


@router.delete("/vendors/{slug}/calibration", dependencies=mutating)
async def clear_calibration(slug: str) -> dict:
    """Clear uploaded calibration data so the workspace falls back to synthetic calibration."""
    adapter = _adapter_or_404(slug)
    if exports.is_workspace_busy(adapter):
        raise HTTPException(status_code=409, detail=f"Cannot clear calibration while a {adapter.name} job is running.")
    ws = await run_in_threadpool(ws_service.open_workspace, adapter)
    try:
        await run_in_threadpool(uploads.clear_calibration, ws)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return workspace_payload(ws)


@router.get("/vendors/{slug}/calibration/preview")
def get_calibration_preview(slug: str, sample_index: int = Query(0)) -> dict:
    """Return base64 PNG data URIs and metadata for Original vs. Preprocessed calibration image."""
    adapter = _adapter_or_404(slug)
    ws = ws_service.open_workspace(adapter, persist=False)
    raw_cal = str(get_nested(ws.config, "calibration.directory") or "calibration/").strip() or "calibration/"
    try:
        cal_dir = local_model_path(adapter.cmon_dir, raw_cal)
    except Exception:
        return {"preview": None}
    images_dir = cal_dir / "images"
    try:
        target_h, target_w, _dtype, _ = resolve_target_hw_dtype_and_layout(ws.config, adapter.cmon_dir)
    except Exception:
        target_h, target_w = 224, 224
    prep_cfg = get_nested(ws.config, "calibration.preprocessing")
    preview = build_preprocessing_preview(
        images_dir=images_dir,
        target_h=target_h,
        target_w=target_w,
        preprocessing_cfg=prep_cfg if isinstance(prep_cfg, dict) else {},
        dtype="uint8",
        sample_index=sample_index,
    )
    return {"preview": preview}


# ---------------------------------------------------------------------------- script & effective script


@router.get("/vendors/{slug}/effective-script")
def get_effective_script_json(slug: str) -> dict:
    """Return uploaded vs. effective compiler script preview payload for `slug`."""
    adapter = _adapter_or_404(slug)
    build_fn = getattr(adapter, "build_effective_script", None)
    if not callable(build_fn):
        raise HTTPException(status_code=404, detail="Effective script is not supported for this vendor.")
    ws = ws_service.open_workspace(adapter, persist=False)
    try:
        payload = build_fn(ws.config)
    except ValueError as exc:
        raise _bad_request(exc)
    if not isinstance(payload, dict):
        raise HTTPException(status_code=404, detail="Effective script is not available for this vendor.")
    return payload


@router.get("/vendors/{slug}/effective-script/download")
def download_effective_script(slug: str):
    """Download the effective compiler script for `slug` as a plain-text attachment."""
    payload = get_effective_script_json(slug)
    eff_text = str(payload.get("effective_text") or "")
    if not eff_text:
        raise HTTPException(status_code=404, detail="Effective script is empty.")
    safe_name = Path(str(payload.get("filename") or "effective_model_script.alls")).name or "effective_model_script.alls"
    return PlainTextResponse(
        content=eff_text,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )


_script_publish_lock = Lock()


@router.put("/vendors/{slug}/script", dependencies=mutating)
async def upload_script(
    slug: str,
    request: Request,
    filename: str = Query(..., min_length=1),
    key: str = Query("optimize.model_script"),
) -> dict:
    """Upload a vendor script file (e.g. Hailo .alls) and run its `on_upload` hook."""
    adapter = _adapter_or_404(slug)
    if exports.is_workspace_busy(adapter):
        raise HTTPException(status_code=409, detail=f"Cannot replace script while a {adapter.name} job is running.")
    ws = await run_in_threadpool(ws_service.open_workspace, adapter)
    field = next((f for f in adapter.config_fields if f.get("key") == key and f.get("type") == "file"), None)
    if field is None:
        raise HTTPException(status_code=400, detail=f"Unknown script field '{key}'.")
    accept_ext = str(field.get("accept") or ".alls").lower()
    if Path(filename).suffix.lower() != accept_ext:
        raise _bad_request(ValueError(f"Please upload a {accept_ext} file."))
    dest_rel = str(field.get("dest") or "model_script.alls")
    dest_path = local_model_path(adapter.cmon_dir, dest_rel)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f".{uuid4().hex}{dest_path.suffix}")
    try:
        await uploads.stream_to_file(
            request.stream(), tmp_path, max_bytes=10 * 1024 * 1024, label="script file"
        )
        if accept_ext == ".json":
            raw_text = tmp_path.read_text(encoding="utf-8")
            if not raw_text.strip():
                raise ValueError("Uploaded JSON file is empty.")
            try:
                parsed_json = json.loads(raw_text)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON syntax: {exc}") from exc
            allowed_types = field.get("accept_json_types") or (dict,)
            if not isinstance(parsed_json, allowed_types):
                if allowed_types == (dict,):
                    raise ValueError("Uploaded JSON file must contain a top-level JSON object ({...}).")
                raise ValueError("Uploaded JSON file must contain a top-level JSON object ({...}) or array ([...]).")
        def publish() -> None:
            hook = field.get("on_upload")
            updates = (hook(tmp_path) or {}) if callable(hook) else {}
            with _script_publish_lock:
                backup = tmp_path.with_suffix(".backup")
                if dest_path.is_file():
                    backup.hardlink_to(dest_path)
                try:
                    tmp_path.replace(dest_path)
                    ws_service.apply_upload_fields(ws, {key: dest_rel, **updates})
                except Exception:
                    if backup.exists():
                        backup.replace(dest_path)
                    elif not tmp_path.exists():
                        dest_path.unlink(missing_ok=True)
                    raise
                backup.unlink(missing_ok=True)

        await run_in_threadpool(publish)
    except ConfigConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, KeyError) as exc:
        raise _bad_request(exc) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Script upload failed: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    def _preview() -> dict:
        build_fn = getattr(adapter, "build_effective_script", None)
        if callable(build_fn):
            try:
                return build_fn(ws.config) or {}
            except ValueError as exc:
                return {"error": str(exc)}
        return {}

    script_payload = await run_in_threadpool(_preview)
    return {"script": script_payload, "workspace": workspace_payload(ws)}


@router.get("/vendors/{slug}/script/content")
def get_script_content(slug: str, key: str = Query(...)) -> dict:
    """Return the content of a vendor uploaded file config field (e.g. NMS JSON config)."""
    adapter = _adapter_or_404(slug)
    field = next((f for f in adapter.config_fields if f.get("key") == key and f.get("type") == "file"), None)
    if field is None:
        raise HTTPException(status_code=400, detail=f"Unknown script field '{key}'.")
    ws = ws_service.open_workspace(adapter, persist=False)
    rel_path = str(get_nested(ws.config, key) or "").strip()
    if not rel_path:
        return {"key": key, "filename": None, "path": "", "content": "", "exists": False}
    try:
        file_path = local_model_path(adapter.cmon_dir, rel_path)
    except ValueError as exc:
        raise _bad_request(exc)
    if not file_path.is_file():
        return {"key": key, "filename": file_path.name, "path": rel_path, "content": "", "exists": False}
    try:
        raw = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not read file: {exc}")
    formatted = raw
    if file_path.suffix.lower() == ".json":
        try:
            formatted = json.dumps(json.loads(raw), indent=2)
        except ValueError:
            formatted = raw
    return {"key": key, "filename": file_path.name, "path": rel_path, "content": formatted, "exists": True}


@router.delete("/vendors/{slug}/script", dependencies=mutating)
def clear_script(slug: str, key: str = Query(...)) -> dict:
    """Clear an uploaded vendor file config field and remove the file inside cmon."""
    adapter = _adapter_or_404(slug)
    if exports.is_workspace_busy(adapter):
        raise HTTPException(status_code=409, detail=f"Cannot clear file while a {adapter.name} job is running.")
    field = next((f for f in adapter.config_fields if f.get("key") == key and f.get("type") == "file"), None)
    if field is None:
        raise HTTPException(status_code=400, detail=f"Unknown script field '{key}'.")
    ws = ws_service.open_workspace(adapter)
    rel_path = str(get_nested(ws.config, key) or "").strip()
    if rel_path:
        try:
            file_path = local_model_path(adapter.cmon_dir, rel_path)
            file_path.unlink(missing_ok=True)
        except ValueError:
            pass
    ws_service.apply_field_change(ws, key, "")
    return {"workspace": workspace_payload(ws)}


# ---------------------------------------------------------------------------- preflight


@router.get("/vendors/{slug}/preflight")
def get_preflight(slug: str, refresh: bool = Query(False)) -> dict:
    """Run (or return cached) environment preflight and requested-vs-effective settings evaluation."""
    adapter = _adapter_or_404(slug)
    if not getattr(adapter, "supports_preflight", False):
        raise HTTPException(status_code=404, detail="Environment preflight is not supported for this vendor.")
    ws = ws_service.open_workspace(adapter, persist=False)
    pf = adapter.run_preflight(force_refresh=refresh)
    eval_fn = getattr(adapter, "evaluate_effective_settings", None)
    eff = eval_fn(ws.config, pf, None) if callable(eval_fn) else None
    return {"preflight": pf, "effective_settings": eff}


# ---------------------------------------------------------------------------- analytics


def _analytics_snapshot(adapter: VendorAdapter, ws) -> dict:
    state = load_analytics_state(adapter, ws.config)
    summary = state["summary"]
    job = get_active_analytics_job(adapter.slug)
    is_running = is_vendor_analytics_running(adapter.slug)
    img_fn = getattr(adapter, "analytics_docker_image", None)
    img = img_fn() if callable(img_fn) else adapter.docker_image()
    img_ready = check_vendor_image(img, allow_any_repo_tag=True) is None
    req_lbl_fn = getattr(adapter, "analytics_image_requirement_label", None)
    req_lbl = req_lbl_fn() if callable(req_lbl_fn) else None
    report_exists = False
    try:
        rpath = adapter.analytics_report_path(ws.config)
        report_exists = bool(
            isinstance(rpath, Path)
            and is_approved_artifact_path(rpath, extra_roots=(adapter.cmon_dir,))
            and rpath.is_file()
            and not rpath.is_symlink()
            and rpath.stat().st_size > 0
        )
    except Exception:
        report_exists = False
    sug_fn = getattr(adapter, "suggest_analytics_overrides", None)
    suggestion = sug_fn(summary, ws.config) if callable(sug_fn) else {}
    return {
        "supported": bool(getattr(adapter, "supports_analytics", False)),
        "is_running": is_running,
        "is_busy": exports.is_workspace_busy(adapter),
        "status": job.status if job is not None else ("completed" if report_exists else "idle"),
        "error": job.error if job is not None else None,
        "logs": "".join(list(job.logs)) if job is not None else "",
        "analytics_image_ready": img_ready,
        "requirement_label": req_lbl or img,
        "report_exists": report_exists,
        "report_url": f"/api/v1/vendors/{adapter.slug}/analytics-report",
        "summary": summary,
        "is_stale": bool(state["is_stale"]),
        "stale_reasons": list(state["stale_reasons"]),
        "suggestion": suggestion if isinstance(suggestion, dict) else {},
    }


@router.get("/vendors/{slug}/analytics")
def get_analytics(slug: str) -> dict:
    adapter = _adapter_or_404(slug)
    if not getattr(adapter, "supports_analytics", False):
        raise HTTPException(status_code=404, detail="Analytics is not supported for this vendor.")
    ws = ws_service.open_workspace(adapter, persist=False)
    return _analytics_snapshot(adapter, ws)


@router.get("/vendors/{slug}/analytics-report")
def get_vendor_analytics_report(slug: str):
    """Serve the standalone HTML layer noise / sensitivity report for `slug`."""
    adapter = _adapter_or_404(slug)
    if not getattr(adapter, "supports_analytics", False):
        raise HTTPException(status_code=404, detail="Analytics report is not supported for this vendor.")

    try:
        cfg = load_config(str(adapter.active_config_path))
    except (FileNotFoundError, ValueError):
        try:
            cfg = load_config(str(adapter.config_template_path))
        except Exception:
            cfg = {}

    try:
        report_path = adapter.analytics_report_path(cfg)
    except ValueError as exc:
        raise HTTPException(
            status_code=403,
            detail="Analytics report path is outside approved workspace directory.",
        ) from exc

    if report_path is None or not isinstance(report_path, Path):
        raise HTTPException(status_code=404, detail="Analytics report is not configured.")

    if report_path.is_symlink() or not is_approved_artifact_path(
        report_path, extra_roots=(adapter.cmon_dir,)
    ):
        raise HTTPException(
            status_code=403,
            detail="Analytics report path is outside approved workspace directory.",
        )

    try:
        report_resolved = report_path.resolve()
        report_resolved.relative_to(adapter.cmon_dir.resolve())
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=403,
            detail="Analytics report path is outside approved workspace directory.",
        ) from exc

    if not report_resolved.is_file():
        raise HTTPException(
            status_code=404,
            detail="Analytics report has not been generated yet.",
        )

    return FileResponse(path=str(report_resolved), media_type="text/html")


@router.post("/vendors/{slug}/analytics", dependencies=mutating)
def start_analytics(slug: str) -> dict:
    adapter = _adapter_or_404(slug)
    if not getattr(adapter, "supports_analytics", False):
        raise HTTPException(status_code=404, detail="Analytics is not supported for this vendor.")
    if exports.is_workspace_busy(adapter):
        raise HTTPException(status_code=409, detail=f"Another {adapter.name} job is already running.")
    ws = ws_service.open_workspace(adapter)
    job = AnalyticsJob(slug, ws.config)
    Thread(target=job.start, args=(adapter,), daemon=True).start()
    return _analytics_snapshot(adapter, ws)


@router.post("/vendors/{slug}/analytics/cancel", dependencies=mutating)
def cancel_analytics(slug: str) -> dict:
    adapter = _adapter_or_404(slug)
    if not getattr(adapter, "supports_analytics", False):
        raise HTTPException(status_code=404, detail="Analytics is not supported for this vendor.")
    cancel_active_analytics(slug)
    ws = ws_service.open_workspace(adapter, persist=False)
    return _analytics_snapshot(adapter, ws)


class ApplySuggestionBody(BaseModel):
    target_key: str
    lines: list[str]


@router.post("/vendors/{slug}/analytics/apply-suggestion", dependencies=mutating)
def apply_analytics_suggestion_api(slug: str, body: ApplySuggestionBody) -> dict:
    adapter = _adapter_or_404(slug)
    if not getattr(adapter, "supports_analytics", False):
        raise HTTPException(status_code=404, detail="Analytics is not supported for this vendor.")
    if exports.is_workspace_busy(adapter):
        raise HTTPException(status_code=409, detail=f"Settings are locked while a {adapter.name} job runs.")
    ws = ws_service.open_workspace(adapter)
    summary = load_analytics_summary(adapter, ws.config)
    if isinstance(summary, dict) and (
        summary.get("is_synthetic")
        or str(summary.get("dataset_source") or "").strip().lower() == "synthetic_random"
    ):
        raise HTTPException(
            status_code=409,
            detail="Cannot apply overrides from synthetic/random smoke-test analysis. Upload representative images first.",
        )
    freshness = evaluate_analytics_freshness(adapter, ws.config, summary)
    if freshness["is_stale"]:
        reasons = "; ".join(freshness["stale_reasons"]) or "inputs changed"
        raise HTTPException(
            status_code=409,
            detail=f"Cannot apply overrides from a stale report ({reasons}). Re-run Analysis first.",
        )
    try:
        ws_service.apply_field_change(ws, body.target_key, list(body.lines))
    except (KeyError, ValueError) as exc:
        raise _bad_request(exc)
    return {"workspace": workspace_payload(ws), "analytics": _analytics_snapshot(adapter, ws)}


def _copy_upload(upload, dest: Path, max_bytes: int) -> int:
    total = 0
    upload.file.seek(0)
    with dest.open("wb") as fh:
        while chunk := upload.file.read(uploads.CHUNK_BYTES):
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"'{upload.filename}' exceeds the per-image limit ({max_bytes // (1024 * 1024)} MiB).")
            fh.write(chunk)
    if total == 0:
        raise ValueError(f"'{upload.filename}' is empty.")
    return total


# ---------------------------------------------------------------------------- exports


@router.get("/vendors/{slug}/export")
def get_export(slug: str) -> dict:
    return exports.export_snapshot(_adapter_or_404(slug))


@router.post("/vendors/{slug}/export", dependencies=mutating)
def start_export(slug: str) -> dict:
    adapter = _adapter_or_404(slug)
    ws = ws_service.open_workspace(adapter)
    try:
        exports.start_export(ws)
    except exports.ExportBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except exports.ExportNotReadyError as exc:
        raise _bad_request(exc)
    return exports.export_snapshot(adapter)


@router.post("/vendors/{slug}/export/cancel", dependencies=mutating)
def cancel_export(slug: str) -> dict:
    adapter = _adapter_or_404(slug)
    try:
        message = exports.cancel_export(adapter)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Cancellation failed: {exc}")
    return {"message": message, "export": exports.export_snapshot(adapter)}


# ---------------------------------------------------------------------------- history


@router.get("/history")
def get_history(vendor: str | None = None, q: str | None = None) -> list[dict]:
    rows = list_conversions(vendor_slug=vendor, search=q)
    for row in rows:
        row["has_recipe"] = recipes.has_history_recipe(row)
    return rows


@router.get("/history/{run_id}")
def get_history_run(run_id: str) -> dict:
    detail = history_service.run_detail(run_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Conversion record not found.")
    return detail


@router.get("/history/{run_id}/recipe")
def download_history_recipe(run_id: str):
    return build_history_recipe_response(run_id)


@router.get("/history/{run_id}/download")
def download_artifact(run_id: str, include_recipe: bool = Query(False)):
    return build_history_download_response(run_id, include_recipe=include_recipe)


class HistoryDelete(BaseModel):
    ids: list[str]
    delete_files: bool = False


@router.post("/history/delete", dependencies=mutating)
def delete_history(body: HistoryDelete) -> dict:
    return {"deleted": delete_conversions(body.ids, delete_files=body.delete_files)}


# ---------------------------------------------------------------------------- SDKs


@router.get("/sdks")
def list_sdks() -> dict:
    return {
        "environment": sdks.environment_status(),
        "sdks": [sdks.sdk_status(t) for t in sdks.sdk_targets().values()],
    }


@router.put("/sdks/{slug}/package", dependencies=mutating)
async def upload_sdk_package(slug: str, request: Request, filename: str = Query(..., min_length=1)) -> dict:
    target = _sdk_target_or_404(slug)
    try:
        partial, final = sdks.new_package_staging(target, filename)
    except ValueError as exc:
        raise _bad_request(exc)
    try:
        await uploads.stream_to_file(
            request.stream(), partial, max_bytes=sdks.package_upload_limit(), label="SDK package"
        )
        result = await run_in_threadpool(sdks.publish_package, target, partial, final)
    except ValueError as exc:
        raise _bad_request(exc)
    finally:
        partial.unlink(missing_ok=True)
    return {"result": result, "sdk": sdks.sdk_status(target)}


class BuildSdkBody(BaseModel):
    version: str | None = None


@router.post("/sdks/{slug}/build", dependencies=mutating)
def build_sdk(slug: str, body: BuildSdkBody | None = None) -> dict:
    target = _sdk_target_or_404(slug)
    try:
        sdks.start_build(target, version=body.version if body is not None else None)
    except ValueError as exc:
        raise _bad_request(exc)
    return sdks.sdk_status(target)


@router.post("/sdks/{slug}/build/cancel", dependencies=mutating)
def cancel_sdk_build(slug: str) -> dict:
    target = _sdk_target_or_404(slug)
    sdks.cancel_build(target.slug)
    return sdks.sdk_status(target)


@router.delete("/sdks/{slug}/versions/{version}", dependencies=mutating)
def remove_sdk_version(slug: str, version: str) -> dict:
    target = _sdk_target_or_404(slug)
    try:
        removed = sdks.remove_versions(target, version)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"removed": removed, "sdk": sdks.sdk_status(target)}


class TokenBody(BaseModel):
    token: str


@router.post("/sdks/{slug}/token", dependencies=mutating)
def set_sdk_token(slug: str, body: TokenBody) -> dict:
    target = _sdk_target_or_404(slug)
    try:
        sdks.configure_token(target, body.token)
    except ValueError as exc:
        raise _bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Token setup failed: {exc}")
    return {"ok": True}
