"""
JSON API for the web UI (`/api/v1`).

Handlers stay thin: they translate HTTP to calls into `app.services.*` and back. Blocking work
runs in FastAPI's threadpool (plain `def` handlers) or `run_in_threadpool`.

Mutating requests must carry `X-ToEdge-Client: web`. Browsers cannot add a custom header to a
cross-site request without a CORS preflight (which this app never grants), so this blocks CSRF
from other sites against the unauthenticated loopback mode.
"""
from __future__ import annotations

from pathlib import Path
import shutil
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from app.api.downloads import build_history_download_response
from app.core.config import ConfigConflictError
from app.core.docker_runner import list_installed_vendor_versions
from app.core.history_db import delete_conversions, list_conversions
from app.services import exports, sdks, uploads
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
        "classic_url": f"/vendor/{adapter.slug}",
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
    return list_conversions(vendor_slug=vendor, search=q)


@router.get("/history/{run_id}")
def get_history_run(run_id: str) -> dict:
    detail = history_service.run_detail(run_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Conversion record not found.")
    return detail


@router.get("/history/{run_id}/download")
def download_artifact(run_id: str):
    return build_history_download_response(run_id)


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


@router.post("/sdks/{slug}/build", dependencies=mutating)
def build_sdk(slug: str) -> dict:
    target = _sdk_target_or_404(slug)
    try:
        sdks.start_build(target)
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
