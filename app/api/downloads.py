"""HTTP responses for downloading conversion artifacts recorded in history."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import zipfile

from fastapi import HTTPException
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse

from app.core.history_db import get_conversion, resolve_db_path
from app.core.workspace_paths import is_approved_artifact_path
from app.services.recipes import dump_recipe_yaml, resolve_history_recipe

# Vendors whose primary artifact is a single file even when companions are recorded.
SINGLE_FILE_DOWNLOAD_VENDORS = ("deepx", "axelera")


def build_history_recipe_response(run_id: str, db_path: Path | str | None = None) -> PlainTextResponse:
    """Return a downloadable YAML recipe response for a recorded conversion run."""
    rec = get_conversion(run_id, db_path=db_path)
    if rec is None:
        raise HTTPException(status_code=404, detail="Conversion record not found.")
    recipe_dict = resolve_history_recipe(rec)
    if recipe_dict is None:
        raise HTTPException(status_code=404, detail="No recipe is recorded for this conversion run.")
    yaml_text = dump_recipe_yaml(recipe_dict)
    vendor_slug = rec.get("vendor_slug") or "vendor"
    filename = f"{vendor_slug}-{run_id[:8]}-recipe.yaml"
    return PlainTextResponse(
        content=yaml_text,
        media_type="application/x-yaml",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def build_history_download_response(
    run_id: str,
    db_path: Path | str | None = None,
    *,
    include_recipe: bool = False,
):
    """Build a FileResponse (single primary artifact) or zip Response (multi-file artifact or include_recipe)."""
    rec = get_conversion(run_id, db_path=db_path)
    if rec is None:
        raise HTTPException(status_code=404, detail="Conversion record not found.")

    active_db = resolve_db_path(db_path)
    extra_roots = (active_db.parent,) if db_path is not None else ()
    raw_paths = [Path(p) for p in rec.get("artifact_paths", [])]
    for candidate in raw_paths:
        if not is_approved_artifact_path(candidate, extra_roots=extra_roots):
            raise HTTPException(
                status_code=403,
                detail="Artifact path is outside approved workspace directory.",
            )

    existing_files = [p.resolve() for p in raw_paths if p.is_file() and not p.is_symlink()]
    if not existing_files:
        raise HTTPException(status_code=404, detail="Compiled artifact file(s) no longer exist on disk.")

    vendor_slug = rec.get("vendor_slug", "")
    has_note = any(p.name == "note.txt" for p in existing_files)
    if not include_recipe and not has_note and (vendor_slug in SINGLE_FILE_DOWNLOAD_VENDORS or len(existing_files) == 1):
        primary = existing_files[0]
        return FileResponse(
            path=str(primary),
            filename=primary.name,
            media_type="application/octet-stream",
        )

    spooled = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b")
    with zipfile.ZipFile(spooled, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in existing_files:
            zf.write(fpath, arcname=fpath.name)
        if include_recipe:
            recipe_dict = resolve_history_recipe(rec)
            if recipe_dict is not None:
                zf.writestr("recipe.yaml", dump_recipe_yaml(recipe_dict))
    total_size = spooled.tell()
    spooled.seek(0)
    stem = existing_files[0].stem or "model"
    zip_filename = f"{stem}_{vendor_slug}_artifacts.zip"

    def _stream_zip():
        try:
            while True:
                chunk = spooled.read(64 * 1024)
                if not chunk:
                    break
                yield chunk
        finally:
            spooled.close()

    return StreamingResponse(
        _stream_zip(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{zip_filename}"',
            "Content-Length": str(total_size),
        },
    )
