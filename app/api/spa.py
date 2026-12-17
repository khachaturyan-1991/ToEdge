"""Serve the built web UI (`frontend/dist`) under `/app` with client-side routing fallback."""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

SPA_BASE = "/app"


def spa_dist_dir() -> Path:
    override = (os.environ.get("TOEDGE_WEB_DIST") or "").strip()
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "frontend" / "dist"


def spa_available() -> bool:
    return (spa_dist_dir() / "index.html").is_file()


def mount_spa(app: FastAPI) -> None:
    """Register `/` (redirect), `/app/assets/*` (hashed assets) and `/app/*` (index.html fallback)."""
    dist = spa_dist_dir()

    @app.get("/", include_in_schema=False)
    def root_redirect():
        if not spa_available():
            raise HTTPException(
                status_code=503,
                detail="The web UI is not built. Run `make web` (or `npm --prefix frontend run build`).",
            )
        return RedirectResponse(f"{SPA_BASE}/", status_code=307)

    if (dist / "assets").is_dir():
        app.mount(f"{SPA_BASE}/assets", StaticFiles(directory=dist / "assets"), name="spa-assets")

    @app.get(SPA_BASE, include_in_schema=False)
    @app.get(SPA_BASE + "/{path:path}", include_in_schema=False)
    def spa_entry(path: str = ""):
        root = spa_dist_dir().resolve()
        if path:
            candidate = (root / path).resolve()
            if candidate.is_file() and candidate.is_relative_to(root):
                return FileResponse(candidate)
        index = root / "index.html"
        if not index.is_file():
            raise HTTPException(
                status_code=404,
                detail="The web UI is not built. Run `make web` (or `npm --prefix frontend run build`).",
            )
        return FileResponse(index, headers={"Cache-Control": "no-cache"})
