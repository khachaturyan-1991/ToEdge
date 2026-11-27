#!/usr/bin/env python3
"""ToEdge — Application entry point.

Run with:  python -m app.main
"""

from __future__ import annotations

import atexit
import base64
import binascii
import os
from pathlib import Path
import secrets

from fastapi import Request
from fastapi.responses import PlainTextResponse
from nicegui import app, ui

from app.core.converter import reconcile_all_active_runs, shutdown_active_jobs
# Import pages (side-effect: registers routes via @ui.page decorators)
from app.ui import pages  # noqa: F401

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def is_loopback_address(address: str | None) -> bool:
    """Return True if `address` refers to a local loopback interface."""
    cleaned = str(address or "").strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    return cleaned in LOOPBACK_HOSTS


def resolve_runtime_bind_config(
    environ: dict[str, str] | None = None,
    in_docker: bool | None = None,
) -> tuple[str, int, str]:
    """
    Resolve `(listen_host, port, bind_address)` and enforce that non-loopback
    exposure requires an explicit `TOEDGE_AUTH_TOKEN`.
    """
    env = environ if environ is not None else os.environ
    in_container = Path("/.dockerenv").exists() if in_docker is None else bool(in_docker)

    bind_address = str(env.get("TOEDGE_BIND_ADDRESS") or "127.0.0.1").strip() or "127.0.0.1"
    explicit_host = str(env.get("TOEDGE_HOST") or "").strip()
    if explicit_host:
        listen_host = explicit_host
    else:
        listen_host = "0.0.0.0" if in_container else bind_address

    effective_public_host = bind_address if in_container and not explicit_host else listen_host
    auth_token = str(env.get("TOEDGE_AUTH_TOKEN") or "").strip()

    if (not is_loopback_address(bind_address) or not is_loopback_address(effective_public_host)) and not auth_token:
        raise RuntimeError(
            f"Refusing to expose ToEdge on non-loopback address '{effective_public_host}' "
            "without authentication. Bind to 127.0.0.1 (default) or set a non-empty TOEDGE_AUTH_TOKEN."
        )

    port = int(str(env.get("TOEDGE_PORT") or "8080").strip() or "8080")
    return listen_host, port, bind_address


def is_request_authorized(headers: dict[str, str] | object, expected_token: str) -> bool:
    """Validate an incoming request's `Authorization` header (Bearer or HTTP Basic) against `expected_token`."""
    token = str(expected_token or "").strip()
    if not token:
        return True

    getter = getattr(headers, "get", None)
    auth_header = str(getter("authorization") or getter("Authorization") or "").strip() if callable(getter) else ""
    if not auth_header:
        return False

    scheme, _, param = auth_header.partition(" ")
    scheme_lower = scheme.lower()
    param = param.strip()
    if scheme_lower == "bearer" and param:
        return secrets.compare_digest(param, token)

    if scheme_lower == "basic" and param:
        try:
            decoded = base64.b64decode(param).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            return False
        _, sep, password = decoded.partition(":")
        candidate = password if sep else decoded
        return secrets.compare_digest(candidate, token)

    return False


@app.middleware("http")
async def enforce_optional_auth(request: Request, call_next):
    """Enforce `TOEDGE_AUTH_TOKEN` across all routes whenever configured or bound beyond loopback."""
    expected_token = str(os.environ.get("TOEDGE_AUTH_TOKEN") or "").strip()
    bind_address = str(os.environ.get("TOEDGE_BIND_ADDRESS") or "127.0.0.1").strip() or "127.0.0.1"
    if not expected_token and not is_loopback_address(bind_address):
        return PlainTextResponse(
            "ToEdge remote access is disabled without TOEDGE_AUTH_TOKEN.",
            status_code=403,
        )
    if expected_token and not is_request_authorized(request.headers, expected_token):
        return PlainTextResponse(
            "Authentication required.",
            status_code=401,
            headers={"WWW-Authenticate": 'Basic realm="ToEdge"'},
        )
    return await call_next(request)


def main():
    listen_host, port, _ = resolve_runtime_bind_config()
    atexit.register(shutdown_active_jobs)
    if hasattr(app, "on_startup"):
        app.on_startup(reconcile_all_active_runs)
    if hasattr(app, "on_shutdown"):
        app.on_shutdown(shutdown_active_jobs)
    ui.run(
        title="ToEdge — Model Converter",
        host=listen_host,
        port=port,
        reload=False,
        show=False,
        favicon="⚡",
    )


if __name__ == "__main__":
    main()
