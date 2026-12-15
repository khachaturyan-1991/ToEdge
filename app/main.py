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
from nicegui import app, run, ui

from app.core.converter import reconcile_all_active_runs, reconcile_orphaned_runs, shutdown_active_jobs
from app.api.spa import mount_spa
from app.api.v1 import router as api_v1_router
# Import pages (side-effect: registers routes via @ui.page decorators)
from app.ui import pages  # noqa: F401

app.include_router(api_v1_router)
mount_spa(app)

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


def _host_without_port(host_header: str) -> str:
    host = host_header.strip().lower()
    if host.startswith("["):
        end = host.find("]")
        return host[1:end] if end != -1 else host
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def is_allowed_host(host_header: str | None, environ: dict[str, str] | None = None) -> bool:
    """
    Return True when the request's `Host` header names this machine (or an allow-listed name).

    Without an auth token the app trusts every local request, so a DNS-rebinding page
    (`evil.example` resolving to 127.0.0.1) must not be able to talk to it. Extra names can be
    allowed with a comma-separated `TOEDGE_ALLOWED_HOSTS`.
    """
    env = environ if environ is not None else os.environ
    host = _host_without_port(str(host_header or ""))
    if not host:
        return False
    if is_loopback_address(host) or host.endswith(".localhost"):
        return True
    extra = {h.strip().lower() for h in str(env.get("TOEDGE_ALLOWED_HOSTS") or "").split(",") if h.strip()}
    return host in extra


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
    if not expected_token and not is_allowed_host(request.headers.get("host")):
        return PlainTextResponse("Unknown host. Set TOEDGE_ALLOWED_HOSTS to allow it.", status_code=421)
    if expected_token and not is_request_authorized(request.headers, expected_token):
        return PlainTextResponse(
            "Authentication required.",
            status_code=401,
            headers={"WWW-Authenticate": 'Basic realm="ToEdge"'},
        )
    return await call_next(request)


ORPHAN_RECONCILE_INTERVAL_S = 15.0


async def _reconcile_orphans_tick() -> None:
    await run.io_bound(reconcile_orphaned_runs)


def _start_orphan_reconciler() -> None:
    """Periodically finalize runs left behind by a previous UI process once their worker exits."""
    app.timer(ORPHAN_RECONCILE_INTERVAL_S, _reconcile_orphans_tick, immediate=False)


def main():
    listen_host, port, _ = resolve_runtime_bind_config()
    atexit.register(shutdown_active_jobs)
    if hasattr(app, "on_startup"):
        app.on_startup(reconcile_all_active_runs)
        app.on_startup(_start_orphan_reconciler)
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
