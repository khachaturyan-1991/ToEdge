"""Conversion-history views beyond the flat list: a single run with its artifacts and provenance."""
from __future__ import annotations

import json
from pathlib import Path

from app.core.history_db import format_metric_provenance_details, get_conversion
from app.core.workspace_paths import is_approved_artifact_path
from app.services.recipes import has_history_recipe


def _manifest_entries(directory: Path) -> dict[str, dict]:
    """Map artifact filename -> entry from the run's `artifact_manifest.json`, if present."""
    manifest = directory / "artifact_manifest.json"
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    entries = data.get("artifacts") if isinstance(data, dict) else None
    return {
        str(e.get("filename")): e
        for e in entries or []
        if isinstance(e, dict) and e.get("filename")
    }


def artifact_files(paths: list[str]) -> list[dict]:
    """Describe each recorded artifact: name, size and SHA-256 (from the manifest), and whether it can be downloaded."""
    manifests: dict[Path, dict[str, dict]] = {}
    out: list[dict] = []
    for raw in paths:
        path = Path(raw)
        approved = is_approved_artifact_path(path)
        exists = approved and path.is_file() and not path.is_symlink()
        entry: dict = {}
        if approved:
            if path.parent not in manifests:
                manifests[path.parent] = _manifest_entries(path.parent)
            entry = manifests[path.parent].get(path.name, {})
        size = entry.get("size")
        if size is None and exists:
            size = path.stat().st_size
        out.append(
            {
                "filename": path.name,
                "size": int(size) if isinstance(size, (int, float)) else None,
                "sha256": entry.get("sha256") if isinstance(entry.get("sha256"), str) else None,
                "available": exists,
            }
        )
    return out


def run_detail(run_id: str) -> dict | None:
    """One history record with its artifacts and the canonical metric-provenance wording, or None."""
    record = get_conversion(run_id)
    if record is None:
        return None
    return {
        **record,
        "has_recipe": has_history_recipe(record),
        "provenance": format_metric_provenance_details(record.get("metric_source"), record.get("metric_meta")),
        "artifacts": artifact_files(record.get("artifact_paths") or []),
    }
