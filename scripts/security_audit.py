#!/usr/bin/env python3
"""Repeatable build-tooling and dependency security audit check for ToEdge (F13)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
MIN_PIP_FLOOR = "pip>=26.2"
PROHIBITED_TRACKED_SUFFIXES: frozenset[str] = frozenset({
    ".whl",
    ".zip",
    ".tar.gz",
    ".onnx",
    ".npy",
    ".hef",
    ".har",
    ".dxnn",
    ".axm",
    ".dlc",
    ".tflite",
    ".bin",
    ".pt",
    ".pth",
    ".pb",
})
PROHIBITED_TRACKED_NAMES: frozenset[str] = frozenset({
    ".env",
    "client.ini",
    "history.db",
})

DOCKERFILES_TO_CHECK: tuple[Path, ...] = (
    REPO_ROOT / "Dockerfile.ui",
    REPO_ROOT / "vendor_containers" / "qualcomm" / "Dockerfile",
    REPO_ROOT / "vendor_containers" / "qaihub" / "Dockerfile",
    REPO_ROOT / "vendor_containers" / "hailo" / "Dockerfile",
    REPO_ROOT / "vendor_containers" / "nxp" / "Dockerfile",
    REPO_ROOT / "vendor_containers" / "deepx" / "Dockerfile",
    REPO_ROOT / "vendor_containers" / "axelera" / "Dockerfile",
    REPO_ROOT / "vendor_containers" / "onnx" / "Dockerfile",
)


def parse_pinned_requirements(req_path: Path) -> list[tuple[str, str]]:
    """Return `(package, exact_version)` pairs from `requirements.txt`."""
    pinned: list[tuple[str, str]] = []
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.match(r"^([A-Za-z0-9_.-]+)==([^\s;]+)$", line)
        if not match:
            raise ValueError(f"Unpinned requirement in {req_path.name}: {raw_line!r}")
        pinned.append((match.group(1), match.group(2)))
    return pinned


def verify_dockerfiles(dockerfiles: tuple[Path, ...] = DOCKERFILES_TO_CHECK) -> list[str]:
    """Verify every Dockerfile enforces the patched pip floor (`pip>=26.2`) and runs `pip check`."""
    errors: list[str] = []
    for df in dockerfiles:
        if not df.is_file():
            errors.append(f"Missing Dockerfile: {df}")
            continue
        content = df.read_text(encoding="utf-8")
        rel = df.relative_to(REPO_ROOT).as_posix()
        if MIN_PIP_FLOOR not in content:
            errors.append(f"{rel}: missing required patched pip floor '{MIN_PIP_FLOOR}'")
        if "pip check" not in content:
            errors.append(f"{rel}: missing 'python -m pip check' build verification step")
    return errors


def query_pypi_advisories(packages: list[tuple[str, str]]) -> dict[str, list[dict]]:
    """Query public PyPI JSON metadata for exact package versions and return any reported vulnerabilities."""
    findings: dict[str, list[dict]] = {}
    for pkg, ver in packages:
        url = f"https://pypi.org/pypi/{pkg}/{ver}/json"
        req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "ToEdge-SecurityAudit/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        vulns = payload.get("vulnerabilities") or []
        if vulns:
            findings[f"{pkg}=={ver}"] = vulns
    return findings


def verify_release_boundaries(repo_root: Path = REPO_ROOT) -> list[str]:
    """Verify tracked Git files do not include proprietary SDK archives, credentials, or model binaries (F16)."""
    errors: list[str] = []
    notices_path = repo_root / "THIRD_PARTY_NOTICES.md"
    if not notices_path.is_file():
        errors.append("Missing THIRD_PARTY_NOTICES.md at repository root.")

    try:
        res = subprocess.run(
            ["git", "ls-files"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0:
            for rel_line in res.stdout.splitlines():
                rel = rel_line.strip()
                if not rel:
                    continue
                p = Path(rel)
                if p.name in PROHIBITED_TRACKED_NAMES:
                    errors.append(f"Prohibited credential/state file tracked in Git: {rel}")
                for suf in PROHIBITED_TRACKED_SUFFIXES:
                    if rel.lower().endswith(suf):
                        errors.append(f"Prohibited SDK/model/artifact file tracked in Git: {rel}")
                if re.match(r"^vendor_containers/[^/]+/cmon/config\.yaml$", rel):
                    errors.append(f"Mutable active runtime config tracked in Git: {rel}")
    except Exception:
        pass
    return errors


def run_audit(*, online: bool = False) -> tuple[bool, dict]:
    """Run offline Dockerfile/requirements/boundary checks and optional online PyPI advisory queries."""
    req_path = REPO_ROOT / "requirements.txt"
    pinned = parse_pinned_requirements(req_path)
    df_errors = verify_dockerfiles()
    boundary_errors = verify_release_boundaries()
    advisories: dict[str, list[dict]] = {}
    online_error: str | None = None

    if online:
        try:
            advisories = query_pypi_advisories(pinned)
        except Exception as exc:
            online_error = str(exc)

    ok = (not df_errors) and (not boundary_errors) and (not advisories) and (online_error is None)
    report = {
        "ok": ok,
        "min_pip_floor": MIN_PIP_FLOOR,
        "checked_dockerfiles": [p.relative_to(REPO_ROOT).as_posix() for p in DOCKERFILES_TO_CHECK],
        "dockerfile_errors": df_errors,
        "boundary_errors": boundary_errors,
        "pinned_requirements": [f"{k}=={v}" for k, v in pinned],
        "online_checked": online,
        "advisories": advisories,
        "online_error": online_error,
    }
    return ok, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit ToEdge Dockerfiles and pinned Python requirements (F13).")
    parser.add_argument("--online", action="store_true", help="Query live PyPI JSON metadata for advisories.")
    parser.add_argument("--json", action="store_true", help="Print audit report as JSON.")
    args = parser.parse_args()

    ok, report = run_audit(online=args.online)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Checked {len(report['checked_dockerfiles'])} Dockerfiles for '{MIN_PIP_FLOOR}' and 'pip check'.")
        print(f"Verified {len(report['pinned_requirements'])} exact direct pins in requirements.txt.")
        if report["dockerfile_errors"]:
            for err in report["dockerfile_errors"]:
                print(f"ERROR: {err}", file=sys.stderr)
        if report["online_error"]:
            print(f"ERROR: Online PyPI query failed: {report['online_error']}", file=sys.stderr)
        if report["advisories"]:
            print(f"ERROR: Advisories found: {json.dumps(report['advisories'], indent=2)}", file=sys.stderr)
        if ok:
            print("OK: All build-tooling and dependency checks passed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
