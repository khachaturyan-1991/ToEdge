#!/usr/bin/env python3
"""
Pre-publication repository & Git history hygiene scanner for ToEdge.

Checks tracked files (or a specified directory tree) for:
1. Personal host filesystem paths (e.g. `/Users/<username>/...` or `/home/<username>/...`,
   excluding standard container paths like `/home/ubuntu` or `/Users/<user>` placeholders).
2. Tracked archive/binary blobs (`.zip`, `.whl`, `.tar.gz`, `.tgz`, `.7z`, `.onnx`, `.hef`, `.dlc`, `.dxnn`, `.axm`).
3. Tracked active configuration or runtime files (`vendor_containers/*/cmon/config.yaml`, `.env`, `client.ini`).
4. Hardcoded token/secret patterns.

Optionally (`--include-git-history`), summarizes reachable Git history metadata (distinct commit
authors and any historical deleted archive blobs) for explicit owner review without rewriting Git history.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_EXTENSIONS = {
    ".zip",
    ".whl",
    ".tgz",
    ".7z",
    ".onnx",
    ".hef",
    ".har",
    ".dlc",
    ".dxnn",
    ".axm",
    ".tflite",
}

ALLOWED_HOME_NAMES = {
    "user",
    "username",
    "ubuntu",
    "developer",
    "runner",
    "root",
    "app",
    "toedge",
}

PERSONAL_PATH_RE = re.compile(
    r"(?:/Users/|/home/|C:\\\\Users\\\\)([A-Za-z0-9._-]+)",
)

SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(?:api_token|qai_hub_api_token|toedge_auth_token)\s*[:=]\s*['\"]([A-Za-z0-9_\-]{20,})['\"]"
)


def is_forbidden_tracked_path(rel_path: str) -> str | None:
    """Return a violation description if `rel_path` should never be tracked in Git, else None."""
    norm = rel_path.replace("\\", "/").lstrip("./")
    p = Path(norm)
    name_lower = p.name.lower()

    if norm == ".env" or name_lower == "client.ini":
        return f"Forbidden credential/environment file tracked: {norm}"
    if re.match(r"^vendor_containers/[^/]+/cmon/config\.yaml$", norm):
        return f"Mutable active vendor config tracked: {norm}"
    if norm.endswith(".tar.gz") or p.suffix.lower() in FORBIDDEN_EXTENSIONS:
        return f"Forbidden binary/archive artifact tracked: {norm}"
    return None


def scan_text_for_violations(text: str, rel_path: str) -> list[str]:
    """Scan file contents for personal host paths or hardcoded secret tokens."""
    issues: list[str] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for match in PERSONAL_PATH_RE.finditer(line):
            user_seg = match.group(1).strip()
            if user_seg.lower() not in ALLOWED_HOME_NAMES and not user_seg.startswith("<"):
                issues.append(
                    f"{rel_path}:{line_no}: Personal host path detected ('{match.group(0)}')"
                )
        for sec_match in SECRET_ASSIGNMENT_RE.finditer(line):
            val = sec_match.group(1)
            if "REDACTED" not in val.upper() and "EXAMPLE" not in val.upper() and "TOKEN" not in val.upper():
                issues.append(
                    f"{rel_path}:{line_no}: Potential hardcoded token assignment detected"
                )
    return issues


def scan_directory_tree(root: Path, relative_files: list[str] | None = None) -> list[str]:
    """
    Scan `relative_files` under `root` (or all non-git files under `root` if `relative_files` is None)
    and return a list of violation descriptions.
    """
    violations: list[str] = []
    if relative_files is None:
        files: list[str] = []
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if rel.startswith(".git/") or rel == ".git":
                continue
            files.append(rel)
    else:
        files = list(relative_files)

    for rel in files:
        path_err = is_forbidden_tracked_path(rel)
        if path_err:
            violations.append(path_err)
            continue
        full_path = root / rel
        if not full_path.is_file():
            continue
        try:
            content = full_path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        violations.extend(scan_text_for_violations(content, rel))
    return violations


def list_git_tracked_files(repo_root: Path) -> list[str]:
    """Return tracked files from `git ls-files` (falling back to directory walk if not a Git repo)."""
    try:
        res = subprocess.run(
            ["git", "ls-files"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        return [line.strip() for line in res.stdout.splitlines() if line.strip()]
    except Exception:
        return []


def summarize_git_history_review(repo_root: Path) -> dict[str, list[str]]:
    """
    Inspect reachable Git history for distinct author identities and historical deleted archive paths
    so the repository owner can decide whether to squash/filter history before public release.
    """
    authors: list[str] = []
    historical_archives: list[str] = []
    try:
        res_authors = subprocess.run(
            ["git", "log", "--all", "--format=%an <%ae>"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        authors = sorted({line.strip() for line in res_authors.stdout.splitlines() if line.strip()})
        res_files = subprocess.run(
            ["git", "log", "--all", "--pretty=format:", "--name-only", "--diff-filter=D"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        for line in res_files.stdout.splitlines():
            fname = line.strip()
            if not fname:
                continue
            if fname.endswith((".zip", ".whl", ".tar.gz", ".tgz")):
                if fname not in historical_archives:
                    historical_archives.append(fname)
    except Exception:
        pass
    return {
        "authors": authors,
        "historical_deleted_archives": sorted(historical_archives),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan repository for publication readiness.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root directory")
    parser.add_argument(
        "--include-git-history",
        action="store_true",
        help="Print a non-destructive summary of reachable Git history authors and deleted archives for owner review.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    tracked = list_git_tracked_files(root)
    violations = scan_directory_tree(root, tracked if tracked else None)

    if args.include_git_history:
        history_summary = summarize_git_history_review(root)
        print(f"Git history distinct authors ({len(history_summary['authors'])}):")
        for author in history_summary["authors"]:
            print(f"  - {author}")
        if history_summary["historical_deleted_archives"]:
            print("Historical deleted archive blobs reachable in Git history (review before public push):")
            for arc in history_summary["historical_deleted_archives"]:
                print(f"  - {arc}")

    if violations:
        print("PUBLICATION AUDIT FAILED:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    count = len(tracked) if tracked else 0
    print(f"OK: Publication hygiene check passed across {count} tracked files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
