# Changelog

All notable changes to ToEdge are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Web interface at `/app/` built with React, shadcn/ui and Tailwind CSS: vendor list, workspace (model and calibration upload with progress, SDK version, settings, readiness checklist, live export log and metrics), SDK management and a sortable, filterable history. Light and dark themes. `/` now opens it; the previous interface moved to `/classic`.
- JSON API at `/api/v1` and a UI-independent service layer (`app/services/`). Mutating requests require the `X-ToEdge-Client` header and a same-origin `Origin`.
- `make web` / `make web-dev`; the UI image builds the web interface in a Node stage; CI type-checks, lints and builds it.
- Overview home: readiness and export statistics, live "In progress" exports and SDK builds with elapsed time and latest log line, each target's last export, and recent exports.
- Run details panel (from History, the overview, search or a notification): throughput and latency with their provenance, settings, model I/O, calibration source, and artifacts with size and SHA-256.
- Compare 2–6 runs: throughput and latency bar charts that set hardware measurements apart from compiler estimates and warn when they are mixed or the models differ, plus a table view.
- Search and command menu (⌘K / Ctrl+K) for pages, targets, recent runs and theme; notifications when an export finishes elsewhere in the app.
- Workspace: per-setting "changed from default" markers with reset, export elapsed time and duration, current stage while running, and ⌘↵ / Ctrl+Enter to export.
- API: `GET /api/v1/history/{run_id}`; workspace fields carry `default` and `modified`; export status carries `started_at`, `finished_at` and `model_name`.

### Changed
- New theme: neutral charcoal surfaces, soft corners and a single orange accent, with a matching light mode. Colors, radii and fonts are defined only in `frontend/src/index.css`.
- New ToEdge logo: a joined T and E with a chip as the middle arm, used in the sidebar and as the browser icon.
- Pages use the full window width. The sidebar collapses to icons, and nested pages show a breadcrumb.
- Targets are cards that lead with the throughput of their latest export, above the recent exports and a chart of the last seven days.
- Workspace: settings are grouped in tabs, with the preprocessing preview beside its settings and the output name next to the Export button. Models and calibration images can be dropped onto the page, and on/off settings are switches.
- History can be sorted by model, throughput, latency and date. SDK management lists one toolchain per row.

### Fixed
- Settings can be saved again when using `make web-dev`; the dev proxy no longer rewrites the `Host` header.
- Installing an SDK version no longer deletes other installed versions of that SDK or force-removes running containers.
- SDK image rebuilds wait for layer-noise analyses that use the image.
- Runs still running when the UI restarted are finalized once their worker exits; cancelling an already-finished orphaned run records it in history instead of discarding it.
- Performance metrics are no longer lost when a run prints more than 1,000 log chunks after them.
- Hailo environment preflight probes the selected SDK version and mounts the worker code it needs.
- History-recording failures are logged and shown in the run log instead of being swallowed.

### Security
- Without `TOEDGE_AUTH_TOKEN`, requests must use a loopback `Host` header (DNS-rebinding guard); extra names via `TOEDGE_ALLOWED_HOSTS`.

### Performance
- Config edits no longer re-read and re-hash the model on every keystroke (metadata-keyed caches, input debounce, short Docker image-check cache).

## [0.1.0] - 2026-11-27

### Added
- **Unified Multi-Vendor Conversion Platform**:
  - Local Docker-isolated conversion pipelines for **Qualcomm QAIRT** (`.cpp` + `.bin`), **Qualcomm AI Hub** (`.dlc`, `.onnx`, `.tflite`), **Hailo DFC** (`.hef` + `.har`), **NXP eIQ / LiteRT** (`.tflite`), and **DEEPX DX-COM** (`.dxnn`).
  - Optional **ONNX Utilities** (`onnx-local:1.0`, `make build-onnx`) container and local fallback for ONNX graph profiling and `onnxsim` simplification.
- **Reproducibility & Provenance**:
  - Per-run output directory isolation (`output/runs/<run_id>/`), `artifact_manifest.json` with SHA-256 digests, and `run_manifest.json` capturing Docker image digests, input hashes, effective YAML config, and performance metric provenance (`estimated` vs `measured`).
  - Synthetic reference model and calibration generator (`scripts/generate_reference_example.py`) and automated dependency/build audit (`scripts/security_audit.py`).
- **Security & Operational Hardening**:
  - Default loopback-only UI binding (`127.0.0.1:8080`) with mandatory `TOEDGE_AUTH_TOKEN` enforcement for non-loopback binds.
  - Canonical workspace path containment (`app/core/workspace_paths.py`), upload size/count/archive validation (`app/core/upload_limits.py`), worker container deadlines/cancellation/restart reconciliation, and restrictive file-mode preservation during ownership repair.
