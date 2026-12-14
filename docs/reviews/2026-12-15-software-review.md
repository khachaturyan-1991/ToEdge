# ToEdge — Software Quality and Architecture Review

*Date: 2026-12-15 · Baseline: `main` @ `6855398` · Reviewer: Claude (Opus 5.5), with Ahmed Mahmoud*

This review covers correctness, architecture, code quality and performance across the whole repository.
Each finding is classified as one of:

- **Confirmed bug**: reproduced with a test.
- **Potential risk**: found by reading the code, not reproduced.
- **Missing functionality**.
- **Refactoring opportunity**.

Findings that are fixed in the accompanying PR say **Fixed in PR 1**. Everything else is roadmap.

---

## 0. Scope, method and limitations

**What was read**

- **Host application.** All of it: `app/main.py`, `app/core/*`, `app/vendors/*`, `app/ui/*`.
- **Tests.** About 7,100 lines and 110 tests.
- **Build and run files.** `Dockerfile.ui`, `compose.yaml`, `Makefile`, `setup.sh`, `startapp.sh` and the CI workflow.
- **In-container workers.** Everything under `vendor_containers/*`: scripts, Dockerfiles and the host ↔ container contract. A second reviewer pass covered these.

**How it was tested**

- The full suite ran on a scratch copy of the repository (Python 3.12, `requirements.txt`).
- Suspected defects were reproduced with focused tests (Appendix A). Those tests became `tests/test_review_regressions.py`.
- Performance numbers come from timing real code paths with Docker mocked. They measure the Python cost on the UI event loop and exclude Docker daemon latency.

**Limitations**

- No vendor SDK ran. The QAIRT, Hailo DFC, eIQ, DX-COM and AI Hub tool behaviour is inferred from the code. That applies in particular to calibration layouts (C-V4) and to which duplicated `.alls` line DFC honours (C-V3).
- No real GPU host and no real Docker daemon were used to time anything.
- The UI was exercised only through NiceGUI's in-process element tree (as `tests/test_upload_ui.py` does), never in a browser.
- Container findings marked "read" come from reading the code. The container repros used stubbed numpy, onnx and SDK modules, so they cover pure-logic paths only.

**Baseline suite result**

- 110 tests: 109 pass and 1 fails on macOS.
- The failure is C9 below: a `/var` vs `/private/var` path comparison. It is a test defect, not an app defect.

---

## 1. How the system works

```
Browser ──HTTP/WS──► NiceGUI (FastAPI) app/main.py
                       │ auth middleware (token required off-loopback)
                       ├─ /            landing: vendor cards (VendorAdapter registry)
                       ├─ /install     SDK uploads → ImageBuildJob (docker build via docker.sock)
                       ├─ /vendor/{s}  config form (adapter.config_fields) → config.yaml autosave
                       │               Export → ConversionJob   Analytics → AnalyticsJob
                       └─ /history     SQLite jobs/history.db + artifact downloads
ConversionJob / AnalyticsJob
  1. take the per-vendor export lock
  2. snapshot model/calibration/config into output/.jobs/<run_id>  (hardlinks)
  3. write .active_run.json, run vendor container (cmon bind-mounted at /workspace/cmon)
  4. stream stdout → logs; parse *_METRICS markers
  5. stage artifacts → output/runs/<run_id>, write run_manifest.json, record history row
```

The **VendorAdapter** contract (`app/vendors/base.py`) is the system's backbone:

- **Declarative `config_fields` drive the UI.** Each field declares its type, `visible_when`, `warning_when`, `options_for_version` and `on_change_updates`.
- **Hooks drive the jobs.** These are `docker_image`, `docker_command`, `artifact_candidates` and `analytics_*`.
- **Each vendor adapts in its own module.** Vendor-specific behaviour lives in `app/vendors/<vendor>.py` on the host and `vendor_containers/<vendor>/cmon/app/*` in the container.

---

## 2. Correctness

### C1 — Installing one SDK version deleted every other installed version · **High** · Confirmed bug · Fixed in PR 1

- **Location:** `app/core/image_builder.py`, `ImageBuildJob._cleanup_previous_installation` (old lines 360–419).
- **Problem:** before every build, the job removed every image whose tag started with the vendor repo prefix (`qairt-local:*`). It also force-removed every container that matched by name prefix or vendor label, including running ones. The removal happened before the build and there was no rollback.
- **Evidence:** building `qairt-local:2.52.0` removed `qairt-local:2.45` and `qairt-local:2.50.0`. When the build failed (network, bad wheel), no SDK was left at all. Repro R1.
- **Impact:**
  - A failed or cancelled upgrade leaves the vendor unusable.
  - The multi-version selector (`docker_version`) can never hold more than one version.
  - Running export containers of that vendor could be killed mid-run.
- **Fix:**
  - Remove only the target tag and alias tags of the same image object.
  - Never remove running containers.
  - `tests/test_export.py` is updated, and new tests cover the case where other versions must survive.

### C2 — A run still running at UI restart was never finalized, and Cancel then discarded the result · **High** · Confirmed bug · Fixed in PR 1

- **Location:** `app/core/converter.py`, `reconcile_workspace_active_run`, `cancel_active_workspace_run` and `reconcile_all_active_runs`.
- **Problem:**
  - At startup, reconciliation raises "still running" for a live worker and leaves `.active_run.json` in place.
  - Nothing reconciles it again after that, so the page shows "Exporting…" forever.
  - The only way out is **Cancel**. That path (`force_cancel=True`) clears the state *without finalizing*, even when the container had already exited with code 0.
- **Evidence:** repro R2. The worker exits 0 after the restart, and Cancel then returns `cancelled` with zero history rows.
- **Impact:** successful exports are lost from History. Artifacts are not staged into `runs/<id>` and no manifest is written.
- **Fix:**
  - New `reconcile_orphaned_runs()` runs every 15 s via `app.timer` and `run.io_bound`. It takes the vendor export lock without blocking, so it never races an in-process job.
  - Cancel on an orphan whose container has already exited now finalizes it (`finalize_exited_on_cancel`).

### C3 — Image rebuild could pull the image out from under a running analytics worker · **Medium** · Potential risk → fixed · Fixed in PR 1

- **Location:** `ImageBuildJob.start` checked `is_vendor_export_running` only.
- **Problem:** `AnalyticsJob` shares the export lock but is a different registry. Analytics for NXP, Qualcomm and DEEPX runs in the **ONNX** image, so rebuilding `onnx-local` never checked them. Combined with C1's force-removal, a running analytics container could be killed.
- **Fix:**
  - `AnalyticsJob` now records `target_image`.
  - A build is refused while an analytics job uses that image, or has not resolved its image yet.

### C4 — Performance metrics were lost on long logs · **Medium** · Confirmed bug · Fixed in PR 1

- **Location:** `ConversionJob.logs = deque(maxlen=1000)`; `_record_history` → `extract_performance_details(self.logs)`.
- **Problem:** metric markers (`HAILO_METRICS_JSON`, `QAIHUB_METRICS`, …) are parsed from the bounded deque after the run. More than 1,000 chunks after the marker evicts it.
- **Evidence:** repro R5. FPS and latency come back `None`.
- **Fix:**
  - Marker lines are collected while streaming, in a separate list that is not bounded.
  - The collector handles chunks that split a line.

### C5 — Hailo environment preflight probed the wrong image and could never run · **Medium** · Confirmed bug · Fixed in PR 1

- **Location:** `app/vendors/hailo.py`, `run_preflight`.
- **Problem:**
  - It used `self.docker_image()` (the default), not the SDK version selected in the config. Repro R6: config 3.33.0 launched `hailo-local:5.3`.
  - The container review found a second problem. `python3 -m app.main --preflight` ran with no volumes and no working dir, but the Hailo image ships only the DFC wheel, so `app` is not importable. That gives `ModuleNotFoundError`, then `None`, then a silent assumption of CPU.
- **Fix:**
  - Preflight now takes `config`, resolves the selected image and mounts `cmon/app` read-only.
- **Related, not fixed:** GPU is requested only for preflight. Conversion and analytics `run_kwargs` never pass `use_gpu`, so an in-run preflight on a GPU host still reports CPU (roadmap B4).

### C6 — History write failures were silent · **Medium** · Confirmed (by reading) · Fixed in PR 1

- **Location:** `ConversionJob._record_history` and `_finalize_reconciled_run` both ended in `except Exception: pass`.
- **Impact:** a locked or full SQLite database, or a manifest serialization error, makes a finished run vanish from `/history` with no trace.
- **Fix:** the error is logged with a traceback, and a warning line is added to the run log.

### C7 — Hailo effective `.alls` gets duplicate `model_optimization_flavor` lines · **Medium** · Confirmed bug (container repro)

- **Location:** `vendor_containers/hailo/cmon/app/converter.py`, `_run_optimize_stage`. The host mirror `app/vendors/hailo.py` does the same.
- **Problem:** the bundled `model_script.alls` already contains `model_optimization_flavor(...)`. The code appends another line rather than replacing it.
  - Example: after the user selects level 0, the script holds `...level=2...` followed by `...level=0...`, while the logs say "requested=0".
- **Impact:** which line DFC honours is not guaranteed. The reported optimization level can differ from what is applied.
- **Recommendation:** replace the flavor statement in place, as `patch_alls_normalization` already does. Do it in one shared module (see A6).

### C8 — Qualcomm QAIRT ignores `calibration.normalization` · **High** · Contract drift (read and grep)

- **Location:** the UI fields and warnings are in `app/vendors/qualcomm.py`. The container (`vendor_containers/qualcomm/cmon/app/convert.py`, `2raw.py`) never reads the key.
- **Impact:**
  - Any preset other than `zero_one` produces a "successful" export calibrated on the wrong input range.
  - The ONNX sensitivity analytics *do* apply the preset, so analytics and export disagree.
- **Recommendation:** pick one of these:
  - Implement normalization in `2raw.py`, or add `--custom_io` plus a normalization op.
  - Or make `config_error` reject the unsupported presets until normalization is implemented.
- Not changed in PR 1, because the correct QAIRT behaviour must be confirmed with the SDK.

### C9 — Analytics: separate dataset directory silently ignored (Hailo); comma custom normalization dropped (ONNX) · **Medium** · Confirmed (container repros)

- **Hailo dataset directory:**
  - The Hailo worker accepts only `<analytics.dataset_directory>/data.npy`.
  - The host treats `images/` or `*.npy` as a valid "separate" set, so `run_identity` says *separate* while the worker used calibration data.
- **ONNX custom normalization:**
  - `sensitivity.py::_resolve_normalization_mean_std` accepts only lists.
  - The UI text field and the host validator accept `"123.675, 116.28, 103.53"`, so analytics run unnormalized with no warning.
- **Synthetic-data flags missing:** the ONNX summary has no `dataset_source`, `is_synthetic` or `coverage_status`. The UI never labels NXP, Qualcomm or DEEPX analytics on synthetic data as "smoke test only".
- **Recommendation:**
  - Share one triplet parser between host and container.
  - Emit the same summary keys as Hailo.
  - Have the host prepare `analytics_data/data.npy`, or warn when it is missing.

### C10 — Low-severity defects

| # | Location | Problem | Status |
|---|---|---|---|
| C10a | `tests/test_analytics.py:1039` | Compares `/var/…` with `/private/var/…` on macOS | Fixed in PR 1 |
| C10b | `app/core/converter.py` reconcile | Dead expression `exit_code if exit_code == 0 and c_status == "exited" else 1` inside the `not_found` branch always yields 1 | Simplified in PR 1 |
| C10c | `app/core/config.py:108–117` | The `save_config` merge path swallows exceptions and then overwrites, so an external edit can be lost silently | Roadmap |
| C10d | `ui/components.py` header | Theme toggle only flips a body class and is not persisted | Fixed by PR 2 UI |
| C10e | Hailo `converter.py:1222` | Stale `data.npy` path returned when stacking; `_make_random_calib_dataset` crashes with no inputs; analytics overwrite a user-supplied input HAR | Roadmap |
| C10f | `qaihub/convert.py` | FPS derived as `1e6/latency` and labelled `measured` | Roadmap |

### Risks (not reproduced)

| # | Risk | Where | Note |
|---|---|---|---|
| R-a | **DNS rebinding.** A web page whose domain resolves to 127.0.0.1 could drive the unauthenticated local UI | `app/main.py` middleware | **Fixed in PR 1**: Host allowlist when no token is set (`TOEDGE_ALLOWED_HOSTS` for extra names) |
| R-b | Upload size limits are checked only after the whole upload is received | `app/core/upload_limits.py` | Use Starlette's streaming limit or a reverse-proxy cap |
| R-c | `DockerRunner.host_path` depends on `HOSTNAME` equalling the container id | `docker_runner.py:163` | Fails with a custom `hostname:` in compose; prefer `/proc/self/mountinfo` or an explicit env var |
| R-d | Host imports container code (`vendor_containers.onnx…profiler`); `Dockerfile.ui` does not copy `vendor_containers` | `onnx_profiler.py` | Works only through the compose bind mount |
| R-e | The build "rotates" a wedged lock instead of waiting | `image_builder._acquire_build_slot` | Two builds can overlap if the old one ignores cancellation |
| R-f | The tracked `.dockerignore` is rewritten during builds | `image_builder.py` | A crash mid-build leaves a dirty working tree; build from a temp context instead |
| R-g | QAIRT calibration raw files are NCHW; the converter may expect NHWC | `qualcomm/cmon/app/2raw.py` | Verify against the QAIRT docs |
| R-h | NXP: an NHWC ONNX input is mis-transposed by onnx2tf | `nxp/cmon/app/converter.py` | Pass `keep_shape_absolutely_input_names`, or reject NHWC on the host |
| R-i | Supply chain: `onnx/Dockerfile` leaves `aimet-onnx` unpinned; `nxp/Dockerfile` uses `--extra-index-url` (dependency confusion) | Dockerfiles | Pin versions, hash-lock, use `--index-url` only for eIQ |
| R-j | Per-run intermediates (`calibration_raw/*.raw`, about 490 MB per run at 100 samples) accumulate under `output/runs` | all workers | `_prune_old_subdirs` doesn't cover `runs/` |

---

## 3. Architecture and code quality

### A1 — `app/ui/pages.py` is a 2,400-line monolith of nested closures · **High** · Refactoring opportunity

- `vendor_config_page` alone is about 1,070 lines of closures sharing `nonlocal` state.
- An untyped `select_updaters` dict doubles as a message bus with magic keys: `__refresh_analytics_panel__`, `__field_updaters__`, `__refresh_advanced_state__`, `__refresh_analytics_logs__` and others.
- **Why it matters:**
  - Behaviour is untestable except by rendering the whole page.
  - Business rules (readiness, freshness, preflight) are mixed with widget code. That mixing is the root cause of P1: every UI event recomputes domain state synchronously.
- **Recommendation (incremental):**
  - Extract a `WorkspaceService` for each vendor that owns the config, readiness, jobs and analytics state, with no UI imports.
  - Expose it through a JSON API.
  - Render with a thin UI. PR 2 does exactly this.

### A2 — `ConversionJob` and `AnalyticsJob` duplicate the job lifecycle · **Medium** · Refactoring opportunity

- Locking, snapshotting, container start, log streaming, timeout watchdog, cancel and cleanup exist twice (about 600 and 500 lines). The copies have already drifted: analytics has no persisted active-run state, so a UI restart orphans analytics workers.
- **Recommendation:** extract a `WorkerJob` base (template method) with `prepare()`, `command()` and `finalize()` hooks.

### A3 — Duck typing instead of the adapter contract · **Medium**

- There are 62 `hasattr/getattr(adapter, …)` probes for methods that `VendorAdapter` already defines with defaults.
- **Recommendation:** call the base methods directly, and keep `getattr` only for genuinely optional plugin hooks.

### A4 — Vendor slugs hard-coded in generic layers · **Medium**

- Examples:
  - `converter.py` around lines 1110–1195.
  - `build_history_download_response`, which hard-codes `("hailo","nxp","deepx")`.
  - The history filter options in `pages.py:2158`.
- **Recommendation:** move each of these into an adapter property such as `supports_latest_alias` or `history_label`.

### A5 — Install page duplication · **Low**

- The Qualcomm-zip and Hailo-whl upload handlers are near copies (`pages.py:219–307` and `318–406`).
- The hidden-`<input type=file>` bridge is repeated 5 times.
- The ONNX utility card duplicates the vendor card.

### A6 — Host ↔ container logic duplicated · **Medium**

- About 400 lines of Hailo `.alls` helpers are "kept in sync" by comment between the host and the container.
- Five letterbox/preprocessing implementations exist in the containers. None honours `calibration.preprocessing`, and they are reached only in fallback paths.
- **Recommendation:**
  - One shared module, imported by the host as it already does for the ONNX profiler.
  - Delete the fallbacks and fail clearly when the host-generated `.npy` is missing.

### A7 — Error handling style · **Medium**

- There are 92 `except Exception:` blocks, 54 of them `pass`.
- Many are legitimate best-effort cleanup. Several hide real failures (C6, C10c).
- **Recommendation:** use the module logger everywhere, and swallow only in `finally` cleanup.

### A8 — Styling and tooling · **Low**

- `style.css` has 93 `!important` overrides fighting Quasar.
- `tokens.css` references a gitignored `DESIGN.md`.
- CI runs unittest only: no linter, formatter or type check. Adding `ruff` and `pyright --basic` would catch unused imports and attribute typos cheaply.

---

## 4. Performance

Measured numbers are marked **(measured)**. Everything else is theoretical and deliberately not optimized.

### P1 — One keystroke in a config field blocked the UI event loop for up to 0.4 s · **High** · (measured) · Fixed in PR 1

- **Trace:** a keystroke in *Output Name* runs `_autosave` → `save_config` → `update_export_state()`. That calls `check_vendor_image` ×2 (Docker API) and `inspect_inputs` ×2 (`onnx.load` plus `check_model`). It also calls `build_analytics_run_identity`, which SHA-256s the **whole model and dataset**. `wrapped_autosave` then refreshed the advanced state a second time.
- **Measured** with Docker mocked:

  | Model size | Before | After |
  |---|---|---|
  | 64 MiB | 59 ms | — |
  | 512 MiB | 417 ms | **7 ms** |

- Unit costs (R4) for a 512 MiB model: SHA-256 takes 201 ms and `inspect_inputs` takes 134 ms.
- Separately, the 0.5 s page timer re-derived the analytics state forever once any analytics job had existed.
- **Fixes:**
  - Metadata-keyed caches (`app/core/file_cache.py`) for file and directory hashes and for `inspect_inputs`. The key is size, inode, mtime and ctime in ns, and results are deep-copied.
  - A 3 s TTL cache for image checks, invalidated by builds and removals.
  - Text and number inputs debounce 400 ms client-side.
  - The duplicate refresh is removed.
  - The timer refreshes analytics logs only while a job runs.

### P2 — Page render blocks the event loop · **Medium** · (measured)

- Rendering `vendor_config_page` takes 0.34–0.58 s per step, with Docker mocked and tiny models (asyncio slow-callback warnings).
- On page load, `inspect_current_model` starts an **ONNX profiler container** (`run_onnx_profiler`) every time.
- **Recommendation:** cache profiler output by model hash. PR 1's caches help the repeat cost, and the service/API split in PR 2 moves this work off the render path.

### P3 — Theoretical, not changed

- `history_db.init_db` runs DDL on every call.
- `stage_run_artifacts` hashes artifacts with `read_bytes()`, which loads a whole multi-GB HEF or DLC into memory.
- `get_vendor_adapter` instantiates all five adapters per call, and `load_template_defaults` re-parses YAML per call.

None of these was measured as a bottleneck. The `read_bytes()` hashing is the one worth fixing first, because it is a memory risk rather than a speed issue.

---

## 5. What is done well (preserve)

- **Adapter contract.** Declarative `config_fields` keep vendor knowledge out of the UI, and adding a vendor is mostly one module.
- **Path containment.** `resolve_cmon_path`, `is_approved_artifact_path` and `validate_output_name` are used consistently.
- **Reproducibility.**
  - Per-run input snapshots use hardlinks.
  - `run_manifest.json` records image provenance, config, model and dataset hashes, and the git revision.
  - Atomic writes (`mkstemp`, `fsync`, `os.replace`) are used for config, state and summaries.
- **Fail-closed cancellation.** State is preserved when container termination cannot be confirmed.
- **Honest metrics.** `hardware_measured`, `compiler_estimate` and `unavailable` provenance labels are kept, and nothing invents FPS.
- **Freshness identity.** Analytics reports are bound to a hash of model, dataset, config and script, stale ones are marked, and applying a stale one is blocked.
- **Security basics.**
  - Non-loopback binds require a token, compared in constant time.
  - Secrets are redacted from build logs.
  - Uploads are zip- and wheel-validated.
  - No `shell=True` anywhere, `np.load` without pickle, and a tar-slip-safe HAR read.
- **Test breadth.** Most of the job, reconcile, upload and vendor paths are covered.

---

## 6. Overall assessment

The core pipeline is the most valuable part of the codebase:

- the adapter contract
- the snapshotted, reconciled, provenance-stamped runs

It is carefully engineered. Its weak points are at the edges:

- **Lifecycle edge cases:** restart (C2), rebuild (C1, C3) and long logs (C4).
- **Host ↔ container contract drift** (C5, C7–C9). Nothing tests the contract end to end.
- **The UI layer.** Domain logic is mixed into 2,400 lines of closures, which causes both the performance problem (P1) and the testing difficulty.

| Component | Verdict |
|---|---|
| `VendorAdapter` contract, path containment, run snapshots and manifests, history DB schema | **Preserve** |
| `ConversionJob`/`AnalyticsJob`, `image_builder`, `docker_runner` | **Improve**: shared job base, real orphan handling, temp build contexts |
| Host ↔ container shared logic (`.alls`, normalization, preprocessing) | **Improve**: one shared module plus contract tests |
| `app/ui/pages.py` / `components.py` | **Redesign**: service layer, JSON API, component UI (PR 2) |

---

## 7. Prioritized roadmap

### Bug fixes

| Priority | Item | Status |
|---|---|---|
| B1 | C1, C2, C3, C4, C5, C6, R-a, C10a/b | **Done in PR 1** |
| B2 | C8: Qualcomm normalization (implement it, or block unsupported presets) | Next |
| B3 | C7: duplicate `.alls` flavor; C9: analytics dataset and normalization parity | Next |
| B4 | Request GPU for Hailo conversion and analytics when available | Next |
| B5 | C10c: config merge must not swallow errors; C10e Hailo worker defects | Soon |
| B6 | R-b streaming upload limits; R-f build from a temp context; R-c robust `host_path` | Soon |
| B7 | R-g/R-h: verify QAIRT and NXP input layouts with the SDKs | Needs SDK |

### Architecture

1. **Service layer and JSON API**, then the new UI, with NiceGUI kept as `/legacy` during the transition. *PR 2.*
2. A `WorkerJob` base class for export and analytics. This also gives analytics persisted run state.
3. Replace `hasattr` probing with contract calls. Move vendor slugs out of the generic layers.
4. A shared host ↔ container module for `.alls`, normalization and preprocessing, plus contract tests that run each worker's argument and config parser against the host's generated config.
5. CI: `ruff`, `pyright`, the frontend build and type check, Dockerfile pinning.

### Performance

1. **Done in PR 1:** keystroke fan-out (P1).
2. Cache ONNX profiler results by model hash, so page load no longer starts a container (P2).
3. Hash artifacts by streaming in `stage_run_artifacts` (memory).
4. Only if measured: run `init_db` once and cache the adapter registry.

---

## Appendix A — Reproductions

All of these live in `tests/test_review_regressions.py` (inverted to assert the fixed behaviour):

| Repro | Defect | Assertion before fix | After fix |
|---|---|---|---|
| R1 | C1 | Building `qairt-local:2.52.0` removes 2.45 and 2.50.0 | Nothing removed except the target and its aliases |
| R2 | C2 | Live at restart → exit 0 → Cancel ⇒ `cancelled`, 0 history rows | Finalized by the periodic reconciler, or on Cancel |
| R3 | P1 | One keystroke: 2× image check, 2× inspect, 1× full hash; 417 ms at 512 MiB | 7 ms |
| R5 | C4 | Metric marker lost after 1,000 later chunks | Kept |
| R6 | C5 | Config 3.33.0 → preflight starts `hailo-local:5.3` | `hailo-local:3.33.0` with the worker mounted |
