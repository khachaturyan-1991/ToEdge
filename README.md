![ToEdge Vendor Selection UI](docs/assets/ui-overview.png)

# ToEdge

**ToEdge** is a local-first workbench for converting ONNX models into quantized, deployable binaries across edge AI accelerators—including Qualcomm, Hailo, NXP, and DEEPX.

Upload a model, prepare calibration data, and configure target hardware from one unified browser interface without manually installing conflicting vendor toolchains. Every conversion is tracked in a built-in history with performance metrics, making it easy to compare targets and download ready-to-run artifacts.

```mermaid
flowchart LR
    A("<b>Input</b><br/>ONNX Model<br/>+ Calibration")
    B("<b>⚡ ToEdge</b><br/>Configure<br/>Quantize<br/>Compile<br/><i>Qualcomm<br/>Hailo<br/>NXP<br/>DEEPX</i>")
    C("<b>Edge Artifacts</b><br/>.hef<br/>.tflite<br/>.dxnn<br/>.dlc<br/>.cpp/.bin")

    A ==> B ==> C

    classDef input fill:#1e293b,stroke:#64748b,stroke-width:2px,color:#f8fafc;
    classDef core fill:#3b5ae0,stroke:#8da4ff,stroke-width:2px,color:#ffffff;
    classDef output fill:#065f46,stroke:#34d399,stroke-width:2px,color:#ecfdf5;

    class A input;
    class B core;
    class C output;
    linkStyle default stroke:#6b8aff,stroke-width:2px;
```

Currently implemented NPU export backends:

- **Qualcomm QAIRT / QNN** (`qairt-local:<version>`) — converts and quantizes an ONNX model into **QNN `.cpp` model source and `.bin` weight files** via `qnn-onnx-converter` (note: downstream `qnn-model-lib-generator` / `qnn-context-binary-generator` compilation to a target SoC context binary is not invoked by the worker).
- **Qualcomm AI Hub (`qai-hub`)** (`qaihub-local:1.0`) — submits ONNX models to Qualcomm AI Hub for cloud compilation targeting Snapdragon devices (`--target_runtime` in `qnn_dlc`, `precompiled_qnn_onnx`, `tflite`, or `onnx`) and runs cloud device profiling (note: cloud compilation does not consume local calibration folders or bitwidth selectors).
- **Hailo Dataflow Compiler (DFC)** (`hailo-local:<version>`) — translates, optimizes/quantizes (using an uploaded `.alls` model script, interactive **Optimization Level** and **Compression Level** sliders, and stacked `calibration/data.npy`), compiles an ONNX model into a **Hailo `.hef` binary** alongside `.parsed.har`, `.optimized.har`, and compiler logs, and runs DFC HAR performance profiling.
- **NXP eIQ / LiteRT (Generic TFLite)** (`nxp-local:1.0`) — converts an ONNX model to a TensorFlow `SavedModel` (`onnx2tf`) and quantizes it into a **generic INT8 (`W8/A8`) or FP16 (`W16/A16`) `.tflite` model** (note: does not invoke board-specific NXP Neutron/Vela compilation or verify NPU delegate partitioning).
- **DEEPX DX-COM (`dxcom`)** (`deepx-local:1.0`) — quantizes (`INT8` via `ema` or `minmax` calibration) and compiles an ONNX model into a **DEEPX `.dxnn` NPU binary** targeting `DX-M1`.

## Capabilities

- **Vendor Landing Page (`/`)**: Displays live Docker image readiness badges (`● Ready` or `▲ Not installed`) in the top-right corner of each vendor card (**Qualcomm**, **Qualcomm AI Hub**, **Hailo**, **NXP**, **DEEPX**), with full keyboard navigation (`Tab`, `Enter`, `Space`). Clicking an unbuilt vendor card routes directly to `/install`.
- **In-App SDK Container Installer (`/install`)**:
  - Displays available host disk space and per-vendor build cards with live autoscrolling build logs.
  - **Qualcomm**: Accepts an in-browser QAIRT `.zip` upload (`vendor_containers/qualcomm/`) and builds `qairt-local:<version>` derived from the archive filename when you click **Install**.
  - **Qualcomm AI Hub**: Builds `qaihub-local:1.0` (`qai-hub`) and configures your masked **AI Hub API Token** inside the persistent `~/.qai_hub` Docker volume (`qaihub_config`) without writing raw tokens to `.env` or `config.yaml`.
  - **Hailo**: Accepts an in-browser `.whl` upload (`hailo_dataflow_compiler-*.whl` saved into `vendor_containers/hailo/`) and builds `hailo-local:<version>` when you click **Install**.
  - **NXP**: One-click build for `nxp-local:1.0` (`onnx2tf` + TensorFlow / LiteRT).
  - **DEEPX**: One-click build for `deepx-local:1.0` (`dx-com` / `dxcom`).
  - **ONNX Utilities**: Optional helper container (`onnx-local:1.0`) providing isolated ONNX graph profiling and `onnxsim` model simplification (with automatic in-process fallback when not installed).
  - **Remove SDKs**: One-click removal of installed vendor Docker images (single version or all versions) to reclaim disk space.

## Security, Trust Model & Cloud Behavior

- **Local-Only Default (`127.0.0.1`)**: By default, `compose.yaml` and `app/main.py` bind ToEdge strictly to the host loopback interface (`127.0.0.1:8080`). A default deployment is unreachable from other machines on the network.
- **Trusted Local-User Threat Model & Docker Privileges**: The `ui` service mounts the host Docker socket (`/var/run/docker.sock`) and writable vendor workspaces so it can build/remove SDK images and launch conversion containers. Worker containers provide **dependency and toolchain isolation, not a security sandbox** for untrusted third-party uploads. Only upload SDK archives (`.zip`, `.whl`), model scripts (`.alls`), and `.onnx` models from trusted sources.
- **Explicit Protected Configuration for Non-Loopback Access**: Starting ToEdge with a non-loopback `TOEDGE_BIND_ADDRESS` or `TOEDGE_HOST` (such as `0.0.0.0`) is rejected at startup unless a non-empty `TOEDGE_AUTH_TOKEN` is set. When `TOEDGE_AUTH_TOKEN` is configured, all UI pages, SDK install/remove routes, and artifact download endpoints require HTTP Basic (any username, token as password) or `Authorization: Bearer <TOEDGE_AUTH_TOKEN>` authentication.
- **Qualcomm AI Hub (`qaihub`) Cloud Behavior**: Unlike the local Docker compilers (`qualcomm`, `hailo`, `nxp`, `deepx`), the `qaihub` worker uploads the selected `.onnx` model to Qualcomm AI Hub's cloud service using the API token stored in the named `qaihub_config` Docker volume (mounted at `/root/.qai_hub/client.ini` by both the UI worker and `vendor_containers/qaihub/compose.yaml`) to perform remote compilation and target-device profiling. Removing the `qaihub-local:1.0` image on `/install` does not delete the `qaihub_config` credential volume; to wipe stored AI Hub credentials, run `docker volume rm qaihub_config`. Do not submit confidential or restricted models to `qaihub` unless authorized for Qualcomm AI Hub cloud processing.
- **Compact ONNX Upload & Tensor Inspection**:
  - Upload a self-contained `.onnx` model via **Choose ONNX model** / **Replace model** and automatically extract every runtime input's name, shape, and data type.
  - **Dynamic Batch Pinning (`axis 0 -> 1`)**: Models with a dynamic batch dimension on axis `0` (e.g. `["batch", 3, 224, 224]` or `[None, 3, 224, 224]`) are automatically pinned to batch size `1` (`dynamic batch -> [1, 3, 224, 224]`) across calibration generation and all five vendor backends. Non-batch dynamic dimensions (`index >= 1`), unknown rank, scalar shapes, and zero or negative dimensions are still strictly rejected.
- **Unified Calibration Pipeline (`app/core/calibration_pipeline.py`)**:
  - Upload a folder of calibration images (`.png`, `.jpg`, `.jpeg`) via **Choose calibration folder** and automatically letterbox-resize (`fill=114`) and convert them to `.npy` tensors matching the model's extracted input dimensions and layout (`NCHW` vs `NHWC`):
    - **Qualcomm (`qualcomm`)**: Writes per-sample `float32`/`float16` tensors (`00000.npy`, `00001.npy`, …) matching the model's `NCHW` (`[1, 3, H, W]`) or `NHWC` (`[1, H, W, 3]`) layout normalized to `[0, 1]` into `vendor_containers/qualcomm/cmon/calibration/`.
    - **Hailo (`hailo`)**: Compresses up to 1024 images into a single stacked `NHWC` `uint8` array (`data.npy`, shape `[N, H, W, 3]`) in `vendor_containers/hailo/cmon/calibration/data.npy`.
    - **NXP (`nxp`)**: Writes up to 100 per-sample letterboxed `float32` tensors (`00000.npy`, `00001.npy`, …) normalized to `[0, 1]` into `vendor_containers/nxp/cmon/calibration/` (transposed to `NHWC` `[1, H, W, 3]` by the NXP representative dataset loader).
    - **DEEPX (`deepx`)**: Writes up to 100 per-sample letterboxed tensors into `vendor_containers/deepx/cmon/calibration/` and materializes letterboxed `(W, H)` `.png` calibration samples for `dxcom`.
    - **Qualcomm AI Hub (`qaihub`)**: Cloud compilation does not use local calibration tensors.

## Backend Compatibility & Verification Matrix

| Backend (`slug`) | Default Image & Tested Baseline | Supported ONNX Input Contract | Effective Precision & Target Controls | Primary Output Artifacts (Isolated under `output/runs/<run_id>/`) | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qualcomm QAIRT** (`qualcomm`) | `qairt-local:2.45` (QAIRT `2.45.0.260326`) | Single static `float32` / `float16` tensor; image folder upload requires 4D batch-1 RGB (`[1,3,H,W]` or `[1,H,W,3]`) | `weights_bitwidth` (`4, 8, 16`), `act_bitwidth` (`8, 16`), `float_bitwidth` (`16, 32`) | `<name>.cpp` + `<name>.bin` (QNN C++ graph & weights; not a compiled SoC context binary) | Orchestration, layout alignment, and `2raw.py` tested in CI; full `qnn-onnx-converter` requires user-supplied `QAIRT_ZIP` |
| **Qualcomm AI Hub** (`qaihub`) | `qaihub-local:1.0` (`qai-hub==0.28.0`) | Single static `float32` / `float16` tensor | `target.device`, `target.os`, `target.chipset`, `target.runtime` (`qnn_dlc`, `precompiled_qnn_onnx`, `tflite`, `onnx`) | `<name>.dlc`, `<name>.onnx`, or `<name>.tflite` + `qaihub_jobs.json` + cloud profile latency/FPS | Orchestration and response parsing tested in CI; live compilation requires `QAI_HUB_API_TOKEN` and network access |
| **Hailo DFC** (`hailo`) | `hailo-local:5.3` / `5.5.0` (Hailo DFC `5.3.0` / `5.5.0`; `3.x` for Hailo-8) | Single static 4D batch-1 RGB tensor (`[1,3,H,W]` or `[1,H,W,3]`, `float32`/`float16`) | `hardware.hw_arch` (`hailo10h`/`15h`/`15l` on 5.x; `hailo8`/`8l`/`8r` on 3.x), `.alls` script, `optimization_level` (`0–4`), `compression_level` (`0–5`) | `<name>.hef`, `<name>.parsed.har`, `<name>.optimized.har` + DFC HAR profile latency/FPS | UI, `.alls` flavor parsing, and HAR metric extraction tested in CI; full compilation requires user-supplied `HAILO_WHL` |
| **NXP eIQ / LiteRT** (`nxp`) | `nxp-local:1.0` (`onnx2tf==1.26.3`, `tensorflow==2.18.0`) | Single static 4D batch-1 RGB tensor (`[1,3,H,W]` or `[1,H,W,3]`, `float32`/`float16`) | `W8/A8` (full INT8 with letterboxed representative dataset) or `W16/A16` (FP16) | `<name>.tflite` (generic TFLite; board-specific Neutron/Vela delegation unverified) | Dataloader, precision validation, and artifact isolation tested in CI; full `onnx2tf` conversion requires `nxp-local:1.0` image |
| **DEEPX DX-COM** (`deepx`) | `deepx-local:1.0` (`dx-com==2.4.0`) | Single static 4D batch-1 RGB tensor (`[1,3,H,W]` or `[1,H,W,3]`, `float32`/`float16`) | `target.npu` (`DX-M1`), `calibration.method` (`ema`, `minmax`), `calibration.num_samples` (`INT8`) | `<name>.dxnn` + `dx_config.json` | Config generation, stale-output guard, and input preparation tested in CI; full compilation requires `deepx-local:1.0` image |
- **Hailo Model Script Viewer & Discrete Optimization/Compression Sliders**:
  - Upload a `.alls` script via **Choose model script (.alls)** and inspect its contents inside a foldable **View model script** panel.
  - Automatically parses `model_optimization_flavor(optimization_level=..., compression_level=...)` from the uploaded `.alls` script to sync the discrete **Optimization Level** (`0–4`) and **Compression Level** (`0–5`) sliders.
  - Any subsequent slider adjustments autosave to `config.yaml` and are appended after `model_script.alls` during `optimize_har`, overriding the script's flavor values.
- **Sticky Bottom Export Bar**:
  - Displays live readiness diagnostics (explaining any missing model or required fields), target artifact hint, an **Export log** drawer toggle, and the primary **Export** action button.
- **SQLite Conversion History & Artifact Downloads (`/history`)**:
  - Automatically logs every completed or failed conversion run to `jobs/history.db` (`app/core/history_db.py`) with local timestamp, original `.onnx` filename, two-line input/output tensor metadata (`in: ...` / `out: ...`), vendor + quantization/optimization summary, status, and output file paths.
  - Clicking a saved model name in `/history` downloads the compiled binary directly (`FileResponse` for `.hef` / `.tflite`, or a packaged `.zip` archive for multi-file Qualcomm `.cpp` + `.bin` outputs) via `/api/history/{run_id}/download` so you can save it to any folder on your computer.
  - Multi-select rows to delete past history entries, with an optional *"Also delete output files from disk"* toggle.

Multiple inputs are supported for inspection and configuration storage. **Multi-input export is blocked** because the calibration pipeline targets single-input vision models (`4D` RGB input with fixed positive non-batch dimensions, optional dynamic batch axis `0` pinned to `1`, and dtype `float32` or `float16`).

## Requirements

- Docker Engine or Docker Desktop running, with Docker Compose v2.
- Host OS: Linux (`x86_64` or `arm64`) or macOS (Apple Silicon / Intel) with support for `linux/amd64` containers (`TARGET_PLATFORM=linux/amd64`).
- Host resources: at least **8 GB RAM** (16 GB+ recommended for Hailo DFC and NXP TensorFlow/onnx2tf builds/conversions) and **15–30 GB free disk space** per heavy vendor SDK image (`qualcomm`, `hailo`, `nxp`).
- Internet access for initial UI/Python package builds and `qaihub` cloud jobs.
- **Qualcomm QAIRT Archive (Private / Not Committed)**: Building `qairt-local:<version>` requires a local QAIRT SDK `.zip` (default `v2.45.0.260326.zip` via `QAIRT_ZIP` in `.env`), uploaded on `/install` or placed in `vendor_containers/qualcomm/` (excluded from Git via `.gitignore`).
- **Hailo SDK Wheel (Private / Not Committed)**: Building the Hailo container requires `hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl` or `hailo_dataflow_compiler-5.5.0-py3-none-linux_x86_64.whl` (or another version via `HAILO_WHL`), uploaded on `/install` or placed in `vendor_containers/hailo/` (excluded from Git via `.gitignore`).

#### Obtaining Vendor SDKs
| Vendor | Required Input | Where to Get It |
| ------ | ------ | ------ |
| **Qualcomm QAIRT** | QAIRT `.zip` (e.g. `v2.45.0.260326.zip`) | [Qualcomm AI Runtime SDK](https://www.qualcomm.com/developer/software/qualcomm-ai-runtime-sdk-qairt) or [Qualcomm Package Manager](https://qpm.qualcomm.com) (Qualcomm ID required) → upload on `/install`. |
| **Qualcomm AI Hub** | API Token | Sign in at [aihub.qualcomm.com](https://aihub.qualcomm.com) → **Account → Settings → API Token** → paste on `/install`. |
| **Hailo DFC** | `hailo_dataflow_compiler-*.whl` | [Hailo Developer Zone](https://hailo.ai/developer-zone/software-downloads/) (account required; 5.x for Hailo-10/15, 3.x for Hailo-8) → upload on `/install`. |
| **NXP eIQ / LiteRT** | None | One-click build on `/install`. |
| **DEEPX DX-COM** | None | One-click build on `/install` (pulls `dx-com` from PyPI). |

## Quick start

From the repository root, run:

```sh
bash startapp.sh
```

`startapp.sh` automatically:
1. Runs `./setup.sh` to create `.env` (from `.env.example`), initialize `vendor_containers/<vendor>/cmon/` directories, and copy clean default `config.yaml` files from `config_templates/`.
2. Checks which local vendor images are already built (without forcing heavy SDK builds at startup).
3. Starts only the `ui` container in the background on [http://127.0.0.1:8080](http://127.0.0.1:8080).

Open [http://127.0.0.1:8080](http://127.0.0.1:8080) in your browser:
- Click **Install SDKs** in the top-right header (or click any vendor card marked `▲ Not installed`) to build only the vendor SDK containers you need at [http://127.0.0.1:8080/install](http://127.0.0.1:8080/install).
- Or build vendor images from the terminal using `make build-qualcomm` (alias `make build-qairt`), `make build-qaihub`, `make build-hailo`, `make build-nxp`, `make build-deepx`, `make build-onnx` (optional `onnx-local:1.0` utility container with `onnxsim` graph simplification; falls back to in-process ONNX inspection when not built), or `make build-ui`.

## Reproducible Reference Example Workflow

You can generate a self-contained, license-safe synthetic 4D RGB ONNX model (`[1, 3, 32, 32]`, `float32`) and a 4-image `.png` calibration dataset without any private SDKs or external downloads:

```sh
python3 scripts/generate_reference_example.py --output-dir examples/reference
```

This creates:
```text
examples/reference/
├── reference_cnn.onnx              # Self-contained static [1, 3, 32, 32] float32 ONNX model
├── calibration_images/             # 4 synthetic RGB .png images (sample_00.png .. sample_03.png)
├── reference_alls.alls             # Model-agnostic Hailo .alls normalization + flavor script
└── expected_manifest_schema.json   # Expected per-run provenance manifest structure
```

To test the workflow end-to-end in the UI:
1. Run `bash startapp.sh` and open `http://127.0.0.1:8080`.
2. Select an installed vendor card (or build one on `http://127.0.0.1:8080/install`).
3. Click **Choose ONNX model** and upload `examples/reference/reference_cnn.onnx` (verifies `images [1, 3, 32, 32] float32`), and confirm or select the target device where applicable (**Hailo**, **Qualcomm AI Hub**, or **DEEPX**).
4. *(Optional)* For a quick convertibility check, click **Export** right away—synthetic calibration data (`32` deterministic samples) and all **Advanced** settings (`Default`) are applied automatically. Or, for realistic quantization accuracy, click **Choose calibration folder** and select `examples/reference/calibration_images/`.
5. *(Optional, Hailo)* Expand **Advanced** if you want to upload `examples/reference/reference_alls.alls` via **Choose model script (.alls)** or customize optimization/compiler levels.
6. On completion, artifacts are isolated under `vendor_containers/<vendor>/cmon/output/runs/<run_id>/` alongside `artifact_manifest.json` and `vendor_containers/<vendor>/cmon/output/.jobs/<run_id>/run_manifest.json`.

## Upload and export a model

1. On the landing page (`/`), select **Qualcomm**, **Qualcomm AI Hub**, **Hailo**, **NXP**, or **DEEPX**.
2. Click **Choose ONNX model** and select a self-contained `.onnx` file. The application saves it under `vendor_containers/<vendor>/cmon/models/<uuid>/` and displays the inspected `Input name`, `Shape` (automatically pinning dynamic batch axis `0` to `1`, shown as `dynamic batch -> [1, ...]`), `Data type`, and ONNX graph profile (parameter count, node breakdown, opset version, and optional `.simplified.onnx` copy).
3. Select the mandatory target device where applicable (**Target Chip Architecture** on Hailo, **Target Device** on Qualcomm AI Hub, **Target NPU** on DEEPX; each comes pre-selected with a default). For a minimal convertibility test (checking whether your model compiles for a target device), uploading an `.onnx` model and selecting the target device is all that is required.
4. *(Optional)* Click **Choose calibration folder** (on Qualcomm, Hailo, NXP, or DEEPX) to upload a directory of `.png`, `.jpg`, or `.jpeg` calibration images. If omitted, ToEdge automatically generates a deterministic synthetic calibration dataset matching the model's input shape/dtype and displays a **`Synthetic calibration — accuracy degraded`** warning badge in the UI and `/history`.
5. *(Optional)* Expand the collapsible **Advanced** panel (collapsed by default with a `Default` / `<N> modified` indicator pill) to customize quantization precision/bitwidths, Hailo `.alls` model scripts, optimization/compression/compiler levels, parser `End Node Names`, calibration method/samples, SDK container version, or output directory/name. Unless modified, all advanced fields use their template defaults (`config_templates/<vendor>.yaml`), and all changes autosave immediately.
6. Click **Export** in the sticky bottom bar (the autoscrolling **Export log** drawer opens automatically and **Cancel** is available while running).
7. Open **History** (`/history`) from the top-right header to review past conversions, inspect estimated vs. measured performance metrics and calibration provenance, download compiled model artifacts to any local directory, or clean up old runs.

### Paths and output files

Each vendor's shared data directory maps as follows (`<vendor>` is `qualcomm`, `qaihub`, `hailo`, `nxp`, or `deepx`):

| Host directory | Export-container directory |
| --- | --- |
| `vendor_containers/<vendor>/cmon/` | `/workspace/cmon/` (and `/cmon/` in Hailo) |
| `vendor_containers/<vendor>/cmon/models/` | `/workspace/cmon/models/` |
| `vendor_containers/<vendor>/cmon/calibration/` | `/workspace/cmon/calibration/` |
| `vendor_containers/<vendor>/cmon/output/` | `/workspace/cmon/output/` |

With **Output Directory** set to `output/` and **Output Name** set to `my_model`, each run isolates its artifacts under `output/runs/<run_id>/` (with an `artifact_manifest.json` and `.jobs/<run_id>/run_manifest.json`) and syncs a latest convenience copy into `output/`:

- **Qualcomm (`qualcomm`)** writes:
  ```text
  vendor_containers/qualcomm/cmon/output/
  ├── my_model.cpp
  ├── my_model.bin
  ├── runs/<run_id>/{my_model.cpp, my_model.bin, artifact_manifest.json}
  └── .jobs/<run_id>/{config.yaml, run_manifest.json}
  ```
- **Qualcomm AI Hub (`qaihub`)** writes:
  ```text
  vendor_containers/qaihub/cmon/output/
  ├── my_model.dlc                    # (or .onnx / .tflite depending on target.runtime)
  ├── runs/<run_id>/{my_model.dlc, qaihub_jobs.json, artifact_manifest.json}
  └── .jobs/<run_id>/{config.yaml, run_manifest.json}
  ```
- **Hailo (`hailo`)** writes:
  ```text
  vendor_containers/hailo/cmon/output/
  ├── my_model.hef
  ├── my_model.parsed.har
  ├── my_model.optimized.har
  ├── runs/<run_id>/{my_model.hef, my_model.parsed.har, my_model.optimized.har, artifact_manifest.json}
  └── .jobs/<run_id>/{config.yaml, run_manifest.json}
  ```
- **NXP (`nxp`)** writes:
  ```text
  vendor_containers/nxp/cmon/output/
  ├── my_model.tflite
  ├── runs/<run_id>/{my_model.tflite, artifact_manifest.json}
  └── .jobs/<run_id>/{config.yaml, run_manifest.json}
  ```
- **DEEPX (`deepx`)** writes:
  ```text
  vendor_containers/deepx/cmon/output/
  ├── my_model.dxnn
  ├── dx_config.json
  ├── runs/<run_id>/{my_model.dxnn, dx_config.json, artifact_manifest.json}
  └── .jobs/<run_id>/{config.yaml, run_manifest.json}
  ```

## Configuration

Active configurations live at:
- Qualcomm: `vendor_containers/qualcomm/cmon/config.yaml` (template: [config_templates/qualcomm.yaml](config_templates/qualcomm.yaml))
- Qualcomm AI Hub: `vendor_containers/qaihub/cmon/config.yaml` (template: [config_templates/qaihub.yaml](config_templates/qaihub.yaml))
- Hailo: `vendor_containers/hailo/cmon/config.yaml` (template: [config_templates/hailo.yaml](config_templates/hailo.yaml))
- NXP: `vendor_containers/nxp/cmon/config.yaml` (template: [config_templates/nxp.yaml](config_templates/nxp.yaml))
- DEEPX: `vendor_containers/deepx/cmon/config.yaml` (template: [config_templates/deepx.yaml](config_templates/deepx.yaml))

## Repository layout

```text
app/
├── main.py                         # NiceGUI entry point
├── ui/
│   ├── pages.py                    # Landing (/), Install SDKs (/install), History (/history), and Vendor (/vendor/{slug}) pages
│   ├── components.py               # Header, vendor grid, sectioned form controls, sliders, file/folder pickers
│   ├── tokens.css                  # Design tokens (Modern Dark Tactile system)
│   └── style.css                   # Component stylesheet
├── core/
│   ├── calibration_pipeline.py     # Unified letterbox image-to-.npy calibration pipeline with spec caching
│   ├── config.py                   # YAML config schema validation, atomic writes, and session conflict merge
│   ├── converter.py                # ConversionJob worker container lifecycle, deadlines, and restart recovery
│   ├── docker_runner.py            # Docker socket runner, image reference parsing, and ownership repair
│   ├── history_db.py               # SQLite conversion history store (jobs/history.db) and per-run artifact staging
│   ├── image_builder.py            # Non-blocking Docker image builder for /install
│   ├── model_inputs.py             # ONNX runtime input tensor inspection and validation
│   ├── onnx_profiler.py            # Containerized ONNX profiler & onnxsim runner
│   ├── upload_limits.py            # Configurable upload size/count bounds, disk checks, and archive validation
│   └── workspace_paths.py          # Canonical /workspace/cmon <-> host cmon path resolution
└── vendors/
    ├── __init__.py                 # Vendor adapter registry and UI catalog builder
    ├── base.py                     # VendorAdapter abstract base class and shared field builders
    ├── qualcomm.py                 # QualcommAdapter (QAIRT / QNN)
    ├── qaihub.py                   # QaiHubAdapter (Qualcomm AI Hub cloud compile & profile)
    ├── hailo.py                    # HailoAdapter (Hailo DFC + .alls flavor parser)
    ├── nxp.py                      # NxpAdapter (NXP eIQ / LiteRT)
    └── deepx.py                    # DeepxAdapter (DEEPX DX-COM / DXNN)
config_templates/                   # Default YAML templates (qualcomm.yaml, qaihub.yaml, hailo.yaml, nxp.yaml, deepx.yaml)
docs/assets/ui-overview.png         # Landing page vendor selection UI screenshot
scripts/
├── generate_reference_example.py   # Synthetic 4D RGB ONNX model and calibration dataset generator
├── publication_audit.py            # Pre-publication working tree and Git history hygiene scanner
├── security_audit.py               # Dockerfile pip floor, dependency pin, and PyPI advisory auditor
└── setup.sh                        # Per-vendor SDK preflight and directory setup helper
tests/                              # Unit test suite (hardware and proprietary SDK independent)
vendor_containers/
├── qualcomm/                       # QAIRT Dockerfile, entrypoint, and cmon/app/convert.py
├── qaihub/                         # Qualcomm AI Hub Dockerfile, persistent ~/.qai_hub volume, and cmon/app/convert.py
├── hailo/                          # Hailo DFC Dockerfile and cmon/app/convert.py
├── nxp/                            # NXP onnx2tf/LiteRT Dockerfile and cmon/app/convert.py
├── deepx/                          # DEEPX dx-com Dockerfile and cmon/app/convert.py
└── onnx/                           # ONNX profiler & onnxsim Dockerfile and cmon/app/profiler.py
CHANGELOG.md                        # Release version history
CONTRIBUTING.md                     # Contributor workflow, safe issue reporting, and release checklist
SECURITY.md                         # Security policy, trust boundaries, and vulnerability reporting
SECURITY_AUDIT.md                   # Build-tooling floors, CVE dispositions, and image scan procedure
THIRD_PARTY_NOTICES.md              # Third-party dependency inventory and vendor SDK redistribution boundaries
VERSION                             # Current Semantic Version identifier
Makefile                            # Helper targets (setup, up, down, build-*, test, audit-deps, reference-example)
setup.sh                            # Workspace directory and config initializer
startapp.sh                         # One-command setup and UI-only startup script
```

## Development and operation

View logs, restart after Python source changes, or stop the UI:

```sh
docker compose logs --tail 100 ui
docker compose restart ui
docker compose down
```

### Licensing & Vendor SDK Boundaries
- **Project code:** Licensed under the root [LICENSE](LICENSE) file (applies solely to ToEdge's own code and documentation, not third-party SDKs, models, or datasets).
- **Vendor SDKs, redistribution & benchmark rules:** Hailo, Qualcomm (QAIRT / AI Hub), NXP, and DEEPX software/SDKs are governed by their own vendor terms and are never redistributed by this repository. Users must obtain SDKs directly from each vendor and comply with vendor restrictions (including Hailo EULA and DEEPX license terms on SDK redistribution and benchmark publication). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the complete dependency inventory and release exclusion boundaries.
