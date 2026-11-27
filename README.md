# ToEdge

ToEdge is a NiceGUI web application for uploading ONNX models, inspecting their input tensors, managing vendor SDK containers, and exporting quantized edge NPU models through dependency-isolated Docker worker containers.

Currently implemented NPU export backends:

- **Qualcomm QAIRT / QNN** (`qairt-local:<version>`) — converts and quantizes an ONNX model into a **QNN `.cpp` model and `.bin` weights** via `qnn-onnx-converter`.
- **Qualcomm AI Hub (`qai-hub`)** (`qaihub-local:1.0`) — submits ONNX models to Qualcomm AI Hub for cloud compilation targeting Snapdragon devices and downloads **`.dlc` (`qnn_dlc`), `precompiled_qnn_onnx`, `.tflite`, or `.onnx`** artifacts.
- **Hailo Dataflow Compiler (DFC)** (`hailo-local:<version>`) — translates, optimizes/quantizes (using an uploaded `.alls` model script, interactive **Optimization Level** and **Compression Level** sliders, and calibration dataset), and compiles an ONNX model into a **Hailo `.hef` binary** alongside `.parsed.har`, `.optimized.har`, and compiler logs.
- **NXP eIQ / LiteRT** (`nxp-local:1.0`) — converts an ONNX model to a TensorFlow `SavedModel` (`onnx2tf`) and quantizes it into an **INT8 (`int8_full`) or FP16 `.tflite` model** for NXP i.MX NPUs.
- **DEEPX DX-COM (`dxcom`)** (`deepx-local:1.0`) — quantizes and compiles an ONNX model into a **DEEPX `.dxnn` NPU binary** (targeting `DX-M1`, `DX-M1M`, or `DX-H1`).

## Capabilities

- **Vendor Landing Page (`/`)**: Displays live Docker image readiness badges (`● Ready` or `▲ Not installed`) in the top-right corner of each vendor card (**Qualcomm**, **Qualcomm AI Hub**, **Hailo**, **NXP**). Clicking an unbuilt vendor card routes directly to `/install`.
- **In-App SDK Container Installer (`/install`)**:
  - Displays available host disk space and per-vendor build cards with live streaming build logs.
  - **Qualcomm**: Accepts an in-browser QAIRT `.zip` upload (`vendor_containers/qualcomm/`) and builds `qairt-local:<version>` derived from the archive filename.
  - **Qualcomm AI Hub**: Builds `qaihub-local:1.0` (`qai-hub`) and configures your masked **AI Hub API Token** inside the persistent `~/.qai_hub` Docker volume (`qaihub_config`) without writing raw tokens to `.env` or `config.yaml`.
  - **Hailo**: Accepts an in-browser `.whl` upload (`hailo_dataflow_compiler-*.whl` saved into `vendor_containers/hailo/`) and builds `hailo-local:<version>`.
  - **NXP**: One-click build for `nxp-local:1.0` (`onnx2tf` + TensorFlow / LiteRT).
  - **DEEPX**: One-click build for `deepx-local:1.0` (`dx-com` / `dxcom`).
  - **Remove SDKs**: One-click removal of installed vendor Docker images (single version or all versions) to reclaim disk space.

## Security, Trust Model & Cloud Behavior

- **Local-Only Default (`127.0.0.1`)**: By default, `compose.yaml` and `app/main.py` bind ToEdge strictly to the host loopback interface (`127.0.0.1:8080`). A default deployment is unreachable from other machines on the network.
- **Trusted Local-User Threat Model & Docker Privileges**: The `ui` service mounts the host Docker socket (`/var/run/docker.sock`) and writable vendor workspaces so it can build/remove SDK images and launch conversion containers. Worker containers provide **dependency and toolchain isolation, not a security sandbox** for untrusted third-party uploads. Only upload SDK archives (`.zip`, `.whl`), model scripts (`.alls`), and `.onnx` models from trusted sources.
- **Explicit Protected Configuration for Non-Loopback Access**: Starting ToEdge with a non-loopback `TOEDGE_BIND_ADDRESS` or `TOEDGE_HOST` (such as `0.0.0.0`) is rejected at startup unless a non-empty `TOEDGE_AUTH_TOKEN` is set. When `TOEDGE_AUTH_TOKEN` is configured, all UI pages, SDK install/remove routes, and artifact download endpoints require HTTP Basic (any username, token as password) or `Authorization: Bearer <TOEDGE_AUTH_TOKEN>` authentication.
- **Qualcomm AI Hub (`qaihub`) Cloud Behavior**: Unlike the local Docker compilers (`qualcomm`, `hailo`, `nxp`, `deepx`), the `qaihub` worker uploads the selected `.onnx` model to Qualcomm AI Hub's cloud service using the API token stored in the `qaihub_config` Docker volume to perform remote compilation and target-device profiling. Do not submit confidential or restricted models to `qaihub` unless authorized for Qualcomm AI Hub cloud processing.
- **Compact ONNX Upload & Tensor Inspection**:
  - Upload a self-contained `.onnx` model via **Choose ONNX model** / **Replace model** and automatically extract every runtime input's name, shape, and data type.
  - Reject dynamic, undefined, zero, or negative input dimensions without replacing them with `1`.
- **Unified Calibration Pipeline (`app/core/calibration_pipeline.py`)**:
  - Upload a folder of calibration images (`.png`, `.jpg`, `.jpeg`) via **Choose calibration folder** and automatically letterbox-resize and convert them to `.npy` tensors matching the model's extracted input dimensions:
    - **Qualcomm**: Writes per-sample NCHW `float32` tensors (`00000.npy`, `00001.npy`, …) normalized to `[0, 1]` into `vendor_containers/qualcomm/cmon/calibration/`.
    - **Hailo**: Compresses up to 1024 images into a single stacked NHWC `uint8` array (`data.npy`) in `vendor_containers/hailo/cmon/calibration/data.npy`.
    - **NXP**: Compresses up to 100 images into a single stacked NHWC `float32` array (`data.npy`) normalized to `[0, 1]` in `vendor_containers/nxp/cmon/calibration/data.npy`.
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

Multiple inputs are supported for inspection and configuration storage. **Multi-input export is blocked** because the calibration pipeline targets single-input vision models (`4D` RGB input with fixed positive dimensions and dtype `float32` or `float16`).

## Requirements

- Docker Engine or Docker Desktop running, with Docker Compose v2.
- Host OS: Linux (`x86_64` or `arm64`) or macOS (Apple Silicon / Intel) with support for `linux/amd64` containers (`TARGET_PLATFORM=linux/amd64`).
- Host resources: at least **8 GB RAM** (16 GB+ recommended for Hailo DFC and NXP TensorFlow/onnx2tf builds/conversions) and **15–30 GB free disk space** per heavy vendor SDK image (`qualcomm`, `hailo`, `nxp`).
- Internet access for initial UI/Python package builds and `qaihub` cloud jobs.
- **Qualcomm QAIRT Archive (Private / Not Committed)**: Building `qairt-local:<version>` requires a local QAIRT SDK `.zip` (default `v2.45.0.260326.zip` via `QAIRT_ZIP` in `.env`), uploaded on `/install` or placed in `vendor_containers/qualcomm/` (excluded from Git via `.gitignore`).
- **Hailo SDK Wheel (Private / Not Committed)**: Building the Hailo container requires `hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl` (or another version via `HAILO_WHL`), uploaded on `/install` or placed in `vendor_containers/hailo/` (excluded from Git via `.gitignore`).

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
- Or build vendor images from the terminal using `make build-qualcomm` (alias `make build-qairt`), `make build-qaihub`, `make build-hailo`, `make build-nxp`, `make build-deepx`, or `make build-ui`.

## Upload and export a model

1. On the landing page (`/`), select **Qualcomm**, **Qualcomm AI Hub**, **Hailo**, or **NXP**.
2. Click **Choose ONNX model** and select a self-contained `.onnx` file. The application saves it under `vendor_containers/<vendor>/cmon/models/<uuid>/` and displays the inspected `Input name`, `Shape`, and `Data type`.
3. Click **Choose calibration folder** and select a directory containing `.png`, `.jpg`, or `.jpeg` calibration images.
4. *(Hailo only)* Click **Choose model script (.alls)** to upload your `.alls` script, expand **View model script** to review it, and adjust the **Optimization Level** (`0–4`) and **Compression Level** (`0–5`) sliders as needed.
5. Configure quantization precision / target hardware and output directory/name (all changes autosave immediately).
6. Click **Export** in the sticky bottom bar and click **Export log** to inspect live container output.
7. Open **History** (`/history`) from the top-right header to review past conversions, download compiled model artifacts to any local directory, or clean up old runs.

### Paths and output files

Each vendor's shared data directory maps as follows (`<vendor>` is `qualcomm`, `hailo`, or `nxp`):

| Host directory | Export-container directory |
| --- | --- |
| `vendor_containers/<vendor>/cmon/` | `/workspace/cmon/` (and `/cmon/` in Hailo) |
| `vendor_containers/<vendor>/cmon/models/` | `/workspace/cmon/models/` |
| `vendor_containers/<vendor>/cmon/calibration/` | `/workspace/cmon/calibration/` |
| `vendor_containers/<vendor>/cmon/output/` | `/workspace/cmon/output/` |

With **Output Directory** set to `output/` and **Output Name** set to `my_model`:

- **Qualcomm** writes:
  ```text
  vendor_containers/qualcomm/cmon/output/
  ├── my_model.cpp
  ├── my_model.bin
  ├── input_list.txt
  ├── calibration_raw/
  └── .jobs/<uuid>/config.yaml
  ```
- **Hailo** writes:
  ```text
  vendor_containers/hailo/cmon/output/
  ├── my_model.parsed.har
  ├── my_model.optimized.har
  ├── my_model.hef
  ├── hailo_sdk.*.log
  └── .jobs/<uuid>/config.yaml
  ```
- **NXP** writes:
  ```text
  vendor_containers/nxp/cmon/output/
  ├── my_model.tflite
  ├── saved_model/
  └── .jobs/<uuid>/config.yaml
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
│   ├── calibration_pipeline.py     # Unified letterbox image-to-.npy calibration pipeline
│   ├── config.py                   # YAML config loader/saver and nested key helpers
│   ├── converter.py                # ConversionJob worker container lifecycle
│   ├── docker_runner.py            # Docker socket runner and host bind-mount translation
│   ├── history_db.py               # SQLite conversion history store (jobs/history.db)
│   ├── image_builder.py            # Non-blocking Docker image builder for /install
│   ├── model_inputs.py             # ONNX runtime input tensor inspection and validation
│   ├── onnx_profiler.py            # Containerized ONNX profiler & onnxsim runner
│   └── workspace_paths.py          # Canonical /workspace/cmon <-> host cmon path resolution
└── vendors/
    ├── base.py                     # VendorAdapter abstract base class and shared field builders
    ├── qualcomm.py                 # QualcommAdapter (QAIRT / QNN)
    ├── qaihub.py                   # QaiHubAdapter (Qualcomm AI Hub cloud compile & profile)
    ├── hailo.py                    # HailoAdapter (Hailo DFC + .alls flavor parser)
    ├── nxp.py                      # NxpAdapter (NXP eIQ / LiteRT)
    └── deepx.py                    # DeepxAdapter (DEEPX DX-COM / DXNN)
config_templates/                   # Default YAML templates (qualcomm.yaml, qaihub.yaml, hailo.yaml, nxp.yaml, deepx.yaml)
vendor_containers/
├── qualcomm/                       # QAIRT Dockerfile, entrypoint, and cmon/app/convert.py
├── qaihub/                         # Qualcomm AI Hub Dockerfile, persistent ~/.qai_hub volume, and cmon/app/convert.py
├── hailo/                          # Hailo DFC Dockerfile and cmon/app/convert.py
├── nxp/                            # NXP onnx2tf/LiteRT Dockerfile and cmon/app/convert.py
├── deepx/                          # DEEPX dx-com Dockerfile and cmon/app/convert.py
└── onnx/                           # ONNX profiler & onnxsim Dockerfile and cmon/app/profiler.py
DESIGN.md                           # Modern Dark Tactile design system specification
GEMINI.md                           # Project UI & design system rules
Makefile                            # Helper targets (setup, up, down, logs, build-*)
setup.sh                            # Workspace directory and config initializer
startapp.sh                         # One-command setup and UI startup script
zip.sh                              # Repository archiver respecting .gitignore
```

## Development and operation

View logs, restart after Python source changes, or stop the UI:

```sh
docker compose logs --tail 100 ui
docker compose restart ui
docker compose down
```

### Licensing & Vendor SDK Boundaries
- **Project code:** Licensed under the root `LICENSE` file (applies to ToEdge's own code and documentation, not third-party SDKs, models, or datasets)[cite: 1].
- **Vendor SDKs & tools:** Hailo, Qualcomm (QAIRT / AI Hub), NXP, and DEEPX software/SDKs are governed by their own vendor terms and are not redistributed by this repository[cite: 1].
