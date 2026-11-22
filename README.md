# ToEdge

ToEdge is a NiceGUI application for uploading ONNX models, inspecting their inputs, and exporting models through vendor-specific Docker environments. Currently implemented export backends are:

- **Qualcomm QAIRT/QNN** — produces a **QNN `.cpp` model and `.bin` weights** (building a model library, generating a device context binary, and running inference on an accelerator are separate steps).
- **Hailo Dataflow Compiler (DFC)** — translates, optimizes/quantizes (using an uploaded `.alls` model script and calibration image dataset), and compiles an ONNX model into a **Hailo `.hef` binary** alongside `.parsed.har`, `.optimized.har`, and compiler log files in the configured output directory.

## Current capabilities

- Upload a self-contained ONNX model and automatically extract every runtime input's name, shape, and data type using the `onnx` library.
- Show input metadata in read-only fields and save it to the active vendor configuration.
- Reject dynamic, undefined, zero, or negative input dimensions without replacing them with `1`.
- Upload a folder of calibration images (`.png`, `.jpg`, `.jpeg`) and automatically convert them to `.npy` calibration tensors matching the model's extracted input dimensions:
  - **Qualcomm**: writes individual NCHW float tensors (`00000.npy`, `00001.npy`, …) into `vendor_containers/qualcomm/cmon/calibration/`.
  - **Hailo**: compresses images into a single NHWC `uint8` dataset (`data.npy`) in `vendor_containers/hailo/cmon/calibration/data.npy`.
- Upload a Hailo optimization/quantization script (`.alls`) on the Hailo vendor page.
- Edit quantization precision and output settings with automatic saving.
- Start a dedicated vendor export container (`qairt-local:2.45` or `hailo-local:5.3`) and view its live status and logs from the vendor page.

Multiple inputs are supported for inspection and configuration storage. **Multi-input export is blocked** because the calibration scripts support one input. Export requires a static 4D RGB input with fixed positive dimensions and dtype `float32` or `float16`. NXP and NVIDIA Jetson vendor cards are placeholders.

## Requirements

- Docker Engine or Docker Desktop running, with Docker Compose v2.
- Support for `linux/amd64` containers for Qualcomm and Hailo tools. ARM hosts (such as Apple Silicon) use Docker's amd64 emulation.
- Internet access for initial image builds, Python dependencies, and Qualcomm SDK download.
- **Hailo SDK Wheel (Private / Not Committed)**: To build and use the Hailo container, you must manually place `hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl` inside `vendor_containers/hailo/`. This wheel is private and is excluded from Git via `.gitignore`.
- A self-contained `.onnx` model and calibration images (`.png`, `.jpg`, `.jpeg`). Hailo conversions also use a `.alls` model script.

The UI image uses Python 3.12. The Qualcomm image uses Ubuntu 24.04, Python 3.10 in `/opt/venv`, and QAIRT `2.45.0.260326`. The Hailo image uses Ubuntu 22.04, Python 3.10 in `/opt/venv`, and Hailo Dataflow Compiler `5.3.0`.

## Quick start

Run these commands from the repository root:

```sh
# 1. Build the Qualcomm image used by Qualcomm Export.
docker compose -f vendor_containers/qualcomm/compose.yaml build qairt

# 2. (Hailo) Place hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl in vendor_containers/hailo/
#    and build the Hailo image used by Hailo Export.
docker compose -f vendor_containers/hailo/compose.yaml build hailo

# 3. Build and start the web application.
docker compose up -d --build ui
```

Open [http://localhost:8080](http://localhost:8080), then select **Qualcomm** or **Hailo**.

Export expects the local images `qairt-local:2.45` (for Qualcomm) and `hailo-local:5.3` (for Hailo); it does not build or download those images automatically. The separate `qairt-dev` and `hailo-dev` development containers do not need to be running for the UI's Export action.

The supplied Compose configuration publishes port 8080 (plain HTTP) and mounts the Docker socket into the UI. The application has no authentication or TLS configuration; use this setup in a trusted local environment.

## Upload and export a model

1. On the landing page, select **Qualcomm** or **Hailo**.
2. Click **Upload ONNX model** and select an `.onnx` file. The application saves it under `vendor_containers/<vendor>/cmon/models/<uuid>/`.
3. Review the extracted input names, shapes, and data types. They are read-only (and empty when no ONNX model is loaded). If the model is unsupported, the page explains why Export is disabled.
4. Click **Choose calibration folder** and select a directory containing `.png`, `.jpg`, or `.jpeg` calibration images. The application copies them into `vendor_containers/<vendor>/cmon/calibration/images/`, runs the vendor's `2npy.py` to generate `.npy` calibration data in `vendor_containers/<vendor>/cmon/calibration/`, and sets `calibration.directory` to `calibration/`.
5. *(Hailo only)* Under **Model Script (.alls)**, upload your `.alls` script. It is saved to `vendor_containers/hailo/cmon/model_script.alls`.
6. Choose quantization settings and the output directory/name.
7. Click **Export** at the bottom-right of the page. Expand **Export log** to inspect progress or errors.

The application re-inspects the actual model before launching Docker. Changing saved metadata cannot bypass the input checks. Editing the form after an export starts affects future exports; the running job uses a configuration snapshot.

### Calibration data

When you select a calibration folder in the UI, each vendor's `2npy.py` preprocesses `.png`, `.jpg`, or `.jpeg` images using the target `H × W` dimensions extracted from the ONNX model's input shape:

- **Qualcomm** (`vendor_containers/qualcomm/cmon/app/2npy.py`):
  - Letterbox-resizes up to 100 images to `H × W` with `(114, 114, 114)` padding, normalizes RGB values to `[0, 1]`, transposes to NCHW `(1, 3, H, W)`, and saves `00000.npy`, `00001.npy`, … in `vendor_containers/qualcomm/cmon/calibration/`.
  - During Export, `2raw.py` validates that each `.npy` sample matches the configured shape and dtype and writes raw tensors plus `input_list.txt` before invoking `qnn-onnx-converter`.
- **Hailo** (`vendor_containers/hailo/cmon/app/2npy.py`):
  - Letterbox-resizes up to 1024 images to `H × W` with `(114, 114, 114)` padding using the ONNX model's extracted input height and width (`[1, 3, H, W]` or `[1, H, W, 3]`).
  - Compresses all selected images into a single NHWC `uint8` array `(N, H, W, 3)` saved at `vendor_containers/hailo/cmon/calibration/data.npy`.

### Paths and output files

Each vendor's shared data directory maps as follows (`<vendor>` is `qualcomm` or `hailo`):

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
- **Hailo** runs inside the output directory so all companion files are saved alongside the final `.hef` binary:
  ```text
  vendor_containers/hailo/cmon/output/
  ├── my_model.parsed.har
  ├── my_model.optimized.har
  ├── my_model.hef
  ├── hailo_sdk.*.log
  └── .jobs/<uuid>/config.yaml
  ```

The job snapshot location remains `cmon/output/.jobs/` even when a different output directory is selected. Reusing an output name can overwrite earlier artifacts. Uploaded models, calibration data, outputs, and snapshots remain on the host and are not automatically cleaned up.

## Configuration

Active configurations live at:
- Qualcomm: [vendor_containers/qualcomm/cmon/config.yaml](vendor_containers/qualcomm/cmon/config.yaml) (fallback: [config_templates/qualcomm.yaml](config_templates/qualcomm.yaml))
- Hailo: [vendor_containers/hailo/cmon/config.yaml](vendor_containers/hailo/cmon/config.yaml) (fallback: [config_templates/hailo.yaml](config_templates/hailo.yaml))

Upload inspection populates `model.path` and `model.inputs`, an ordered list of `{name, shape, dtype}` records. For a single input, it also derives `calibration.input_shape` and `calibration.dtype` (and for Hailo, synchronizes `inputs.onnx`, `parser.start_node_names`, and `parser.net_input_shapes`).

## Repository layout

```text
app/
├── main.py                     # NiceGUI entry point
├── ui/                         # Vendor pages, upload controls, design tokens & styling
├── core/                       # YAML, ONNX inspection, export jobs, Docker runner
└── vendors/                    # Vendor interface, QualcommAdapter, and HailoAdapter
DESIGN.md                       # Dark tactile design system specification
GEMINI.md                       # Project-level UI & design system rule
config_templates/               # Default configurations (qualcomm.yaml, hailo.yaml)
vendor_containers/
├── qualcomm/
│   ├── Dockerfile              # QAIRT environment
│   ├── compose.yaml            # Optional development container
│   ├── install-qairt-deps.py   # SDK dependency installation
│   ├── qairt-env.sh            # SDK environment setup
│   ├── qairt-entrypoint.sh     # Worker entry point
│   └── cmon/
│       ├── app/2npy.py         # Image (.png/.jpg/.jpeg) to per-sample .npy preprocessing
│       ├── app/2raw.py         # Calibration tensor preparation
│       ├── app/convert.py      # ONNX-to-QNN conversion
│       ├── config.yaml         # Active configuration
│       ├── models/             # Local/uploaded ONNX files
│       ├── calibration/        # Uploaded images and generated NumPy samples
│       └── output/             # Generated artifacts and job snapshots
└── hailo/
    ├── Dockerfile              # Hailo DFC 5.3.0 environment (requires local .whl)
    ├── compose.yaml            # Optional development container
    ├── hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl  # Private SDK wheel (not committed)
    └── cmon/
        ├── app/2npy.py         # Image (.png/.jpg/.jpeg) to single data.npy compression
        ├── app/converter.py    # ONNX -> HAR -> optimized HAR -> HEF pipeline
        ├── app/main.py         # CLI entry point (python3 -m app.main --config ...)
        ├── model_script.alls   # Active Hailo optimization script
        ├── config.yaml         # Active configuration
        ├── models/             # Local/uploaded ONNX files
        ├── calibration/        # Uploaded images and compressed data.npy
        └── output/             # Generated .har, .hef, logs, and job snapshots
```

Data directories may be created on demand. Models, calibration samples, private `.whl` files, and generated outputs are Git-ignored.

## Development and operation

View logs, restart after Python source changes, or stop the UI:

```sh
docker compose logs --tail 100 ui
docker compose restart ui
docker compose stop ui
```

Rebuild with `docker compose up -d --build ui` after changing UI dependencies, `Dockerfile.ui`, or volume mounts in `compose.yaml`. Rebuild the Qualcomm or Hailo image after changing its SDK environment. Python auto-reload is disabled.

## Troubleshooting and limitations

| Symptom | Check |
| --- | --- |
| Export is disabled | Read the model diagnostic and ensure all fields (including `.alls` on Hailo) are populated. Dynamic dimensions, multiple inputs, scalar inputs, and unsupported dtypes block export. |
| Upload fails | Use a valid, self-contained ONNX file. External tensor-data sidecars and non-tensor inputs are unsupported. |
| `No such image: qairt-local:2.45` or `hailo-local:5.3` | Run the corresponding vendor image build command from Quick start. For Hailo, ensure `hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl` is present in `vendor_containers/hailo/` before building. |
| Docker connection fails | Confirm Docker is running and the UI can access its mounted socket. |
| Model or calibration file is missing | Check paths inside `/workspace/cmon`, not just host paths. |
| Calibration shape/dtype mismatch | Re-upload the calibration folder so `2npy.py` regenerates tensors for the current model's input dimensions. |
| A worker name is already in use | Inspect `docker ps -a --filter name=toedge-export-` and its logs before retrying. |
