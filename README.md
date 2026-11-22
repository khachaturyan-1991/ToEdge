# ToEdge

ToEdge is a NiceGUI application for uploading ONNX models, inspecting their inputs, and exporting models through vendor-specific Docker environments. The implemented export backend is **Qualcomm QAIRT/QNN**.

The current Qualcomm workflow produces a **QNN `.cpp` model and `.bin` weights**. Building a model library, generating a device context binary, and running inference on an accelerator are separate steps and are not implemented by Export.

## Current capabilities

- Upload a self-contained ONNX model and automatically extract every runtime input's name, shape, and data type using the `onnx` library.
- Show input metadata in read-only fields and save it to the Qualcomm configuration.
- Reject dynamic, undefined, zero, or negative input dimensions without replacing them with `1`.
- Upload a folder of calibration images (`.png`, `.jpg`, `.jpeg`) and automatically convert them to `.npy` tensors matching the model's input shape and dtype.
- Edit quantization and output settings with automatic saving.
- Start a dedicated QAIRT export container and view its status and logs from the vendor page.

Multiple inputs are supported for inspection and configuration storage. **Multi-input export is blocked** because the existing Qualcomm calibration scripts support one input. Export currently requires a non-scalar input with fixed positive dimensions and dtype `float32` or `float16`. Hailo, NXP, and NVIDIA vendor cards are placeholders.

## Requirements

- Docker Engine or Docker Desktop running, with Docker Compose v2.
- Support for `linux/amd64` containers for Qualcomm tools. ARM hosts need Docker's amd64 emulation.
- Internet access for the initial image builds, Python dependencies, and Qualcomm SDK download.
- A self-contained `.onnx` model and calibration images (`.png`, `.jpg`, `.jpeg`) or preprocessed `.npy` tensors.

The UI image uses Python 3.12. The Qualcomm image uses Ubuntu 24.04, Python 3.10 in a virtual environment, and QAIRT `2.45.0.260326`.

## Quick start

Run these commands from the repository root:

```sh
# Build the Qualcomm image used by Export.
docker compose -f vendor_containers/qualcomm/compose.yaml build qairt

# Build and start the web application.
docker compose up -d --build ui
```

Open [http://localhost:8080](http://localhost:8080), then select **Qualcomm**.

Export expects the local image `qairt-local:2.45`; it does not build or download that image automatically. The separate `qairt-dev` development container does not need to be running for the UI's Export action.

The supplied Compose configuration publishes port 8080 and mounts the Docker socket into the UI. The application has no authentication or TLS configuration; use this setup in a trusted local environment.

## Upload and export a model

1. Click **Upload ONNX model** and select an `.onnx` file. The application saves it under `vendor_containers/qualcomm/cmon/models/<uuid>/`.
2. Review the extracted input names, shapes, and data types. They are read-only. If the model is unsupported, the page explains why Export is disabled.
3. Click **Choose calibration folder** and select a directory containing `.png`, `.jpg`, or `.jpeg` calibration images. The application copies them into `vendor_containers/qualcomm/cmon/calibration/images/`, runs `2npy.py` to generate `.npy` tensors in `vendor_containers/qualcomm/cmon/calibration/`, and sets `calibration.directory` to `calibration/`.
4. Choose quantization settings and the output directory/name.
5. Click **Export** at the bottom-right of the page. Expand **Export log** to inspect progress or errors.

The application re-inspects the actual model before launching Docker. Changing saved metadata cannot bypass the input checks. Editing the form after an export starts affects future exports; the running job uses a configuration snapshot.

### Calibration data

When you select a calibration folder in the UI, `vendor_containers/qualcomm/cmon/app/2npy.py` converts up to 100 `.png`, `.jpg`, or `.jpeg` images to NCHW `.npy` tensors matching the model's extracted static input shape (`[1, 3, H, W]`) and dtype (`float32` or `float16`):

- Letterbox-resizes each image to `H × W` with `(114, 114, 114)` padding.
- Converts BGR/image channels to RGB, normalizes pixel values to `[0, 1]`, and transposes to `(1, 3, H, W)`.
- Saves `00000.npy`, `00001.npy`, … into `vendor_containers/qualcomm/cmon/calibration/`.

During Export, `2raw.py` validates that each `.npy` sample matches the configured shape and dtype and writes raw tensors plus `input_list.txt` before invoking `qnn-onnx-converter`.

### Paths and output files

The shared data directory maps as follows:

| Host directory | Export-container directory |
| --- | --- |
| `vendor_containers/qualcomm/cmon/` | `/workspace/cmon/` |
| `vendor_containers/qualcomm/cmon/models/` | `/workspace/cmon/models/` |
| `vendor_containers/qualcomm/cmon/calibration/` | `/workspace/cmon/calibration/` |
| `vendor_containers/qualcomm/cmon/output/` | `/workspace/cmon/output/` |

Use paths relative to `cmon/`, such as `calibration/` and `output/`, or absolute paths visible inside the worker. Arbitrary host paths such as `/Users/...` are not automatically mounted.

With **Output Directory** set to `output/` and **Output Name** set to `my_model`, results are written to:

```text
vendor_containers/qualcomm/cmon/output/
├── my_model.cpp
├── my_model.bin
├── input_list.txt
├── calibration_raw/
└── .jobs/<uuid>/config.yaml
```

The job snapshot location remains `cmon/output/.jobs/` even when a different output directory is selected. Reusing an output name can overwrite earlier artifacts. Uploaded models, calibration data, outputs, and snapshots remain on the host and are not automatically cleaned up.

## Configuration

The active configuration is [vendor_containers/qualcomm/cmon/config.yaml](vendor_containers/qualcomm/cmon/config.yaml). The UI falls back to [config_templates/qualcomm.yaml](config_templates/qualcomm.yaml) if that file is missing.

Upload inspection populates `model.path` and `model.inputs`, an ordered list of `{name, shape, dtype}` records. For a single input, it also derives `calibration.input_shape` and `calibration.dtype` for the existing conversion scripts. These fields are not manually editable in the UI. Multi-input models retain every input record and remove the legacy single-input calibration fields.

See the [configuration reference](agent_docs/configuration.md) for all keys and their consumers.

## Repository layout

```text
app/
├── main.py                     # NiceGUI entry point
├── ui/                         # Vendor pages, upload controls, design tokens & styling
├── core/                       # YAML, ONNX inspection, export jobs, Docker runner
└── vendors/                    # Vendor interface and Qualcomm adapter
DESIGN.md                       # Dark tactile design system specification
config_templates/               # Default configurations
vendor_containers/qualcomm/
├── Dockerfile                  # QAIRT environment
├── compose.yaml                # Optional development container
├── install-qairt-deps.py        # SDK dependency installation
├── qairt-env.sh                 # SDK environment setup
├── qairt-entrypoint.sh          # Worker entry point
└── cmon/
    ├── app/2npy.py              # Image (.png/.jpg/.jpeg) to .npy preprocessing
    ├── app/2raw.py              # Calibration tensor preparation
    ├── app/convert.py           # ONNX-to-QNN conversion
    ├── config.yaml              # Active configuration
    ├── models/                  # Local/uploaded ONNX files
    ├── calibration/             # Uploaded images and generated NumPy samples
    └── output/                  # Generated artifacts and job snapshots
agent_docs/                     # Technical knowledge base
tests/                         # Focused unittest tests
```

Data directories may be created on demand. Models, calibration samples, and generated outputs are Git-ignored.

## Development and operation

View logs, restart after Python source changes, or stop the UI:

```sh
docker compose logs --tail 100 ui
docker compose restart ui
docker compose stop ui
```

Rebuild with `docker compose up -d --build ui` after changing UI dependencies or its Dockerfile. Rebuild the Qualcomm image after changing its SDK environment. Python auto-reload is disabled.

To run the UI locally instead of in Docker, use a Python 3.12 environment:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m app.main
```

Local Export still requires a reachable Docker daemon and the QAIRT image. Detailed SDK setup and optional manual conversion commands are in [environment and operations](agent_docs/operations.md).

### Tests

With the UI dependencies installed, run from the repository root:

```sh
python -m unittest discover -s tests -v
```

Tests cover ONNX metadata extraction, invalid/dynamic inputs, configuration persistence, upload callback behavior, export orchestration with mocked Docker workers, and calibration preprocessing with temporary tensors. These tests do not establish target-device compatibility or model accuracy.

## Troubleshooting and limitations

| Symptom | Check |
| --- | --- |
| Export is disabled | Read the model diagnostic. Dynamic dimensions, multiple inputs, scalar inputs, and unsupported dtypes block export. |
| Upload fails | Use a valid, self-contained ONNX file. External tensor-data sidecars and non-tensor inputs are unsupported. |
| QAIRT image is missing | Run the Qualcomm image build command from Quick start. |
| Docker connection fails | Confirm Docker is running and the UI can access its mounted socket. |
| Model or calibration file is missing | Check paths inside `/workspace/cmon`, not just host paths. |
| Calibration shape/dtype mismatch | Regenerate samples to match the extracted input metadata and preprocessing. |
| A worker name is already in use | Inspect `docker ps -a --filter name=toedge-export-qualcomm` and its logs before retrying. A worker can remain after a monitoring error or UI shutdown. |

UI exports are serialized, but manually launched conversions can still conflict with shared outputs. There is no cancellation button, persistent job-history UI, or browser artifact download. Shared configuration writes are not locked or atomic, so simultaneous browser sessions can overwrite one another's changes. Model/operator support ultimately depends on the installed Qualcomm SDK.

For implementation details, start at [agent_docs/index.md](agent_docs/index.md). Coding agents should also read [AGENTS.md](AGENTS.md). [description.md](description.md) contains historical design plans and should not be treated as a list of implemented features.
