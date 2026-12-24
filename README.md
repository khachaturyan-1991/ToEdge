![ToEdge Vendor Selection UI](docs/assets/ui-overview_2.png)

# ToEdge

**ToEdge** is a local-first workbench for converting ONNX models into quantized, deployable binaries across edge AI accelerators—including Qualcomm, Hailo, NXP, DEEPX, and Axelera.

Pick a vendor and target device, drop in an `.onnx` model, and let ToEdge handle input-shape inspection, calibration prep, and optional layerwise sensitivity checks before you touch **Advanced** compiler settings. Every build is logged in **History** with metrics and downloadable artifacts, so you can compare backends without wrangling conflicting SDK installs.

```mermaid
flowchart LR
    A("<b>Input</b><br/>ONNX Model<br/>+ Calibration")
    B("<b>⚡ ToEdge</b><br/>Configure<br/>Quantize<br/>Compile<br/>")
    C("<b>Artifacts for:</b><br/>Qualcomm<br/>DEEPX<br/>Hailo<br/>NXP<br/>Axelera<br/>")

    A ==> B ==> C

    classDef input fill:#1e293b,stroke:#64748b,stroke-width:2px,color:#f8fafc;
    classDef core fill:#3b5ae0,stroke:#8da4ff,stroke-width:2px,color:#ffffff;
    classDef output fill:#065f46,stroke:#34d399,stroke-width:2px,color:#ecfdf5;

    class A input;
    class B core;
    class C output;
    linkStyle default stroke:#6b8aff,stroke-width:2px;
```

## Quick Start

```sh
git clone https://github.com/khachaturyan-1991/ToEdge.git
cd ToEdge
bash startapp.sh
```

Open **[http://127.0.0.1:8080](http://127.0.0.1:8080)** in your browser (redirects to `/app/`).

1. Open **Manage SDKs** (`/app/sdks`) to build only the backends you need.
2. Select a vendor, upload an `.onnx` model, and pick your target device.
3. *(Optional)* Upload a calibration image folder (`.png`/`.jpg`)—or skip it to run a quick convertibility test with synthetic data.
4. Click **Export**, then download your compiled artifacts from **History** (`/app/history`).

Stop the app or inspect logs anytime:

```sh
docker compose down
docker compose logs --tail 100 ui
```

## Try with a Sample Model

Generate a synthetic `[1, 3, 32, 32]` ONNX model, 4 calibration images, and a sample Hailo `.alls` script to test the workflow end-to-end:

```sh
python3 scripts/generate_reference_example.py --output-dir examples/reference
```

Upload `examples/reference/reference_cnn.onnx` in the UI (and optionally `examples/reference/calibration_images/`).

## Requirements & Model Inputs

- **System:** Docker + Docker Compose v2, Linux or macOS (`linux/amd64` container support).
- **RAM:** 8+ GB (Hailo DFC: 16 GB minimum, 32 GB+ recommended).
- **Disk:** 15–30 GB free per heavy vendor SDK.
- **GPU (optional):** NVIDIA driver 555+, CUDA 12.5.1, cuDNN 9.10 (WSL2 is CPU-only).
- **Model inputs:** Single 4D RGB `.onnx` input; dynamic batch axis `0` is automatically pinned to `1`.

## Obtaining Vendor SDKs

| Vendor | Required Input | Where to Get It |
| :--- | :--- | :--- |
| **Qualcomm QAIRT** | QAIRT `.zip` (e.g. `v2.45.0.260326.zip`) | [Qualcomm AI Runtime SDK](https://www.qualcomm.com/developer/software/qualcomm-ai-runtime-sdk-qairt) or [QPM](https://qpm.qualcomm.com) → upload on `/app/sdks`. |
| **Qualcomm AI Hub** | API Token | [aihub.qualcomm.com](https://aihub.qualcomm.com) → **Account → Settings → API Token** → paste on `/app/sdks`. |
| **Hailo DFC** | `hailo_dataflow_compiler-*.whl` | [Hailo Developer Zone](https://hailo.ai/developer-zone/software-downloads/) (5.x for Hailo-10/15, 3.x for Hailo-8) → upload on `/app/sdks`. |
| **NXP eIQ / LiteRT** | None | One-click build on `/app/sdks`. |
| **DEEPX DX-COM** | None | One-click build on `/app/sdks` (pulls `dx-com` from PyPI). |
| **Axelera Metis (Voyager SDK)** | None | One-click build on `/app/sdks` (pulls `axelera-devkit==1.9.0`). |

## Supported Backends

| Backend | Output Artifacts | Notes |
| :--- | :--- | :--- |
| **Qualcomm QAIRT** (`qualcomm`) | `<name>.cpp` + `<name>.bin` | QNN graph source & weights (not a compiled SoC context binary). |
| **Qualcomm AI Hub** (`qaihub`) | `.dlc` / `.onnx` / `.tflite` + cloud profile | **Cloud-based:** uploads `.onnx` to Qualcomm AI Hub; no local calibration folders. |
| **Hailo DFC** (`hailo`) | `<name>.hef`, `.parsed.har`, `.optimized.har` | Includes DFC HAR performance profiling. |
| **NXP eIQ / LiteRT** (`nxp`) | `<name>.tflite` | `imx95` uses `eiq-neutron-sdk` (`neutron_compiler`); `imx8mp` uses `onnx2tf`. |
| **DEEPX DX-COM** (`deepx`) | `<name>.dxnn` + `dx_config.json` | Local `dxcom` compilation (`DX-M1`, INT8). |
| **Axelera Metis** (`axelera`) | `<name>.axm` + `compiler_config_final.toml` | Local Voyager SDK (`axelera-devkit==1.9.0`) compilation (INT8). |

For per-backend precision, bitwidth, and compiler flags (available under **Advanced** in the UI), see the vendor docs in `docs/` *(not yet created in this repo—you will need to add these files if linking to them)*.

## Quantization Sensitivity Analytics

Before running a full target compile, ToEdge can profile layer-by-layer quantization sensitivity using your uploaded calibration dataset:

- **Qualcomm (`qualcomm`), NXP (`nxp`), DEEPX (`deepx`), and Axelera (`axelera`):** Run label-free **AIMET-ONNX `QuantAnalyzer`** inside the **ONNX Utilities (`onnx-local:1.0`)** container (installable from `/app/sdks`). Computes per-layer SQNR (dB) against FP32 baseline outputs, per-layer MSE loss, and weight/activation histograms.
- **Hailo (`hailo`):** Uses Hailo's native `hailo-local` `analyze-noise` and Hailo Profiler HTML report workflow.
- **Qualcomm AI Hub (`qaihub`):** Cloud-based without local calibration folders; local sensitivity analysis is not applicable.

Both workflows flag sensitive layers (`< 10 dB`) directly in the UI, generate a standalone HTML report (**Open Report**), and never pollute conversion **History**.

## Notes & Licensing

- **Local-only by default:** Binds to `127.0.0.1:8080`. Exposing on a non-loopback address requires `TOEDGE_AUTH_TOKEN`. Without a token, requests must use a loopback `Host` (DNS-rebinding guard); add names via `TOEDGE_ALLOWED_HOSTS`. Only **Qualcomm AI Hub** uploads models to the cloud. See [SECURITY.md](SECURITY.md).
- **Files on disk:** Outputs are stored per run under `vendor_containers/<vendor>/cmon/output/runs/<run_id>/` (with latest copies in `output/`) and active configs at `vendor_containers/<vendor>/cmon/config.yaml`.
- **Licenses:** ToEdge source code is licensed under [LICENSE](LICENSE). Proprietary vendor SDKs are never bundled and remain governed by their respective vendor terms—see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Web Interface Development

The web interface in `frontend/` is React + TypeScript with [shadcn/ui](https://ui.shadcn.com) and Tailwind CSS. It talks to the Python app only through the JSON API at `/api/v1` (`app/api/v1.py`), which sits on the same service layer (`app/services/`) the classic interface uses. The Docker image builds it automatically; for local work you need Node 22:

```sh
make web       # build frontend/dist, served at /app/ by `python -m app.main`
make web-dev   # hot reload on http://localhost:5173/app/, proxying /api to :8080
```

Layer-noise analysis, environment preflight, `.alls` upload and the calibration preview are still classic-only; the web workspace links to them.