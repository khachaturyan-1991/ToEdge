# Security Policy

## Supported Versions

ToEdge follows Semantic Versioning (`MAJOR.MINOR.PATCH`, tracked in [`VERSION`](VERSION) and `app.__version__`). Security fixes are applied to the latest `0.1.x` release branch.

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes |

## Local-First Security Architecture

ToEdge is designed as a single-user, local-first workstation application that orchestrates isolated Docker worker containers via `/var/run/docker.sock`:

1. **Loopback Binding by Default**:
   - The UI service binds exclusively to `127.0.0.1:8080` (`TOEDGE_BIND_ADDRESS=127.0.0.1`, `TOEDGE_HOST=127.0.0.1`).
   - Exposing the service on a non-loopback interface (`0.0.0.0` or a LAN IP) is blocked at startup unless `TOEDGE_AUTH_TOKEN` is explicitly set.
2. **Docker Socket Trust Boundary**:
   - Because the UI container mounts `/var/run/docker.sock` to launch vendor conversion containers, anyone with network access to the UI should be treated as having local Docker privileges.
   - Never expose ToEdge directly to the public internet or untrusted networks without `TOEDGE_AUTH_TOKEN` and TLS termination.
3. **Credential & SDK Handling**:
   - Qualcomm AI Hub API tokens are stored exclusively inside the persistent `qaihub_config` Docker volume (`/root/.qai_hub/client.ini` with `0600` permissions) and are redacted from surfaced logs and error messages.
   - Proprietary vendor SDK installers (`.zip`, `.whl`) must be obtained directly from the respective vendor portals and are excluded from version control and release archives.

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues if they involve exploitable remote code execution, authentication bypass, or path traversal.

When reporting a security issue or opening a bug report:
- **Never attach or paste**:
  - Qualcomm AI Hub API tokens (`client.ini` contents or `QAI_HUB_API_TOKEN`)
  - `TOEDGE_AUTH_TOKEN` values or `.env` files containing secrets
  - Proprietary vendor SDK archives/wheels (`QAIRT` `.zip`, Hailo `.whl`, DEEPX tarballs)
  - Private or proprietary customer `.onnx` models or calibration image datasets
- Use the synthetic reference generator (`python3 scripts/generate_reference_example.py`) to reproduce issues whenever possible.
