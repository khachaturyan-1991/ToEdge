# Contributing to ToEdge

Thank you for contributing to ToEdge! This document covers development setup, testing, safe issue reporting, and the maintainer release checklist.

## Development Workflow

1. **First-Run Setup**:
   ```sh
   bash startapp.sh
   ```
   This initializes `.env` and clean vendor workspace directories (`vendor_containers/<vendor>/cmon/`) and starts only the `ui` container on `http://127.0.0.1:8080`.
2. **Adapter Contract**:
   - All vendor-specific logic belongs in `app/vendors/<slug>.py` subclassing `VendorAdapter` (`app/vendors/base.py`) and in the isolated worker container under `vendor_containers/<slug>/`.
   - Keep `app/ui/pages.py` and `app/ui/components.py` vendor-agnostic.
3. **Testing & Dependency Auditing**:
   - Run the unit test suite (no proprietary vendor SDKs or hardware required):
     ```sh
     make test
     ```
   - Run the build-tooling and dependency security audit:
     ```sh
     make audit-deps
     ```

## Safe Issue & Bug Reporting Guidelines

When filing an issue or submitting pull requests:
- **Do NOT include secrets or tokens**: Never paste `QAI_HUB_API_TOKEN`, `/root/.qai_hub/client.ini`, `TOEDGE_AUTH_TOKEN`, or `.env` files.
- **Do NOT attach restricted vendor SDK binaries**: Never upload Qualcomm QAIRT `.zip` archives, Hailo DFC `.whl` wheels, or proprietary compiler binaries.
- **Do NOT attach private models or datasets**: Reproduce conversion/UI issues using the built-in synthetic model and calibration generator:
  ```sh
  python3 scripts/generate_reference_example.py --output-dir examples/reference
  ```

## Maintainer Release Checklist

Before tagging a new release (`vMAJOR.MINOR.PATCH`) or creating a source bundle:

1. **Version Bump**:
   - Update [`VERSION`](VERSION) and [`CHANGELOG.md`](CHANGELOG.md) with the target Semantic Version (e.g. `0.1.0`).
2. **Dependency & Build Audit**:
   - Run `python3 scripts/security_audit.py` (`make audit-deps`) and confirm all Dockerfiles enforce `"pip>=26.2"` and `python -m pip check` and `requirements.txt` pins are valid.
3. **Publication & History Hygiene Scan**:
   - Run `python3 scripts/publication_audit.py` to verify no personal filesystem paths, secret tokens, untracked active configs, or proprietary `.zip`/`.whl` archives are tracked in the working tree.
4. **Unit & Reference Tests**:
   - Run `make test` and verify all unit tests pass.
5. **Clean Source Archive Verification**:
   - Run `git archive --format=zip --output=ToEdge-release.zip HEAD` and inspect the archive listing to ensure third-party SDK archives, active `vendor_containers/*/cmon/config.yaml`, `models/`, `calibration/`, `output/`, and `jobs/` are excluded.
