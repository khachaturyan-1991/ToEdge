# ToEdge — Build Tooling & Container Security Audit Log (`SECURITY_AUDIT.md`)

This document records the dependency and container vulnerability scanning procedure, minimum build-tooling floors, and runtime-specific advisory dispositions for ToEdge release candidates (**F13**).

---

## 1. Enforced Build-Tooling Floors

Every Dockerfile in the repository (`Dockerfile.ui` and `vendor_containers/{qualcomm,qaihub,hailo,nxp,deepx,onnx}/Dockerfile`) enforces:

1. **Patched `pip` floor (`pip>=26.2`)**: Remediates all six `pip==25.0.1` advisories identified during the November 2026 release audit (`CVE-2025-8869`, `CVE-2026-1703`, `CVE-2026-3219`, `CVE-2026-6357`, `CVE-2026-8643`, and `CVE-2026-13346`).
2. **Build-time dependency graph verification (`python -m pip check`)**: Fails the image build immediately if any installed distribution has incompatible or missing requirement constraints.

---

## 2. Repeatable Dependency & Dockerfile Audit Commands

### 2.1 Offline Dockerfile & Pin Audit (No Network Required)
Run the automated verification script (also invoked by `make audit-deps` and unit tests):

```bash
python3 scripts/security_audit.py
```

### 2.2 Online PyPI Advisory Scan (Release Gate)
Query live PyPI vulnerability metadata for all pinned dependencies in `requirements.txt`:

```bash
python3 scripts/security_audit.py --online --json
```

### 2.3 Container OS & Image Vulnerability Scan (Release Gate)
Before tagging a release or publishing container images, scan the built UI image and any built vendor worker images with Trivy or Grype:

```bash
# Scan UI image (OS packages + Python site-packages)
trivy image --severity HIGH,CRITICAL toedge-ui:latest

# Scan locally built vendor worker images (when present)
for img in qairt-local:2.45 qaihub-local:1.0 hailo-local:5.3 nxp-local:1.0 deepx-local:1.0 onnx-local:1.0; do
    if docker image inspect "$img" >/dev/null 2>&1; then
        trivy image --severity HIGH,CRITICAL "$img"
    fi
done
```

---

## 3. Recorded Audit Results & Runtime Exceptions

| Date | Scope | Finding / Advisory | Status / Disposition |
| :--- | :--- | :--- | :--- |
| 2026-11-27 | `Dockerfile.ui` (`python:3.12.16-slim-bookworm`) + 6 worker Dockerfiles | `pip==25.0.1` (`CVE-2025-8869`, `CVE-2026-1703`, `CVE-2026-3219`, `CVE-2026-6357`, `CVE-2026-8643`, `CVE-2026-13346`) | **Remediated in source**: All 7 Dockerfiles now upgrade to `pip>=26.2` and execute `python -m pip check` during image build. Note: `CVE-2025-8869` tar extraction fallback is also mitigated at runtime by Python 3.12.16's native PEP 706 `tarfile` extraction filter, and `pip` is not invoked by the running NiceGUI web request path. |
| 2026-11-27 | `requirements.txt` (`nicegui==4.0.0`, `PyYAML==6.0.4`, `docker==7.2.0`, `onnx==1.23.2`, `Pillow==13.0.0`, `numpy==2.5.5`) | PyPI exact-version advisory check | **0 advisories reported** across all 6 direct pinned packages and 54 transitive packages in `toedge-ui:latest`. |
| 2026-11-27 | Container OS & Vendor SDK Images | Debian Bookworm / Ubuntu 22.04 & 24.04 base images | **Scope boundary**: The PyPI JSON check covers Python packages only, not Debian/Ubuntu OS packages or proprietary vendor SDK binaries. Run `trivy image` per Section 2.3 whenever rebuilding `toedge-ui:latest` or vendor images. |
