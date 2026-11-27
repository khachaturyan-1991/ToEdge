#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Run base workspace initialization (directories, .env, default configs)
./setup.sh

if [ -f ".env" ]; then
    set -a
    # shellcheck disable=SC1091
    source ".env"
    set +a
fi

TARGET="${1:-all}"
HAILO_WHL="${HAILO_WHL:-hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl}"
QAIRT_ZIP="${QAIRT_ZIP:-v2.45.0.260326.zip}"

if ! docker info >/dev/null 2>&1; then
    echo "ERROR: Docker daemon is not running or not reachable." >&2
    exit 1
fi

check_hailo() {
    local whl_path="vendor_containers/hailo/${HAILO_WHL}"
    if [ ! -f "$whl_path" ]; then
        echo "ERROR: Missing Hailo SDK wheel at '$whl_path'." >&2
        echo "Place '${HAILO_WHL}' in 'vendor_containers/hailo/' (or set HAILO_WHL in .env, or upload via /install) before building." >&2
        exit 1
    fi
    echo "OK: Found Hailo SDK wheel at $whl_path"
}

check_qualcomm() {
    local zip_path="vendor_containers/qualcomm/${QAIRT_ZIP}"
    if [ ! -f "$zip_path" ]; then
        echo "ERROR: Missing Qualcomm QAIRT SDK archive at '$zip_path'." >&2
        echo "Place '${QAIRT_ZIP}' in 'vendor_containers/qualcomm/' (or set QAIRT_ZIP in .env, or upload via /install) before building." >&2
        exit 1
    fi
    echo "OK: Found Qualcomm QAIRT SDK archive at $zip_path"
}

case "$TARGET" in
    hailo)
        check_hailo
        ;;
    qualcomm)
        check_qualcomm
        ;;
    all)
        check_qualcomm
        check_hailo
        ;;
    *)
        echo "Usage: $0 [all|qualcomm|hailo]" >&2
        exit 1
        ;;
esac
