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

if ! docker info >/dev/null 2>&1; then
    echo "ERROR: Docker daemon is not running or not reachable." >&2
    exit 1
fi

check_hailo() {
    local whl_path="vendor_containers/hailo/${HAILO_WHL}"
    if [ ! -f "$whl_path" ]; then
        echo "ERROR: Missing Hailo SDK wheel at '$whl_path'." >&2
        echo "Place '${HAILO_WHL}' in 'vendor_containers/hailo/' (or set HAILO_WHL in .env) before building." >&2
        exit 1
    fi
    echo "OK: Found Hailo SDK wheel at $whl_path"
}

check_qualcomm() {
    if ! command -v curl >/dev/null 2>&1; then
        echo "WARNING: curl not found on host; Qualcomm image build downloads QAIRT inside Docker." >&2
    fi
    echo "OK: Qualcomm build prerequisites verified (Docker ready)."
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
