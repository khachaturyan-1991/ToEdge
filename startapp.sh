#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

./setup.sh

if [ -f ".env" ]; then
    set -a
    # shellcheck disable=SC1091
    source ".env"
    set +a
fi

TOEDGE_BIND_ADDRESS="${TOEDGE_BIND_ADDRESS:-127.0.0.1}"
TOEDGE_PORT="${TOEDGE_PORT:-8080}"
QAIRT_IMAGE="${QAIRT_IMAGE:-qairt-local:2.45}"
QAIHUB_IMAGE="${QAIHUB_IMAGE:-qaihub-local:1.0}"
HAILO_IMAGE="${HAILO_IMAGE:-hailo-local:5.3}"
NXP_IMAGE="${NXP_IMAGE:-nxp-local:1.0}"
DEEPX_IMAGE="${DEEPX_IMAGE:-deepx-local:1.0}"
AXELERA_IMAGE="${AXELERA_IMAGE:-axelera-local:1.9.0}"
export HOST_UID="${HOST_UID:-$(id -u)}"
export HOST_GID="${HOST_GID:-$(id -g)}"

if ! docker info >/dev/null 2>&1; then
    echo "ERROR: Docker daemon is not running or not accessible." >&2
    exit 1
fi

for img in "$QAIRT_IMAGE" "$QAIHUB_IMAGE" "$HAILO_IMAGE" "$NXP_IMAGE" "$DEEPX_IMAGE" "$AXELERA_IMAGE"; do
    if docker image inspect "$img" >/dev/null 2>&1; then
        echo "OK: Found vendor image $img"
    else
        echo "INFO: Vendor image '$img' is not built yet. Install it via http://${TOEDGE_BIND_ADDRESS}:${TOEDGE_PORT}/app/sdks or 'make build-<vendor>'."
    fi
done

docker compose up -d ui

echo "ToEdge UI is running at: http://${TOEDGE_BIND_ADDRESS}:${TOEDGE_PORT}"
# Stop with: docker compose down
