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

TOEDGE_PORT="${TOEDGE_PORT:-8080}"
QAIRT_IMAGE="${QAIRT_IMAGE:-qairt-local:2.45}"
HAILO_IMAGE="${HAILO_IMAGE:-hailo-local:5.3}"

if ! docker info >/dev/null 2>&1; then
    echo "ERROR: Docker daemon is not running or not accessible." >&2
    exit 1
fi

for img in "$QAIRT_IMAGE" "$HAILO_IMAGE"; do
    if docker image inspect "$img" >/dev/null 2>&1; then
        echo "OK: Found vendor image $img"
    else
        echo "WARNING: Vendor image '$img' is not built yet. Export for that vendor will fail until built."
    fi
done

docker compose up -d

echo "ToEdge UI is running at: http://localhost:${TOEDGE_PORT}"
# Stop with: docker compose down
