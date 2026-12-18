#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
    cp ".env.example" ".env"
    echo "Created .env from .env.example"
fi

DIRS=(
    "jobs"
    "vendor_containers/qualcomm/cmon/models"
    "vendor_containers/qualcomm/cmon/calibration/images"
    "vendor_containers/qualcomm/cmon/output"
    "vendor_containers/qaihub/cmon/models"
    "vendor_containers/qaihub/cmon/calibration/images"
    "vendor_containers/qaihub/cmon/output"
    "vendor_containers/hailo/cmon/models"
    "vendor_containers/hailo/cmon/calibration/images"
    "vendor_containers/hailo/cmon/output"
    "vendor_containers/nxp/cmon/models"
    "vendor_containers/nxp/cmon/calibration/images"
    "vendor_containers/nxp/cmon/output"
    "vendor_containers/deepx/cmon/models"
    "vendor_containers/deepx/cmon/calibration/images"
    "vendor_containers/deepx/cmon/output"
    "vendor_containers/axelera/cmon/models"
    "vendor_containers/axelera/cmon/calibration/images"
    "vendor_containers/axelera/cmon/output"
)

for dir in "${DIRS[@]}"; do
    mkdir -p "$dir"
    chmod 755 "$dir"
done

for vendor in qualcomm qaihub hailo nxp deepx axelera; do
    cfg="vendor_containers/${vendor}/cmon/config.yaml"
    tmpl="config_templates/${vendor}.yaml"
    if [ ! -f "$cfg" ] && [ -f "$tmpl" ]; then
        cp "$tmpl" "$cfg"
        echo "Initialized $cfg from $tmpl"
    fi
done

echo "Workspace directories and permissions are ready."
