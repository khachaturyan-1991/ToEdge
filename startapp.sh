#!/usr/bin/env bash
set -euo pipefail

./setup.sh
docker compose up -d

# http://localhost:8080
# docker compose down
