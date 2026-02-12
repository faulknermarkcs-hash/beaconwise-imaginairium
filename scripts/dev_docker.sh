#!/usr/bin/env bash
set -euo pipefail

echo "Starting Commons API (8080) and ImaginAIrium UI (8501) via docker compose..."
docker compose up --build
