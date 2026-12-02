#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "Starting MfgAgent Interactive Workflow Studio..."
echo "  API + Studio UI: http://127.0.0.1:8000"
echo "  (For frontend hot-reload dev mode, also run: cd frontend && npm run dev -> http://127.0.0.1:5173)"

exec "$ROOT_DIR/.venv/bin/uvicorn" mfg_agent.api.main:app --host 0.0.0.0 --port 8000
