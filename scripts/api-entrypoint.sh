#!/usr/bin/env bash
set -euo pipefail

PY="${PYTHON:-/app/.venv/bin/python}"

export PYTHONPATH="${PYTHONPATH:-/app}"
export API_JOBS_DIR="${API_JOBS_DIR:-/app/logs/api/jobs}"

if ! "$PY" -c "import fastapi, uvicorn" 2>/dev/null; then
  echo "[api] ERROR: image missing fastapi/uvicorn — rebuild: docker build -t traider:latest ."
  exit 1
fi

uvicorn_args=(
  traider.api.app:app
  --host "${API_HOST:-0.0.0.0}"
  --port "${API_PORT:-8000}"
)
if [[ "${API_RELOAD:-0}" == "1" ]]; then
  uvicorn_args+=(--reload --reload-dir /app/traider)
fi
exec "$PY" -m uvicorn "${uvicorn_args[@]}"
