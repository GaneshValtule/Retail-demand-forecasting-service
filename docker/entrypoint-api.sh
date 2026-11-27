#!/bin/sh
# API container entrypoint: create the tables if they are missing (so the API
# answers "degraded" instead of erroring before the first bootstrap), then
# serve the FastAPI app.
set -eu
cd /app
i=1
while [ "$i" -le 10 ]; do
  if python -m retail_forecast.cli init-db; then
    break
  fi
  echo "[api] init-db failed (attempt $i/10), retrying in 3s" >&2
  i=$((i + 1))
  sleep 3
done
exec uvicorn retail_forecast.api.main:app \
  --host 0.0.0.0 --port 8000 \
  --workers "${API_WORKERS:-2}" \
  --proxy-headers --forwarded-allow-ips='*'
