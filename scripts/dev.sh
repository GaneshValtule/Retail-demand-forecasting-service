#!/usr/bin/env sh
# Run a command inside the dev image with the repo mounted at /app.
#   scripts/dev.sh pytest tests/test_features.py
#   RF_DATA_DIR=/app/data/tmp-x scripts/dev.sh python -m retail_forecast backtest
# Set RF_DATA_DIR to a private directory when several jobs run at once.
# RF_RAW_DIR defaults to $RF_DATA_DIR/m5. DATABASE_URL and MLFLOW_TRACKING_URI are
# forwarded when set (otherwise SQLite at $RF_DATA_DIR/forecast.db, no MLflow).
# OMP_NUM_THREADS defaults to 2: several jobs share the host and LightGBM thrashes otherwise.
REPO="$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))"
DATA_DIR="${RF_DATA_DIR:-/app/data}"
set -- -e RF_DATA_DIR="$DATA_DIR" \
  -e RF_RAW_DIR="${RF_RAW_DIR:-$DATA_DIR/m5}" \
  -e RF_STORES="${RF_STORES:-}" \
  -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" \
  ${DATABASE_URL:+-e DATABASE_URL="$DATABASE_URL"} \
  ${MLFLOW_TRACKING_URI:+-e MLFLOW_TRACKING_URI="$MLFLOW_TRACKING_URI"} \
  -e PYTHONPATH=/app/src rf-base:dev "$@"
exec env MSYS_NO_PATHCONV=1 docker run --rm -i -v "$REPO:/app" -w /app "$@"
