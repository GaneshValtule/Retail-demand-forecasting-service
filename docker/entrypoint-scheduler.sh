#!/bin/sh
# Scheduler container entrypoint.
#
# First start (idempotent, guarded by $RF_DATA_DIR/.bootstrapped):
#   1. get the raw M5 files into $RF_RAW_DIR, in this order of preference:
#        a. real M5 csvs mounted read-only at $RF_M5_IMPORT_DIR (host ./data/m5)
#        b. csvs already in $RF_RAW_DIR (an earlier, interrupted bootstrap)
#        c. RF_DEMO=1 -> synthetic M5-format data (`cli synth`, seed RF_DEMO_SEED=42;
#           size RF_DEMO_DAYS=900 x RF_DEMO_ITEMS_PER_DEPT=8 per dept)
#        d. KAGGLE_USERNAME + KAGGLE_KEY set -> `cli download`
#   2. `cli prepare` (hold back the last days as the simulated live feed)
#   3. `cli bootstrap` (DB schema, initial model, first forecast)
# Then: run supercronic with docker/crontab, the schedule taken from TICK_SCHEDULE.
# Set RF_FORCE_BOOTSTRAP=1 to redo the bootstrap on an existing volume. Each value is
# applied once (recorded in $RF_DATA_DIR/.force-bootstrap), so a container restart does
# not bootstrap again; use another value (2, a date, ...) to force a later re-bootstrap.
set -eu
cd /app

DATA_DIR="${RF_DATA_DIR:-/app/data}"
RAW_DIR="${RF_RAW_DIR:-$DATA_DIR/m5}"
IMPORT_DIR="${RF_M5_IMPORT_DIR:-/import/m5}"
MARKER="$DATA_DIR/.bootstrapped"
FORCE_MARKER="$DATA_DIR/.force-bootstrap"
FORCE="${RF_FORCE_BOOTSTRAP:-0}"
force_pending() {
  [ -n "$FORCE" ] && [ "$FORCE" != "0" ] && [ "$(cat "$FORCE_MARKER" 2>/dev/null)" != "$FORCE" ]
}
M5_FILES="sales_train_evaluation.csv sell_prices.csv calendar.csv"
SCHEDULE="${TICK_SCHEDULE:-*/10 * * * *}"

log() { echo "[scheduler $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
cli() { log "rf $*"; python -m retail_forecast.cli "$@"; }
has_m5() {
  for f in $M5_FILES; do [ -s "$1/$f" ] || return 1; done
  return 0
}

if [ -f "$MARKER" ] && ! force_pending; then
  log "already bootstrapped: $(cat "$MARKER")"
else
  mkdir -p "$DATA_DIR" "$RAW_DIR"
  # A forced bootstrap must not leave a half-done marker behind if it fails.
  rm -f "$MARKER"
  if has_m5 "$IMPORT_DIR"; then
    log "using real M5 files from $IMPORT_DIR"
    for f in $M5_FILES; do cp "$IMPORT_DIR/$f" "$RAW_DIR/$f"; done
    source="m5"
  elif has_m5 "$RAW_DIR"; then
    log "using M5-format files already in $RAW_DIR"
    source="existing"
  elif [ "${RF_DEMO:-0}" = "1" ]; then
    log "RF_DEMO=1: generating synthetic M5-format data in $RAW_DIR"
    stores_arg=""
    if [ -n "${RF_STORES:-}" ] && [ "${RF_STORES}" != "all" ]; then stores_arg="--stores=$RF_STORES"; fi
    # shellcheck disable=SC2086
    cli synth --days "${RF_DEMO_DAYS:-900}" --items-per-dept "${RF_DEMO_ITEMS_PER_DEPT:-8}" \
      --seed "${RF_DEMO_SEED:-42}" $stores_arg
    source="synthetic"
  elif [ -n "${KAGGLE_USERNAME:-}" ] && [ -n "${KAGGLE_KEY:-}" ]; then
    log "downloading M5 from Kaggle"
    cli download
    source="kaggle"
  else
    log "ERROR: no data. Put the M5 csvs ($M5_FILES) in ./data/m5 on the host," \
        "or set RF_DEMO=1 (synthetic data), or KAGGLE_USERNAME/KAGGLE_KEY in .env." \
        "Retrying in 60s."
    sleep 60
    exit 1
  fi
  has_m5 "$RAW_DIR" || { log "ERROR: $RAW_DIR still lacks $M5_FILES"; sleep 30; exit 1; }
  cli prepare
  cli bootstrap
  echo "source=$source stores=${RF_STORES:-config} at=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$MARKER"
  if [ -n "$FORCE" ] && [ "$FORCE" != "0" ]; then echo "$FORCE" > "$FORCE_MARKER"; fi
  log "bootstrap complete"
fi

sed "s|@TICK_SCHEDULE@|$SCHEDULE|" /app/docker/crontab > /tmp/crontab
log "tick schedule: $SCHEDULE"
supercronic -test /tmp/crontab
exec supercronic -passthrough-logs /tmp/crontab
