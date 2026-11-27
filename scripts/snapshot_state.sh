#!/usr/bin/env bash
# Keep the pipeline's working directory (RF_DATA_DIR) in a private S3 prefix between
# GitHub Actions runs of .github/workflows/snapshot.yml.
#
#   scripts/snapshot_state.sh pull       s3://$SNAPSHOT_BUCKET/state/data/ -> $STATE_DIR
#   scripts/snapshot_state.sh push       $STATE_DIR -> s3://$SNAPSHOT_BUCKET/state/data/ (mirror, --delete)
#   scripts/snapshot_state.sh pull-m5    s3://$SNAPSHOT_BUCKET/state/m5/ -> $STATE_DIR/m5 (raw M5 csvs)
#   scripts/snapshot_state.sh push-m5    $STATE_DIR/m5 -> s3://$SNAPSHOT_BUCKET/state/m5/ (after a Kaggle download)
#   scripts/snapshot_state.sh has-m5     exit 0 if the three M5 csvs are in s3://$SNAPSHOT_BUCKET/state/m5/
#
# Env: SNAPSHOT_BUCKET (required), STATE_DIR (default data/live), STATE_PREFIX (default state).
# Needs the AWS CLI and credentials (the workflow gets them through GitHub OIDC).
#
# What is synced: everything in RF_DATA_DIR - state.json, the SQLite forecast store
# (forecast.db), processed parquet, held-back feed days, model registry, inventory,
# reports - except the raw M5 csvs (m5/: ~450 MB, only read by `prepare`, kept once under
# state/m5/), the pipeline lock and temp files. `push` mirrors with --delete so a held-back
# day that was released is not restored by the next pull.
set -euo pipefail

cmd="${1:-}"
bucket="${SNAPSHOT_BUCKET:?set SNAPSHOT_BUCKET}"
dir="${STATE_DIR:-data/live}"
prefix="${STATE_PREFIX:-state}"
prefix="${prefix%/}"
remote="s3://$bucket/$prefix/data/"
m5_remote="s3://$bucket/$prefix/m5/"
M5_FILES="sales_train_evaluation.csv sell_prices.csv calendar.csv"
excludes=(--exclude "m5/*" --exclude ".pipeline.lock" --exclude "*.tmp" --exclude "*.db-journal")

log() { echo "[state] $*" >&2; }

case "$cmd" in
  pull)
    mkdir -p "$dir"
    log "pull $remote -> $dir"
    aws s3 sync "$remote" "$dir/" --delete --only-show-errors "${excludes[@]}"
    if [ -f "$dir/state.json" ]; then log "state found: $(du -sh "$dir" | cut -f1)"; else log "no state yet"; fi
    ;;
  push)
    [ -f "$dir/state.json" ] || { log "refusing to push: $dir/state.json missing"; exit 1; }
    log "push $dir -> $remote ($(du -sh --exclude=m5 "$dir" 2>/dev/null | cut -f1))"
    aws s3 sync "$dir/" "$remote" --delete --only-show-errors "${excludes[@]}"
    ;;
  pull-m5)
    mkdir -p "$dir/m5"
    log "pull $m5_remote -> $dir/m5"
    for f in $M5_FILES; do
      aws s3 cp "$m5_remote$f" "$dir/m5/$f" --only-show-errors
    done
    ;;
  push-m5)
    log "push $dir/m5 -> $m5_remote"
    for f in $M5_FILES; do
      aws s3 cp "$dir/m5/$f" "$m5_remote$f" --only-show-errors
    done
    ;;
  has-m5)
    listing="$(aws s3 ls "$m5_remote" 2>/dev/null || true)"
    for f in $M5_FILES; do
      grep -q " $f\$" <<<"$listing" || { log "missing $m5_remote$f"; exit 1; }
    done
    log "M5 csvs present in $m5_remote"
    ;;
  *)
    echo "usage: $0 pull|push|pull-m5|push-m5|has-m5" >&2
    exit 2
    ;;
esac
