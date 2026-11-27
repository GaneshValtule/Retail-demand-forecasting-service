#!/bin/sh
# One simulated day: release the next held-back day into the feed inbox and run
# the daily pipeline (ingest/validate -> monitoring -> retrain every
# mlops.retrain_every_days -> forecast -> reorder recommendations).
# supercronic never starts a second tick while one is still running.
set -eu
cd /app
start=$(date +%s)
python -m retail_forecast tick
echo "[tick] finished in $(( $(date +%s) - start ))s"
