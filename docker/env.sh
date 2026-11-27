#!/bin/sh
# Image entrypoint for every Python container (api, scheduler, one-off `compose run`).
# LightGBM (num_threads: 0) uses OMP_NUM_THREADS threads. Oversubscribed OpenMP threads
# spin and can make training 100x slower, so default to (vCPUs - 1), minimum 1.
# Override with OMP_NUM_THREADS in .env.
if [ -z "${OMP_NUM_THREADS:-}" ]; then
  n=$(nproc 2>/dev/null || echo 2)
  OMP_NUM_THREADS=$(( n > 1 ? n - 1 : 1 ))
fi
export OMP_NUM_THREADS
exec "$@"
