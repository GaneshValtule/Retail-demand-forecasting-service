# Python image used by the API, the scheduler and one-off jobs.
#   base      - Python + pinned dependencies only (CI runs pytest in it with the repo mounted)
#   app       - base + project code; default command serves the FastAPI app
#   scheduler - app + supercronic; runs the daily tick on a cron schedule
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src RF_DATA_DIR=/app/data
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 git curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --root-user-action=ignore -r requirements.txt

FROM base AS app
COPY pyproject.toml ./
COPY config ./config
COPY src ./src
COPY tests ./tests
COPY scripts ./scripts
COPY docker ./docker
RUN pip install --root-user-action=ignore --no-deps -e . \
    && sed -i 's/\r$//' docker/*.sh docker/crontab \
    && chmod +x docker/*.sh
EXPOSE 8000
ENTRYPOINT ["/app/docker/env.sh"]
CMD ["/app/docker/entrypoint-api.sh"]

FROM app AS scheduler
# supercronic: cron for containers (logs to stdout, passes env through, no overlapping runs).
# Version and checksums from https://github.com/aptible/supercronic/releases/tag/v0.2.51
ARG TARGETARCH
ARG SUPERCRONIC_VERSION=v0.2.51
ARG SUPERCRONIC_SHA1_AMD64=1692066e350a88ff4d7d6474fe3c7a6c41ec5e89
ARG SUPERCRONIC_SHA1_ARM64=9d4c2000493215a1898502b2fc2dada3e8ea8c7a
RUN set -eu; \
    arch="${TARGETARCH:-amd64}"; \
    case "$arch" in \
      amd64) sha1="$SUPERCRONIC_SHA1_AMD64" ;; \
      arm64) sha1="$SUPERCRONIC_SHA1_ARM64" ;; \
      *) echo "unsupported arch $arch" >&2; exit 1 ;; \
    esac; \
    bin="supercronic-linux-$arch"; \
    curl -fsSLo "/tmp/$bin" "https://github.com/aptible/supercronic/releases/download/${SUPERCRONIC_VERSION}/$bin"; \
    echo "$sha1  /tmp/$bin" | sha1sum -c -; \
    install -m 0755 "/tmp/$bin" /usr/local/bin/supercronic; \
    rm -f "/tmp/$bin"; \
    supercronic -version || true
CMD ["/app/docker/entrypoint-scheduler.sh"]
