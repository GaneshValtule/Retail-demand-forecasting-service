#!/usr/bin/env bash
# One-time setup of the forecasting stack on a fresh Amazon Linux 2023 instance.
#
#   REPO_URL=https://github.com/<you>/<repo>.git bash ec2-setup.sh
#
# Optional env: BRANCH (main), APP_DIR (~/retail-forecast), RF_DEMO (1), RF_STORES (CA_1),
#               S3_BUCKET (empty), AWS_REGION (instance region), SWAP_GB (4, 0 = none),
#               DASHBOARD_PORT (80).
# Re-running is safe: packages/plugins/swap are skipped when present, the repo is
# pulled instead of cloned and an existing .env is kept.
set -euo pipefail

REPO_URL="${REPO_URL:?set REPO_URL to the git URL of this repository}"
BRANCH="${BRANCH:-main}"
APP_DIR="${APP_DIR:-$HOME/retail-forecast}"
RF_DEMO="${RF_DEMO:-1}"
RF_STORES="${RF_STORES:-CA_1}"
S3_BUCKET="${S3_BUCKET:-}"
SWAP_GB="${SWAP_GB:-4}"
DASHBOARD_PORT="${DASHBOARD_PORT:-80}"

# Pinned plugin versions + sha256 from the GitHub releases (docker/compose, docker/buildx).
COMPOSE_VERSION=v5.8.0
COMPOSE_SHA256_X86_64=b8840f5008c447f41fce0a57ae3adeab42c89b1eb6e6012524bcabbfb4ffbaf6
COMPOSE_SHA256_AARCH64=1a9c918b2fb49b9c87f0018c64b5abd0d30715155e98dc939779fbaee6c414d3
BUILDX_VERSION=v0.39.1
BUILDX_SHA256_AMD64=903090816da68f8bc1a2ff5346dd163a5adacfce4548d003c75df42cd47a9bf4
BUILDX_SHA256_ARM64=05c88e0f9152825e609a1cdb391faf14d5f94d23d071eaecb87bae69d98da8b8

log() { echo "==> $*"; }

imds() {  # IMDSv2 lookup, empty on failure
  local token
  token=$(curl -fsS -m 2 -X PUT http://169.254.169.254/latest/api/token \
    -H "X-aws-ec2-metadata-token-ttl-seconds: 60" 2>/dev/null) || return 0
  curl -fsS -m 2 -H "X-aws-ec2-metadata-token: $token" "http://169.254.169.254/latest/$1" 2>/dev/null || true
}

fetch_verified() {  # url sha256 dest
  local tmp; tmp=$(mktemp)
  curl -fsSL -o "$tmp" "$1"
  echo "$2  $tmp" | sha256sum -c - >/dev/null
  sudo install -m 0755 "$tmp" "$3"
  rm -f "$tmp"
}

# --- 1. Docker engine, git ---------------------------------------------------
if ! command -v docker >/dev/null 2>&1; then
  log "installing docker and git"
  sudo dnf install -y docker git
fi
command -v git >/dev/null 2>&1 || sudo dnf install -y git
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"   # takes effect on the next login (used by the deploy workflow)

# --- 2. Compose + buildx CLI plugins (not packaged for AL2023) ---------------
PLUGINS=/usr/local/lib/docker/cli-plugins
sudo mkdir -p "$PLUGINS"
case "$(uname -m)" in
  x86_64)  c_arch=x86_64;  c_sha=$COMPOSE_SHA256_X86_64;  b_arch=amd64; b_sha=$BUILDX_SHA256_AMD64 ;;
  aarch64) c_arch=aarch64; c_sha=$COMPOSE_SHA256_AARCH64; b_arch=arm64; b_sha=$BUILDX_SHA256_ARM64 ;;
  *) echo "unsupported architecture $(uname -m)" >&2; exit 1 ;;
esac
if ! sudo docker compose version 2>/dev/null | grep -q "${COMPOSE_VERSION#v}"; then
  log "installing docker compose $COMPOSE_VERSION"
  fetch_verified "https://github.com/docker/compose/releases/download/$COMPOSE_VERSION/docker-compose-linux-$c_arch" \
    "$c_sha" "$PLUGINS/docker-compose"
fi
if ! sudo docker buildx version 2>/dev/null | grep -q "${BUILDX_VERSION}"; then
  log "installing docker buildx $BUILDX_VERSION"
  fetch_verified "https://github.com/docker/buildx/releases/download/$BUILDX_VERSION/buildx-$BUILDX_VERSION.linux-$b_arch" \
    "$b_sha" "$PLUGINS/docker-buildx"
fi
sudo docker compose version
sudo docker buildx version

# --- 3. Swap (LightGBM training peaks above what small instances have) -------
if [ "$SWAP_GB" -gt 0 ] && ! swapon --show | grep -q .; then
  log "creating ${SWAP_GB} GB swap file"
  sudo dd if=/dev/zero of=/swapfile bs=1M count=$((SWAP_GB * 1024)) status=none
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile >/dev/null
  sudo swapon /swapfile
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
  echo 'vm.swappiness=10' | sudo tee /etc/sysctl.d/90-swappiness.conf >/dev/null
  sudo sysctl -q -p /etc/sysctl.d/90-swappiness.conf
fi

# --- 4. Code ------------------------------------------------------------------
if [ -d "$APP_DIR/.git" ]; then
  log "updating $APP_DIR"
  git -C "$APP_DIR" fetch --prune origin "$BRANCH"
  git -C "$APP_DIR" checkout -q "$BRANCH"
  git -C "$APP_DIR" pull --ff-only origin "$BRANCH"
else
  log "cloning $REPO_URL into $APP_DIR"
  git clone --branch "$BRANCH" "$REPO_URL" "$APP_DIR"
fi
cd "$APP_DIR"
mkdir -p data/m5 data/reports

# --- 5. .env (kept if it already exists) -------------------------------------
if [ ! -f .env ]; then
  log "writing .env"
  region="${AWS_REGION:-$(imds meta-data/placement/region)}"
  password=$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')
  cp .env.example .env
  sed -i \
    -e "s|^POSTGRES_PASSWORD=.*|POSTGRES_PASSWORD=$password|" \
    -e "s|^RF_DEMO=.*|RF_DEMO=$RF_DEMO|" \
    -e "s|^RF_STORES=.*|RF_STORES=$RF_STORES|" \
    -e "s|^S3_BUCKET=.*|S3_BUCKET=$S3_BUCKET|" \
    -e "s|^AWS_REGION=.*|AWS_REGION=${region:-us-east-1}|" \
    -e "s|^DASHBOARD_PORT=.*|DASHBOARD_PORT=$DASHBOARD_PORT|" \
    .env
  chmod 600 .env
fi

# --- 6. Start -----------------------------------------------------------------
log "building and starting the stack (first build takes a few minutes)"
sudo docker compose up -d --build
sudo docker compose ps

ip=$(imds meta-data/public-ipv4)
log "dashboard: http://${ip:-<public-ip>}:${DASHBOARD_PORT}/"
log "first bootstrap progress: cd $APP_DIR && docker compose logs -f scheduler"
log "MLflow UI (from your machine): ssh -L 5000:127.0.0.1:5000 $USER@${ip:-<public-ip>} then http://localhost:5000"
