#!/bin/sh
# One-shot setup for an Amazon Linux 2023 instance (tested logic only; paste into the EC2 browser terminal).
#   ROLL_NO=23I-3006 SLACK_WEBHOOK_URL='https://hooks.slack.com/...' sh ec2_setup.sh
# Optional replay values: DATA_MODE=replay MARKET_API_URL=... MARKET_API_TOKEN=... SESSION_ID=...
# Safe to re-run. Never prints the webhook or token. Never runs "down -v".
set -eu
# Guard FIRST, before any change: this makes system changes (swap, docker, /etc/fstab) and is only for the EC2 instance.
if ! grep -q "Amazon Linux" /etc/os-release 2>/dev/null || ! command -v dnf >/dev/null 2>&1; then
  echo "STOP: this script is for the Amazon Linux EC2 instance, not this machine. Nothing was changed." >&2
  exit 1
fi
: "${ROLL_NO:?set ROLL_NO}"
REPO=https://github.com/abdullah-farooqi/nvda-23I-3006.git
DIR=${DIR:-$HOME/nvda-23I-3006}
COMPOSE_VERSION=v2.29.7

echo "== 1/6 swap (1 GB RAM is tight for Python + monitoring)"
if ! swapon --show | grep -q /swapfile; then
  [ -f /swapfile ] || { sudo dd if=/dev/zero of=/swapfile bs=1M count=2048 status=none && sudo chmod 600 /swapfile && sudo mkswap /swapfile >/dev/null; }
  sudo swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

echo "== 2/6 docker, git, compose plugin"
sudo dnf install -y docker git >/dev/null
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER" || true
if ! sudo docker compose version >/dev/null 2>&1; then
  sudo mkdir -p /usr/local/lib/docker/cli-plugins
  sudo curl -fsSL "https://github.com/docker/compose/releases/download/${COMPOSE_VERSION}/docker-compose-linux-$(uname -m)" \
       -o /usr/local/lib/docker/cli-plugins/docker-compose
  sudo chmod +x /usr/local/lib/docker/cli-plugins/docker-compose
fi
sudo docker compose version

echo "== 3/6 code"
if [ -d "$DIR/.git" ]; then git -C "$DIR" pull --ff-only; else git clone "$REPO" "$DIR"; fi
cd "$DIR"

echo "== 4/6 .env (values are never echoed)"
umask 077
{
  echo "ROLL_NO=$ROLL_NO"
  echo "DATA_MODE=${DATA_MODE:-offline}"
  echo "DATASET_PATH=/data/nvda.csv"
  echo "EVIDENCE_PATH=/evidence"
  echo "POLL_SECONDS=${POLL_SECONDS:-5}"
  echo "BARS_LIMIT=${BARS_LIMIT:-750}"
  echo "MARKET_API_URL=${MARKET_API_URL:-}"
  echo "MARKET_API_TOKEN=${MARKET_API_TOKEN:-}"
  echo "SESSION_ID=${SESSION_ID:-}"
  echo "SLACK_WEBHOOK_URL=${SLACK_WEBHOOK_URL:-}"
} > .env
C="sudo docker compose -f compose.yaml -f compose.ec2.yaml"

echo "== 5/6 start (prebuilt public image, no build)"
$C pull app
$C up -d --no-build

echo "== 6/6 wait for ready"
for i in $(seq 1 60); do
  r=$(curl -s -m 3 localhost:8000/ready || true)
  case "$r" in *'"ready":true'*) break;; esac; sleep 3
done
echo "ready: $r"
$C ps
T=$(curl -s -m 3 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' || true)
IP=$(curl -s -m 3 -H "X-aws-ec2-metadata-token: $T" http://169.254.169.254/latest/meta-data/public-ipv4 || true)
echo "public API (needs inbound TCP 8000 in the security group): http://${IP:-<public-ip>}:8000/agent/status"
echo "replay later: edit .env (DATA_MODE=replay + MARKET_API_URL/TOKEN/SESSION_ID), then: $C up -d --no-build"
echo "do NOT run 'down -v' (it deletes the evidence volume). Run replay on ONE machine only: stop the laptop stack first."
