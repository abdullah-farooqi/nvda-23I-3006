#!/bin/sh
# Sends a real test alert through Alertmanager -> Slack, then saves REDACTED delivery proof (no webhook URL).
# Needs the stack up and SLACK_WEBHOOK_URL set in .env. Usage: scripts/fire_test_alert.sh
set -eu
AM=${AM:-http://localhost:9093}
NOW=$(date -u +%Y-%m-%dT%H:%M:%SZ)
curl -fsS -XPOST "$AM/api/v2/alerts" -H 'Content-Type: application/json' \
  -d "[{\"labels\":{\"alertname\":\"DriftDetected\",\"severity\":\"warning\",\"source\":\"manual-delivery-test\"},\"annotations\":{\"summary\":\"Test alert from NVDA service ($NOW)\"}}]"
sleep 15
mkdir -p evidence
{
  echo "# Alertmanager Slack delivery evidence, $NOW (webhook redacted)"
  curl -fsS "$AM/metrics" | grep -E '^alertmanager_notifications(_failed)?_total\{integration="slack"'
  curl -fsS "$AM/api/v2/alerts" | sed -E 's#https://hooks\.slack\.com/[^"]*#[REDACTED]#g'
} > evidence/slack_delivery.txt
cat evidence/slack_delivery.txt
