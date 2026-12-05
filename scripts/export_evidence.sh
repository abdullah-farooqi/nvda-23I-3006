#!/bin/sh
# After a replay: copy the persistent evidence (receipts, traces, raw snapshots, model artifacts) out of the running
# stack into ./evidence/replay so it can be committed. Does NOT stop containers or delete volumes. Contains no tokens.
set -eu
OUT=${1:-evidence/replay}
mkdir -p "$OUT"
docker compose cp app:/evidence/. "$OUT"
rm -f "$OUT/state.json.tmp"
echo "exported to $OUT:"; ls "$OUT"
echo "secrets check (expect no matches):"; grep -rIlE "Bearer |hooks\.slack\.com" "$OUT" || echo "  none found"
