#!/bin/sh
# Prints the current public URL of the tunnel (it changes every time the tunnel container starts) and saves it.
set -eu
URL=""
for i in $(seq 1 30); do
  URL=$(docker compose -f compose.yaml ${EXTRA:-} --profile public logs tunnel 2>/dev/null | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | grep -v '^https://api\.' | tail -1 || true)
  [ -n "$URL" ] && break; sleep 2
done
[ -n "$URL" ] || { echo "no URL yet: is the tunnel running? (docker compose --profile public up -d)"; exit 1; }
mkdir -p evidence; echo "$URL" > evidence/public_url.txt
echo "$URL"; for e in health ready agent/status; do printf "%s -> " "$e"; curl -s -m 10 "$URL/$e"; echo; done
