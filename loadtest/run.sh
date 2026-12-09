#!/bin/bash
set -e
export MSYS_NO_PATHCONV=1
VIRTUAL_USERS="${1:-16}"
DURATION="${2:-20s}"
TARGET="${TARGET:-http://host.docker.internal:8000}"
PYTHON="${PYTHON:-python}"
SNAPSHOT="loadtest/metrics_before.txt"

[ -f loadtest/ids.json ] || "$PYTHON" loadtest/make_ids.py
"$PYTHON" loadtest/server_side_latency.py snapshot "$SNAPSHOT"
docker run --rm -v "$PWD/loadtest:/work" -e TARGET="$TARGET" -e VUS="$VIRTUAL_USERS" -e DURATION="$DURATION" \
    grafana/k6 run /work/k6.js 2>&1 | grep -E "http_reqs|http_req_duration|http_req_failed"
"$PYTHON" loadtest/server_side_latency.py report "$SNAPSHOT"
rm -f "$SNAPSHOT"
