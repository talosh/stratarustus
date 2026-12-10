#!/bin/bash
# The A2 API smoke, both halves: the server + engine (tools/serve.sh run, under the GPU lock) for the API checks, then
# `strata-wm generate` alone (under the GPU lock) for the greedy check.  Results: <out>/smoke.json, greedy_*.json.
#   STRATA_WM_SERVE_DIR=<serve dir> bench/serve/api_smoke.sh [<out dir>]
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
D=${STRATA_WM_SERVE_DIR:?set STRATA_WM_SERVE_DIR (see tools/serve.sh)}
EXE=$REPO/target/release/strata-wm
. "$D/serve.env"
OUT=${1:-$D/runs/smoke-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"
WM_SERVE_TRACE=ids "$REPO/tools/serve.sh" run python3 "$REPO/bench/serve/api_smoke.py" --engine-log "$D/logs/engine.log" --out "$OUT"
rc1=$?
flock -w 900 "$GPU_LOCK" python3 "$REPO/bench/serve/api_smoke.py" --greedy-generate "$OUT" -- \
    "$EXE" "$MODEL_DIR/trunk40-UD-Q6_K_XL.gguf" "$MODEL_DIR/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
rc2=$?
echo "api smoke: $([ $rc1 = 0 ] && echo pass || echo FAIL); greedy API == generate: $([ $rc2 = 0 ] && echo pass || echo FAIL); $OUT"
[ $rc1 = 0 ] && [ $rc2 = 0 ]
