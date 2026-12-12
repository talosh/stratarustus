#!/bin/bash
# The A2 API smoke, both halves: the server + engine (tools/serve.sh run, under the GPU lock) for the API checks, then
# `strata-wm generate` alone (under the GPU lock) for the greedy check.  Results: <out>/smoke.json, greedy_*.json.
#   STRATA_WM_SERVE_DIR=<serve dir> bench/serve/api_smoke.sh [<out dir>]
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
D=${STRATA_WM_SERVE_DIR:?set STRATA_WM_SERVE_DIR (see tools/serve.sh)}
EXE=${STRATA_WM_EXE:-$REPO/target/release/strata-wm}   # RC2: STRATA_WM_EXE selects another binary
. "$D/serve.env"
OUT=${1:-$D/runs/smoke-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"
WM_SERVE_TRACE=ids "$REPO/tools/serve.sh" run python3 "$REPO/bench/serve/api_smoke.py" --engine-log "$D/logs/engine.log" --out "$OUT"
flock -n "$GPU_LOCK" bash -euo pipefail -c '
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    ctl=$(llama-ctl status)
    if [[ -n "$apps" ]] || ! grep -Eq "^selected:[[:space:]]+off\b" <<< "$ctl"; then
        echo "GPU busy or production on" >&2
        exit 1
    fi
    exec python3 "$@"
' bash "$REPO/bench/serve/api_smoke.py" --greedy-generate "$OUT" -- \
    "$EXE" "$MODEL_DIR/trunk40-UD-Q6_K_XL.gguf" "$MODEL_DIR/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
echo "API smoke and greedy API == generate passed; $OUT"
