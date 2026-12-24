#!/bin/bash
# A private copy of the server beside nothing else (both cards must be free): stage.sh <command ...>
# Runs <command> with $URL and $KEY set, against this worktree's engine and server on :8097 with production's settings and an empty seamless directory.
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); P=${STRATA_PROD:-/home/agent/stratarustus-q6-rc2}; W=${STAGE_DIR:-$R/bench/runs/rtx5000/raw/stage}
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 500 ] || { echo "a card is in use"; exit 1; }
mkdir -p "$W/seamless" "$W/home"; export KEY=$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n') URL=http://127.0.0.1:8097
python3 - "$P/serve/strata-rc2-144k.json" "$W" "${ENGINE:-$R/target/release/strata-wm}" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); w = sys.argv[2]
a = c["args"]; i = a.index("--embed-port"); c["args"] = a[:i] + a[i + 2:]
c.update(exe=sys.argv[3], cwd=w, log=w + "/engine.log", port=8097); c.pop("_note", None); c["env"].pop("STRATA_EMBED_CONFIG", None)
json.dump(c, open(w + "/config.json", "w"), indent=1)
PY
cd "$P/terminal"
env HOME="$W/home" STRATA_API_KEY="$KEY" STRATA_SEAMLESS_DIR="$W/seamless" STRATA_KEEP_LEFTOVERS=1 STRATA_OOMD_ROOM=0 CUDA_DEVICE_ORDER=PCI_BUS_ID \
    STRATA_SEAMLESS_PREWARM=1 STRATA_SEAMLESS_PACE=1 STRATA_SEAMLESS_PACE_MIN=0.25 "${API:-$R/crates/strata-api/target/release/strata-api}" --config "$W/config.json" --port 8097 > "$W/server.log" 2>&1 & S=$!
trap 'kill $S 2>/dev/null; wait $S 2>/dev/null || true' EXIT
for i in $(seq 1 120); do curl -s -m 3 $URL/health | grep -q '"loaded":true' && break; kill -0 $S 2>/dev/null || { echo "server ended"; tail -5 "$W/server.log"; exit 1; }; sleep 1; done
cd "$R"; "$@"
