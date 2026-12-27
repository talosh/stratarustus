#!/bin/bash
# NemoChonk behind the API server, for tests: api.sh start [CONTEXT] | stop. 127.0.0.1:${PORT:-8099}, no key, own memory files; production must be off.
# By default cards 1 and 2 of the RTX 6000 machine, held to 16 GB each; CARDS=0,1 MIB= elsewhere (MIB empty: the whole card). ENGINE_BIN=, API_BIN=: other builds.
N=${NEMO_HOME:-/nvme/strata-nemochonk}; HERE=$(cd "$(dirname "$0")/../.." && pwd); P=$N/scratch/api.pid; PORT=${PORT:-8099}
case $1 in
start)
  mkdir -p $N/scratch/apihome $N/scratch/seamless $N/config; cp -n $N/runs/uses-frozen.f32 $N/scratch/uses-api.f32
  python3 - "$N" "${2:-147456}" "$PORT" "${CARDS:-1,2}" "${MIB-16384}" > $N/config/nemo.json <<'PY'
import glob, json, sys
n, ctx, port, cards, mib = sys.argv[1:]; m = n + "/models/unsloth-q8kxl"
env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": cards, "WM_NVLINK": "0", "WM_NEMO_USES": n + "/scratch/uses-api.f32"}
if mib: env["WM_NEMO_CARD_MIB"] = mib
if glob.glob("/dev/shm/nemo-q8kxl.experts"): env["WM_NEMO_KEEP"] = "/dev/shm/nemo-q8kxl.experts"
import os
print(json.dumps({"exe": os.environ.get("ENGINE_BIN") or n + "/target/release/strata-wm", "args": ["--no-embed", "--max-context", ctx] + sorted(glob.glob(m + "/NemoChonk*.gguf")) + glob.glob(m + "/mtp-*.gguf"), "cwd": n, "tokenizer": n + "/models/tokenizer-serve",
                  "model_name": "nemochonk", "arch": "nemochonk", "log": n + "/logs/nemo-api.log", "port": int(port), "gpu": [0, 1], "open_browser": False, "env": env}, indent=1))
PY
  export STRATA_SEAMLESS_PROMPT_FILE=${STRATA_SEAMLESS_PROMPT_FILE:-$HERE/tools/seamless/server/seamless_memory_v2.md} HOME=$N/scratch/apihome STRATA_SEAMLESS_DIR=$N/scratch/seamless
  setsid ${API_BIN:-$N/target-api/release/strata-api} --config $N/config/nemo.json > $N/logs/api.out 2>&1 & echo $! > $P
  for i in $(seq 150); do kill -0 $(cat $P) 2>/dev/null || { tail -5 $N/logs/api.out; exit 1; }
    curl -s -m 2 127.0.0.1:$PORT/health | grep -qE '"status": ?"ok"' && { echo "ready after $i s: http://127.0.0.1:$PORT"; exit 0; }; sleep 1; done
  echo "not ready"; tail -5 $N/logs/api.out; exit 1;;
stop) kill $(cat $P); for i in $(seq 40); do kill -0 $(cat $P) 2>/dev/null || exit 0; sleep 0.5; done; echo "still running: $(cat $P)"; exit 1;;
*) sed -n 2,3p "$0"; exit 1;;
esac
