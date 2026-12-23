#!/bin/bash
# The real Python server (production's serve/server.py, patched) on the CPU against upstream's mock engine, with the real Qwen4
# tokenizer and chat template. No GPU. Every GEN line the server sends is appended to $OUT/gens.log (token ids included): that is
# the corpus the Rust server's prepared ids are checked against (docs/RUST_SERVER.md, G1), and it is what
# bench/serve/server_overhead.py measures the Python server's own cost on.
#   mock_server.sh start OUT [PORT] [ENV=V ...]    | stop OUT
set -euo pipefail
P=${STRATA_PROD:-/nvme/stratarustus-prod}
case "${1:-}" in
start)
  OUT=$2; PORT=${3:-8099}; shift 3 || shift 2; mkdir -p "$OUT/data" "$OUT/seamless"
  python3 - "$OUT" "$PORT" "$P" <<'PY'
import json, sys
out, port, p = sys.argv[1], int(sys.argv[2]), sys.argv[3]
json.dump({"exe": f"{out}/engine", "arch": "qwen4exp_q4_lite", "tokenizer": f"{p}/pack/tokenizer",
           "model_name": "qwen4-35b-a3b-mock", "args": ["--model", f"{out}/model.strata", "--ple-gguf", f"{out}/ple.gguf", "--max-ctx", "147456"],
           "host": "127.0.0.1", "port": port, "open_browser": False,
           **json.loads(__import__("os").environ.get("MOCK_CONFIG") or "{}")}, open(f"{out}/run.json", "w"))
import os, shutil
if os.environ.get("MOCK_SCRIPT"):                                  # a JSON list of token-id lists, one per request in turn
    shutil.copy(os.environ["MOCK_SCRIPT"], f"{out}/script.json")
else:
    json.dump([[248046]], open(f"{out}/script.json", "w"))         # every reply: <|im_end|> at once
PY
  printf 'STRATA\0\1' > "$OUT/model.strata"; printf 'GGUF' > "$OUT/ple.gguf"
  # MOCK_ENGINE=<file.py>: another mock (bench/serve/mock_jobs_engine.py also speaks the background-job lines)
  printf '#!/bin/sh\nexec python3 %s "$@"\n' "${MOCK_ENGINE:-$P/terminal/tools/q4s_mock_engine.py}" > "$OUT/engine"; chmod +x "$OUT/engine"
  : > "$OUT/gens.log"
  cd "$P/terminal"
  env "$@" STRATA_SEAMLESS_DIR="$OUT/seamless" STRATA_DATA_DIR="$OUT/data" Q4S_MOCK_SCRIPT="$OUT/script.json" Q4S_MOCK_RECORD="$OUT/gens.log" Q4S_MOCK_END_IDS=248046,248044 \
      PYTHONPATH="$P/terminal" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME="$OUT/data" \
      nohup setsid "$P/venv/bin/python" - "$OUT" "$PORT" > "$OUT/server.log" 2>&1 <<'PY' &
import runpy, sys
out, port = sys.argv[1], sys.argv[2]
sys.path.insert(0, ".")
from strata_control import qwen4_family
qwen4_family.card_vram_mib = lambda *a, **k: None if False else 24000          # no card read here
sys.argv = ["serve/server.py", "--engine", "strata", "--config", f"{out}/run.json", "--host", "127.0.0.1", "--port", port, *([] if __import__("os").environ.get("STRATA_API_KEY") else ["--no-api-key"])]
runpy.run_path("serve/server.py", run_name="__main__")
PY
  echo $! > "$OUT/server.pid"
  for i in $(seq 1 60); do curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null && { echo "up on :$PORT"; exit 0; }; sleep 1; done
  echo "did not come up; see $OUT/server.log" >&2; tail -20 "$OUT/server.log" >&2; exit 1 ;;
stop)
  OUT=$2; [ -f "$OUT/server.pid" ] && pkill -P "$(cat "$OUT/server.pid")" 2>/dev/null; [ -f "$OUT/server.pid" ] && kill "$(cat "$OUT/server.pid")" 2>/dev/null; pkill -f "$OUT/run.json" 2>/dev/null; echo stopped ;;
*) echo "usage: $0 start OUT [PORT] [ENV=V ...] | stop OUT" >&2; exit 2 ;;
esac
