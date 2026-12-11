#!/bin/bash
# stratarustus production server: run.sh <96k|128k|144k|252k>
# Qwen4-35B-A3B UD-Q6_K_XL on both GPUs; OpenAI API (upstream serve/server.py) in front of `strata-wm --serve`.
set -euo pipefail
P=${STRATA_PROD:-/nvme/stratarustus-prod}
case "${1:-}" in
    96k)  CTX=98304 ;;
    128k) CTX=131072 ;;
    144k) CTX=147456 ;;
    252k) CTX=258048 ;;
    *) echo "usage: run.sh <96k|128k|144k|252k>" >&2; exit 2 ;;
esac
PORT=${PORT:-8080}
STRATA_API_KEY=${STRATA_API_KEY:-${CODER_API_KEY:-}}
[ -n "$STRATA_API_KEY" ] || { echo "run.sh: no API key (STRATA_API_KEY or CODER_API_KEY)" >&2; exit 2; }
export STRATA_API_KEY
CFG=$P/config/q6-$1.json
D=${STRATA_DATA:-/nvme/stratarustus-data}
M=$D/models/qwen4-35b-a3b
EMBED=${STRATA_EMBED_MODEL:-/home/agent/ext/embed-models/bge-small-en-v1.5-q8_0.gguf}
cat > "$CFG" <<J
{
 "exe": "$P/bin/strata-wm",
 "args": ["--max-context", "$CTX",
          "--embed-model", "$EMBED",
          "$M/trunk40-UD-Q6_K_XL.gguf", "$M/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"],
 "cwd": "$P",
 "tokenizer": "$P/pack/tokenizer",
 "model_name": "qwen4-35b-a3b-ud-q6_k_xl",
 "arch": "qwen4exp_q4_lite",
 "log": "$P/logs/engine.log",
 "port": $PORT,
 "drafting": "off",
 "effort": "high",
 "thinking": "on",
 "gpu": [0, 1],
 "open_browser": false,
 "env": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "WM_Q8_PLANES": "1", "WM_GRAPH": "1"}
}
J
export HOME=$P/home XDG_CONFIG_HOME=$P/home/.config STRATA_KEEP_LEFTOVERS=1 STRATA_OOMD_ROOM=0 \
       PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64
cd $P/terminal
# one GPU owner at a time (the dev tools take the same lock)
exec flock --nonblock --no-fork "$D/gpu.lock" \
    $P/venv/bin/python serve/server.py --engine strata --config "$CFG" --host 127.0.0.1 --port "$PORT"
