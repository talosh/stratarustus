#!/bin/sh
# NemoChonk Nano 95B-A7B UD-Q8_K_XL on both RTX 5000s (llama-ctl profile nemo, unit strata-nemo.service): strata-api + strata-wm on $1 (default 8080), embeddings :8095.
# The API key is read from /etc/agentctl/bonsai.env, as run-rc2.sh does.
set -eu
P=/home/agent/stratarustus-nemo; V=$P/terminal/serve
# DROP_RATIO=10: an old thought with more than ten times its length behind it stays until a compaction; dropping it had the newest tool results
# read again after each reply (15K-40K tokens, 18-58 s; 2026-12-26)
# ORPHAN_S=60: the job of a conversation left alone makes room for another one's after a minute (300 s: an old conversation held it for ten)
export STRATA_SEAMLESS_PREWARM=1 STRATA_SEAMLESS_DROP_RATIO=10 STRATA_SEAMLESS_ORPHAN_S=60 STRATA_SEAMLESS_PACE=1 STRATA_SEAMLESS_PACE_MIN=0.25 STRATA_SEAMLESS_START=65536 STRATA_SEAMLESS_RETAIN=12288
export STRATA_SEAMLESS_PROMPT_FILE=$V/seamless_memory_v2.md STRATA_SEAMLESS_MASK=1500 STRATA_SEAMLESS_MASK_KEEP=3 STRATA_SEAMLESS_PIN=1 STRATA_SEAMLESS_CURATE_EVERY=5
key=$(awk -F= '$1=="CODER_API_KEY"{print $2; exit}' /etc/agentctl/bonsai.env)
[ -n "$key" ] || { echo "run-nemo: no CODER_API_KEY in /etc/agentctl/bonsai.env" >&2; exit 1; }
export STRATA_API_KEY="$key" HOME="$P/serve/home" XDG_CONFIG_HOME="$P/serve/home/.config" CUDA_DEVICE_ORDER=PCI_BUS_ID
export STRATA_API_PYTHON=/home/agent/strata-0229/terminal/.venv/bin/python
cd "$P/terminal"
exec "$P/bin/strata-api" --config "$P/serve/nemo-144k.json" --port "${1:-8080}"
