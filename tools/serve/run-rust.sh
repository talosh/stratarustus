#!/bin/bash
# stratarustus production server with the Rust front end: run-rust.sh <96k|128k|144k|252k>
#
# The same as bin/run.sh in the production tree, except the last line: `strata-api` (crates/strata-api) in front of `strata-wm --serve`
# instead of the Python serve/server.py. Same config file contents (the vision section is read by strata-api), same seamless directory
# (records.json / journal.jsonl are the same formats), same GPU lock, same port. To go back: llama-ctl runs bin/run.sh again.
#
# Install (owner's decision, a service change): copy to $P/bin/run-rust.sh, copy the release strata-api to $P/bin/strata-api, then
# either point the llama-ctl profile at run-rust.sh or run it by hand with production stopped. docs/RUST_SERVER.md has the cutover steps.
set -euo pipefail
P=${STRATA_PROD:-/nvme/stratarustus-prod}
case "${1:-}" in
    96k)  CTX=98304 ;;
    128k) CTX=131072 ;;
    144k) CTX=147456 ;;
    252k) CTX=258048 ;;
    *) echo "usage: run-rust.sh <96k|128k|144k|252k>" >&2; exit 2 ;;
esac
PORT=${PORT:-8080}
unset CODER_API_KEY
_key=${STRATA_API_KEY:-}
if [ -n "${_key//[[:space:]]/}" ]; then
    export STRATA_API_KEY
    echo "run-rust.sh: API key required (STRATA_API_KEY)" >&2
else
    unset STRATA_API_KEY      # unset = keyless (loopback only); an empty value is refused by strata-api
    echo "run-rust.sh: keyless (loopback only)" >&2
fi
D=${STRATA_DATA:-/nvme/stratarustus-data}
M=$D/models/qwen4-35b-a3b
MODEL=${STRATA_MODEL:-$(cat /etc/agentctl/llama-model 2>/dev/null || true)}
MODEL=${MODEL:-q6}
case "$MODEL" in
    q6)         TRUNK=$M/trunk40-UD-Q6_K_XL.gguf; NAME=qwen4-35b-a3b-ud-q6_k_xl ;;
    huihui)     TRUNK=$D/models/huihui-qwen4-35b-a3b/trunk40-Huihui-abliterated-UD-Q6_K_XL.gguf
                NAME=qwen4-35b-a3b-huihui-abliterated-ud-q6_k_xl ;;
    atomicchat) TRUNK=$D/models/atomicchat-qwen4-35b-a3b/trunk40-AtomicChat-Uncensored-v6-repair-Q6_K.gguf
                NAME=qwen4-35b-a3b-atomicchat-uncensored-v6-repair-q6_k ;;
    *) echo "run-rust.sh: unknown model '$MODEL' (q6|huihui|atomicchat)" >&2; exit 2 ;;
esac
[ -r "$TRUNK" ] || { echo "run-rust.sh: no trunk file $TRUNK" >&2; exit 2; }
echo "run-rust.sh: model $MODEL ($NAME), context $CTX" >&2
EMBED=${STRATA_EMBED_MODEL:-/home/agent/ext/embed-models/bge-small-en-v1.5-q8_0.gguf}
VISION_EXE=${STRATA_VISION_EXE:-/nvme/strata-vision/build/bin/strata-vision}
VISION_DEV=${STRATA_VISION_DEV:-1}
# the vision section of a run config (strata-api reads only this section): the reader starts with the server and stays up
VCFG=${STRATA_VISION_CFG:-$P/config/rust-$MODEL-$1.json}
cat > "$VCFG" <<J
{"vision": {"exe": "$VISION_EXE", "mmproj": "$M/vision/mmproj-BF16.gguf", "model": "$TRUNK",
            "gpu": true, "cuda_device": $VISION_DEV, "max_tokens": 1024}}
J
export HOME=$P/home XDG_CONFIG_HOME=$P/home/.config STRATA_KEEP_LEFTOVERS=1 STRATA_OOMD_ROOM=0 \
       LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64 \
       CUDA_DEVICE_ORDER=PCI_BUS_ID WM_Q8_PLANES=1 WM_GRAPH=1 WM_SPEC_LENIENT=0
if [ "$1" = 144k ]; then
    export STRATA_SEAMLESS_START=${STRATA_SEAMLESS_START:-65536} STRATA_SEAMLESS_RETAIN=${STRATA_SEAMLESS_RETAIN:-12288}
fi
export STRATA_API_TOKENIZER=$P/pack/tokenizer
export STRATA_SEAMLESS_DIR=${STRATA_SEAMLESS_DIR:-$P/home/seamless}      # the Python server's default: the records carry over
export STRATA_API_VISION=$VCFG
export STRATA_API_ENGINE_LOG=${STRATA_API_ENGINE_LOG:-$P/logs/engine.log}  # the engine's own lines, where the Python server's config "log" puts them
export STRATA_API_PYTHON=${STRATA_API_PYTHON:-$P/venv/bin/python}        # Pillow: WebP / TIFF / AVIF and turned JPEGs
mkdir -p "$STRATA_SEAMLESS_DIR" "$P/logs"
cd "$P"
# the engine's arguments are the ones the Python server gives it (config "args" + what it adds): see docs/RUST_SERVER.md
exec flock --nonblock --no-fork "$D/gpu.lock" \
    "${STRATA_API_BIN:-$P/bin/strata-api}" "127.0.0.1:$PORT" "$NAME" -- \
    "$P/bin/strata-wm" --serve --max-context "$CTX" --embed-model "$EMBED" "$TRUNK" "$M/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf" \
    --vram-reserve-mib 700 --layer-split auto
