#!/bin/bash
# NemoChonk Nano 95B-A7B UD-Q8_K_XL on the two RTX 6000s with NVLink, 192K context. Started by the production run.sh (which finds the cards and sets G0, G1, PORT, D and the key) when
# the model is `nemo`. Installed as /nvme/stratarustus-prod/nemo/run-nemo.sh; the compaction settings are those in service on the RTX 5000 machine (run-nemo.sh beside this file explains them).
set -euo pipefail
P=/nvme/stratarustus-prod/nemo; M=$D/models/nemochonk; CFG=$P/nemo-192k.json
EMBED=${STRATA_EMBED_MODEL:-/home/agent/ext/embed-models/bge-small-en-v1.5-q8_0.gguf}
cat > "$CFG" <<J
{
 "exe": "$P/bin/strata-wm",
 "args": ["--max-context", "196608", "--embed-model", "$EMBED", "--embed-backend", "cpu",
          "$M/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf", "$M/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf",
          "$M/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"],
 "cwd": "$P",
 "tokenizer": "$M/tokenizer-serve",
 "model_name": "mistral_nemo",
 "display_name": "Mistral Nemo",
 "arch": "nemochonk",
 "log": "$P/logs/engine.log",
 "port": $PORT,
 "effort": "high",
 "gpu": [$G0, $G1],
 "open_browser": false,
 "vision": {"exe": "$P/bin/nemo-vision", "mmproj": "$M/vision/mmproj-BF16.gguf", "model": "$M/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf", "gpu": true, "cuda_device": 0, "max_tokens": 1024},
 "env": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "WM_NVLINK": "1", "WM_NEMO_USES": "$P/uses.f32", "WM_NEMO_KEEP": "/dev/shm/nemo-q8kxl.experts", "STRATA_SEAMLESS": "opt-in"}
}
J
export STRATA_SEAMLESS_PREWARM=1 STRATA_SEAMLESS_DROP_RATIO=2 STRATA_SEAMLESS_ORPHAN_S=60 STRATA_SEAMLESS_RETAIN=12288
export STRATA_SEAMLESS_START=126976 STRATA_SEAMLESS_URGENT=167936 STRATA_SEAMLESS_HOLD=0.91 STRATA_SEAMLESS_FINISH=1
export STRATA_SEAMLESS_PACE=1 STRATA_SEAMLESS_PACE_MIN=0.65 STRATA_SEAMLESS_PACE_MAX=0.75 STRATA_SEAMLESS_PACE_PHASES=1 STRATA_SEAMLESS_GEN_TPS=110 STRATA_SEAMLESS_PF_TPS=2600
export STRATA_SEAMLESS_MEMORY=8192 STRATA_SEAMLESS_PROMPT_FILE=$P/prompts/seamless_memory_v2.md STRATA_SEAMLESS_EDIT=1 STRATA_SEAMLESS_LIVE=0 STRATA_SEAMLESS_LEAVE_OUT=memory STRATA_SEAMLESS_NOTICES="[Event,[Scheduled message,[Continuous operation" STRATA_SEAMLESS_MASK=1500 STRATA_SEAMLESS_MASK_KEEP=3 STRATA_SEAMLESS_PIN=1 STRATA_SEAMLESS_CURATE_EVERY=0 STRATA_SEAMLESS_LESSONS=80
export WM_BG_WIN_ROWS=0 WM_BG_CHUNK=16384
export HOME=$P/home XDG_CONFIG_HOME=$P/home/.config LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64 STRATA_KEEP_LEFTOVERS=1 STRATA_OOMD_ROOM=0 STRATA_API_PYTHON=/nvme/stratarustus-prod/venv/bin/python
cd /nvme/stratarustus-prod/terminal
exec flock --nonblock --no-fork "$D/gpu.lock" "$P/bin/strata-api" --config "$CFG" --host 127.0.0.1 --port "$PORT"
