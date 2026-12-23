#!/bin/bash
# PP-17b: Q6 exact with RB's (BF16 CPU reference) routes forced, taps on: the Q6-vs-BF16 per-layer curve.
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
P=/mnt/StorageMedia/agent/pp-weights; R=bench/runs/pp17; BIN=target/prec12/release/strata-wm
f=/mnt/StorageMedia/agent/stratarustus-ctx/src-2k.tokens
until [ -f $R/GPU_DONE ]; do sleep 15; done
mkdir -p $P/tf/none-rb-taps
env WM_Q8_PLANES=1 WM_MAX_CTX=2560 WM_ACT=f32 WM_KV=f32 WM_QSA_COMP=f32 WM_ROUTE_REPLAY=$P/rb-bf16-cpu/src-2k/routing.txt flock $GPU_LOCK $BIN ref-forward $P/tf/none-rb-taps --gpus 0,1 --tp --tokens-file $f --logits-from 1791 $MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf > $P/tf/none-rb-taps.log 2>&1
echo "none-rb-taps: exact | $(grep 'route replay' $P/tf/none-rb-taps.log)" >> $R/arms.txt
touch $R/GPU_DONE_B
upstream/.venv/bin/python bench/prec/tapcurve.py $P/rb-bf16-cpu/src-2k $P/tf/none-rb-taps > $R/tapcurve-rb.txt
touch $R/DONE_B
