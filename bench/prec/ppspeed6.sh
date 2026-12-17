#!/bin/bash
# Section 6 speed: int8 (default) / x2f (incumbent, PP-11 DP2A dispatch) / split (PP-15: WM_ACT=x2f WM_ACT_PREFILL=x2),
# one binary (prec11), rotations int8 x2f split split x2f int8; MTP + greedy, 400 new tokens.
# 8K + 32K: 2 rotations; 96K: 1 rotation; 112K prompt at 128K capacity (the 128K profile's auto residency) + 400-token
# continuation: 1 rotation. Clocks / temperatures logged before and after each block.
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
export MD GPU_LOCK BIN=${BIN:-target/prec11/release/strata-wm}
R=bench/runs/ppspeed6; mkdir -p $R; FX=/mnt/StorageMedia/agent/stratarustus-ctx
{ echo "binary: $(sha256sum $BIN)"; echo "commit: $(git rev-parse HEAD) + uncommitted"; } > $R/config.txt
smi() { nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active --format=csv,noheader | sed "s/^/$1 /" >> $R/clocks.txt; }
rot() { d=$1; n=$2; shift 2
  for i in $(seq $n); do for arm in int8 x2f split split x2f int8; do
    case $arm in int8) env=(WM_BINARY_TAG=int8);; x2f) env=(WM_ACT=x2f);; split) env=(WM_ACT=x2f WM_ACT_PREFILL=x2);; esac
    smi "$d/$arm/start"; bench/ctx/sweep.sh $R/$d/$arm 400 mtp,greedy "$@" -- "${env[@]}"; smi "$d/$arm/end"
  done; done; }
rot short 2 $FX/src-8k.tokens $FX/src-32k.tokens
rot 96k 1 $FX/src-96k.tokens
CAP_src_112k=131072 rot 128k 1 $FX/src-112k.tokens
touch $R/GPU_DONE; echo done > $R/DONE
