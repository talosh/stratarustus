#!/bin/bash
# PP-18: MTP acceptance and decode speed of split (WM_ACT=x2f WM_ACT_PREFILL=x2) vs x2f (and int8) over many prompts.
# Pass 1 int8 x2f split, pass 2 split x2f; MTP only, 400 new tokens; one binary (prec11, as ppspeed6).
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
export MD GPU_LOCK BIN=${BIN:-target/prec11/release/strata-wm}
R=bench/runs/pp18; mkdir -p $R; C=/mnt/StorageMedia/agent/stratarustus-ctx
FX=($C/wl/{chat,code,entropy,json,math,prose,tool,longdoc}.tokens bench/ctx/mix-{8k,16k,32k,64k}.tokens $C/src-{16k,48k,80k,96k}.tokens)
{ echo "binary: $(sha256sum $BIN)"; echo "commit: $(git rev-parse HEAD)"; printf 'fixture: %s\n' "${FX[@]}"; } > $R/config.txt
run() { case $1 in int8) env=(WM_BINARY_TAG=int8);; x2f) env=(WM_ACT=x2f);; split) env=(WM_ACT=x2f WM_ACT_PREFILL=x2);; esac
  bench/ctx/sweep.sh $R/p$2/$1 400 mtp "${FX[@]}" -- "${env[@]}"; }
for a in int8 x2f split; do run $a 1; done
for a in split x2f; do run $a 2; done
touch $R/GPU_DONE; echo done > $R/DONE
