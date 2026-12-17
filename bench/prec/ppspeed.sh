#!/bin/bash
# Speed A/B, ABBA x N: arm A = $BIN default (int8), arm B = $BIN with the env given; src-8k / src-32k, MTP + greedy, 400 new.
# usage: ppspeed.sh <run dir> <N> ENV=val ...     (BIN defaults to target/prec2/release/strata-wm)
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
export MD GPU_LOCK BIN=${BIN:-target/prec2/release/strata-wm}
R=$1; N=$2; shift 2
FX=/mnt/StorageMedia/agent/stratarustus-ctx
for i in $(seq "$N"); do
  for arm in A B B A; do
    if [ $arm = A ]; then bench/ctx/sweep.sh $R/int8 400 mtp,greedy $FX/src-8k.tokens $FX/src-32k.tokens -- WM_BINARY_TAG=int8
    else bench/ctx/sweep.sh $R/test 400 mtp,greedy $FX/src-8k.tokens $FX/src-32k.tokens -- "$@"; fi
  done
done
echo done > $R/DONE
