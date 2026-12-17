#!/bin/bash
# Speed A/B/C: int8 (default) / x2f / x2, rotations int8 x2f x2 x2 x2f int8, N times; MTP + greedy, 400 new, on the
# fixtures given (default src-8k, src-32k). usage: ppspeed3.sh <run dir> <N> [fixture...]   (BIN = the binary)
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
export MD GPU_LOCK BIN=${BIN:?set BIN}
R=$1; N=$2; shift 2
FX=/mnt/StorageMedia/agent/stratarustus-ctx
fx=("$@"); [ ${#fx[@]} -gt 0 ] || fx=($FX/src-8k.tokens $FX/src-32k.tokens)
for i in $(seq "$N"); do
  for arm in int8 x2f x2 x2 x2f int8; do
    case $arm in int8) env=(WM_BINARY_TAG=int8);; *) env=(WM_ACT=$arm);; esac
    bench/ctx/sweep.sh $R/$arm 400 mtp,greedy "${fx[@]}" -- "${env[@]}"
  done
done
echo done > $R/DONE
