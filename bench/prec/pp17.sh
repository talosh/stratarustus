#!/bin/bash
# PP-17: per-layer error curves with RW's routes forced (no flip cascade). Q6 int8 / x2f vs Q6 exact (activation error
# per layer) next to Q6 exact vs RW (weight error per layer, none-rw-taps). Teacher-forced src-2k, prec12.
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
P=/mnt/StorageMedia/agent/pp-weights; R=bench/runs/pp17; mkdir -p $R; BIN=target/prec12/release/strata-wm
f=/mnt/StorageMedia/agent/stratarustus-ctx/src-2k.tokens
echo "binary: $(sha256sum $BIN)" > $R/config.txt
for arm in int8 x2f; do
  case $arm in int8) env=();; x2f) env=(WM_ACT=x2f);; esac
  mkdir -p $P/tf/$arm-rw-taps
  env WM_Q8_PLANES=1 WM_MAX_CTX=2560 "${env[@]}" WM_ROUTE_REPLAY=$P/rw-q8-cpu/src-2k/routing.txt flock $GPU_LOCK $BIN ref-forward $P/tf/$arm-rw-taps --gpus 0,1 --tp --tokens-file $f --logits-from 1791 $MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf > $P/tf/$arm-rw-taps.log 2>&1
  echo "$arm-rw-taps: ${env[*]} | $(grep 'route replay' $P/tf/$arm-rw-taps.log)" >> $R/arms.txt
done
touch $R/GPU_DONE
PY=upstream/.venv/bin/python
for arm in int8 x2f; do echo "== Q6 $arm vs Q6 exact, RW routes forced"; $PY bench/prec/tapcurve.py $P/tf/none-rw-taps $P/tf/$arm-rw-taps; done > $R/tapcurve.txt
echo "== Q6 exact vs RW, RW routes forced" >> $R/tapcurve.txt; cat bench/runs/pp14/tapcurve-rw-replay.txt >> $R/tapcurve.txt
touch $R/DONE
