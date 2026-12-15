#!/bin/bash
# PP-14c: the weight effect without the flip cascade. Every arm replays RW's routes (CPU UD-Q8_K_XL, routing.txt v2),
# so KL vs RW measures weights + arithmetic only. Arms (teacher-forced src-2k, prec12): none, Q8 down donor sets
# (top80, top256, layer22, top1280, rand1280), the PP-16 refit patches, and x2f / int8 activations.
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
B=${BIN:-target/prec12/release/strata-wm}; P=/mnt/StorageMedia/agent/pp-weights; S=$P/sets; R=bench/runs/pp14
Q8=/mnt/ssd_cache/Strata-data-0229/models/qwen4-35b-a3b/trunk40-UD-Q8_K_XL.gguf
W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
f=/mnt/StorageMedia/agent/stratarustus-ctx/src-2k.tokens; n=$(awk -F, '{print NF}' $f)
RP=$P/rw-q8-cpu/src-2k/routing.txt; EX="WM_ACT=f32 WM_KV=f32 WM_QSA_COMP=f32"
for spec in "none-rw|$EX" "x2f-rw|WM_ACT=x2f" "int8-rw|" \
  "q8-top80-rw|$EX WM_DOWN_DONOR=$Q8 WM_DOWN_DONOR_SET=$S/top80.set" "q8-top256-rw|$EX WM_DOWN_DONOR=$Q8 WM_DOWN_DONOR_SET=$S/top256.set" \
  "q8-layer22-rw|$EX WM_DOWN_DONOR=$Q8 WM_DOWN_DONOR_SET=$S/layer22.set" "q8-top1280-rw|$EX WM_DOWN_DONOR=$Q8 WM_DOWN_DONOR_SET=$S/top1280.set" \
  "q8-rand1280-rw|$EX WM_DOWN_DONOR=$Q8 WM_DOWN_DONOR_SET=$S/rand1280.set" \
  "refit-hot-rw|$EX WM_Q6_PATCH=$P/refit-l22e140-hot.patch" "refit-hot2x-rw|$EX WM_Q6_PATCH=$P/refit-l22e140-hot2x.patch" "refit-all-rw|$EX WM_Q6_PATCH=$P/refit-l22e140-all.patch"; do
  a=${spec%%|*}; e=${spec#*|}; [ -s $P/tf/$a/logits.bin ] && continue; mkdir -p $P/tf/$a
  env WM_Q8_PLANES=1 WM_MAX_CTX=$((n + 512)) $e WM_ROUTE_REPLAY=$RP flock $GPU_LOCK $B ref-forward $P/tf/$a --gpus 0,1 --tp --no-taps --tokens-file $f --logits-from $((n - 257)) $W > $P/tf/$a.log 2>&1 || { echo "FAIL $a"; tail -3 $P/tf/$a.log; }
  echo "$a: $e | $(grep 'route replay:' $P/tf/$a.log | tail -1)" >> $R/arms-rw.txt
done
echo done > $R/DONE_C
