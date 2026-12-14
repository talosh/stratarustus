#!/bin/bash
# PP-14b: isolate the dominant expert (L22 e140, massive-activation channel 137) and a random single-expert control;
# the same with the BF16 original as donor (top1, whole layer 22), to separate Q8's own error from Q6's.
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
B=${BIN:-target/prec10/release/strata-wm}; P=/mnt/StorageMedia/agent/pp-weights; S=$P/sets; R=bench/runs/pp14
Q8=/mnt/ssd_cache/Strata-data-0229/models/qwen4-35b-a3b/trunk40-UD-Q8_K_XL.gguf
BF=/mnt/StorageMedia/agent/models/Qwen4-35B-A3B-bf16-gguf/trunk40-BF16.gguf
W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
f=/mnt/StorageMedia/agent/stratarustus-ctx/src-2k.tokens; n=$(awk -F, '{print NF}' $f)
for spec in "q8 top1 $Q8" "q8 rand1 $Q8" "bf top1 $BF" "bf layer22 $BF" "bf rand1 $BF"; do set -- $spec; s=$2; dn=$3; a=$1-$s; [ -s $P/tf/$a/logits.bin ] && continue; mkdir -p $P/tf/$a
  env WM_Q8_PLANES=1 WM_MAX_CTX=$((n + 512)) WM_ACT=f32 WM_KV=f32 WM_QSA_COMP=f32 WM_DOWN_DONOR=$dn WM_DOWN_DONOR_SET=$S/$s.set flock $GPU_LOCK $B ref-forward $P/tf/$a --gpus 0,1 --tp --no-taps --tokens-file $f --logits-from $((n - 257)) $W > $P/tf/$a.log 2>&1 || { echo "FAIL $a"; tail -3 $P/tf/$a.log; }
  echo "$a: donor $(basename $dn) set $(cat $S/$s.set | tr '\n' ' ' | cut -c1-60)" >> $R/arms.txt
done
echo done > $R/DONE_B
