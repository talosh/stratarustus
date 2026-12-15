#!/bin/bash
# PP-16: zero-byte Q6_K refit of the dominant routed down (L22 e140, massive-activation channel 137) against the BF16
# original, calibration-weighted (held-out json / prose windows). Patches from `strata-wm q6-refit` (WM_Q6_PATCH):
# hot = only the sub-block holding channel 137 (2048 rows), hot2x = the same with the other 15 weights' error capped
# at 2x the original, all = every sub-block of the expert. Teacher-forced src-2k, exact arithmetic (as PP-14).
# Control: none12 (this binary, no patch) must equal PP-14's none (prec10) bytewise.
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
B=${BIN:-target/prec12/release/strata-wm}; P=/mnt/StorageMedia/agent/pp-weights; R=bench/runs/pp16; mkdir -p $R
W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
f=/mnt/StorageMedia/agent/stratarustus-ctx/src-2k.tokens; n=$(awk -F, '{print NF}' $f)
{ echo "binary: $(sha256sum $B)"; for p in $P/refit-l22e140-*.patch; do echo "$(basename $p): $(sha256sum < $p | cut -c1-16)"; done; } > $R/config.txt
for spec in "none12 -" "refit-hot $P/refit-l22e140-hot.patch" "refit-hot2x $P/refit-l22e140-hot2x.patch" "refit-all $P/refit-l22e140-all.patch"; do
  set -- $spec; a=$1; pt=$2; [ -s $P/tf/$a/logits.bin ] && continue; mkdir -p $P/tf/$a
  e=(); [ "$pt" != - ] && e=(WM_Q6_PATCH=$pt)
  env WM_Q8_PLANES=1 WM_MAX_CTX=$((n + 512)) WM_ACT=f32 WM_KV=f32 WM_QSA_COMP=f32 "${e[@]}" flock $GPU_LOCK $B ref-forward $P/tf/$a --gpus 0,1 --tp --no-taps --tokens-file $f --logits-from $((n - 257)) $W > $P/tf/$a.log 2>&1 || { echo "FAIL $a"; tail -3 $P/tf/$a.log; }
  echo "$a: ${e[*]} | $(grep 'Q6 patch' $P/tf/$a.log)" >> $R/arms.txt
done
cmp -s $P/tf/none/logits.bin $P/tf/none12/logits.bin && echo "none12 == none (prec10): byte-identical" > $R/controls.txt || echo "none12 != none" > $R/controls.txt
echo done > $R/DONE
