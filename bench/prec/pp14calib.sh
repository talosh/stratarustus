#!/bin/bash
# PP-14 calibration: per (layer, expert, channel) E[w^2 a^2] of the routed down projection's inputs, exact arithmetic
# (f32 activations, f32 KV and QSA keys), teacher-forced eager decode over held-out windows (json-24k / prose-24k,
# no 8-gram overlap with the src evaluation fixtures). One WM_CALIB_MOE file per window.
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
B=${BIN:-target/prec10/release/strata-wm}; C=/mnt/StorageMedia/agent/pp-weights/calib
W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
R=bench/runs/pp14; mkdir -p $R
{ echo "binary: $(sha256sum $B)"; cat $C/SHA256SUMS; } > $R/calib-config.txt
for f in $C/*.tokens; do
  b=$(basename $f .tokens); [ -s $C/$b.calib ] && continue; n=$(awk -F, '{print NF}' $f)
  env WM_Q8_PLANES=1 WM_MAX_CTX=$((n + 512)) WM_ACT=f32 WM_KV=f32 WM_QSA_COMP=f32 WM_CALIB_MOE=$C/$b.calib flock $GPU_LOCK $B ref-forward $C/$b --gpus 0,1 --tp --no-taps --tokens-file $f --logits-from $((n - 1)) $W > $C/$b.log 2>&1 || { echo "FAIL $b"; tail -3 $C/$b.log; }
  grep calibration $C/$b.log >> $R/calib-config.txt
done
echo done > $R/CALIB_DONE
