#!/bin/bash
# PP-3 gates for the x2f build (target/prec): window-test (int8 default and x2f; windows vs serial bitwise, window ms),
# then KL arms on the 5 baseline fixtures: prodprec (int8 default of the new binary; must equal PP-0's prod bytes),
# x2f (fused fixed-scale x2), x2c (adaptive x2 with X2P-3 chunked prefill).
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
FX=/mnt/StorageMedia/agent/stratarustus-ctx
R=bench/runs/pp3; mkdir -p $R
W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
for arm in "prod target/p5k-db3b305/strata-wm" "int8 target/prec/release/strata-wm" "x2f target/prec/release/strata-wm WM_ACT=x2f" "x2 target/prec/release/strata-wm WM_ACT=x2"; do
  set -- $arm; n=$1; b=$2; shift 2
  env WM_Q8_PLANES=1 WM_GRAPH=1 "$@" flock "$GPU_LOCK" $b window-test $W > $R/wt-$n.txt 2>&1
done
export BIN=target/prec/release/strata-wm CFG_prodprec="WM_PP_TAG=int8" CFG_x2f="WM_ACT=x2f" CFG_x2c="WM_ACT=x2"
CONFIGS="prodprec x2f x2c" bench/qual/kl_ctx.sh /mnt/StorageMedia/agent/pp-kl $R/kl-raw.txt 256 $FX/src-2k.tokens $FX/src-8k.tokens $FX/src-32k.tokens $FX/prose-24k.tokens $FX/json-24k.tokens
echo done > $R/DONE
