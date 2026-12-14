#!/bin/bash
# PP-7 gates for target/prec6: window-test x2 / x2f / int8; KL arms: x2n (adaptive x2, fused chunk kernels), x2f7
# (x2f, MODE 1 SwiGLU: must be byte-equal to PP-3's x2f), int8 default (must be byte-equal to prod) on 2K / 8K first,
# then x2n on the long fixtures; logit byte comparisons at the end.
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
FX=/mnt/StorageMedia/agent/stratarustus-ctx
R=bench/runs/pp7; mkdir -p $R
B=target/prec6/release/strata-wm
W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
for arm in "int8" "x2f WM_ACT=x2f" "x2 WM_ACT=x2"; do
  set -- $arm; n=$1; shift
  env WM_Q8_PLANES=1 WM_GRAPH=1 "$@" flock "$GPU_LOCK" $B window-test $W > $R/wt-$n.txt 2>&1
done
export BIN=$B CFG_p6int8="WM_PP_TAG=int8" CFG_x2f7="WM_ACT=x2f" CFG_x2n="WM_ACT=x2"
K=/mnt/StorageMedia/agent/pp-kl
CONFIGS="p6int8 x2f7 x2n" bench/qual/kl_ctx.sh $K $R/kl-raw-a.txt 256 $FX/src-2k.tokens $FX/src-8k.tokens
CONFIGS="x2n" bench/qual/kl_ctx.sh $K $R/kl-raw-b.txt 256 $FX/src-32k.tokens $FX/prose-24k.tokens $FX/json-24k.tokens
for f in src-2k src-8k; do
  cmp -s $K/$f/prod/logits.bin $K/$f/p6int8/logits.bin && echo "$f int8 == prod: byte-identical" || echo "$f int8 != prod"
  cmp -s $K/$f/x2f/logits.bin $K/$f/x2f7/logits.bin && echo "$f x2f7 == x2f: byte-identical" || echo "$f x2f7 != x2f"
done > $R/bitwise.txt
echo done > $R/DONE
