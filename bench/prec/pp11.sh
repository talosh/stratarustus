#!/bin/bash
# PP-11 gates (target/prec8): L0 x2f, window-test x2f, score-tail bytes (DP2A default vs WM_X2F_DP2=0 vs PP-8's x2f8),
# then prefill A/B x2f DP2A vs reverted, ABBA x 2 at 8K / 32K (greedy, 16 new).
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
export MD GPU_LOCK
R=bench/runs/pp11; mkdir -p $R
B=target/prec8/release/strata-wm
W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
WM_GPU_TESTS=1 flock $GPU_LOCK $(ls target/prec8/release/deps/x2f-* | grep -v "\.d$") --test-threads 1 --nocapture > $R/l0-x2f.txt 2>&1
env WM_Q8_PLANES=1 WM_GRAPH=1 WM_ACT=x2f flock "$GPU_LOCK" $B window-test $W > $R/wt-x2f.txt 2>&1
export BIN=$B CFG_x2f11="WM_ACT=x2f" CFG_x2f11r="WM_ACT=x2f WM_X2F_DP2=0"
K=/mnt/StorageMedia/agent/pp-kl; FX=/mnt/StorageMedia/agent/stratarustus-ctx
CONFIGS="x2f11 x2f11r" bench/qual/kl_ctx.sh $K $R/kl-raw.txt 256 $FX/src-2k.tokens $FX/src-8k.tokens
for f in src-2k src-8k; do
  cmp -s $K/$f/x2f11/logits.bin $K/$f/x2f11r/logits.bin && echo "$f DP2A == reverted: byte-identical" || echo "$f DP2A != reverted"
done > $R/bitwise.txt
cmp -s $K/src-2k/x2f11/logits.bin $K/src-2k/x2f8/logits.bin && echo "src-2k x2f11 == x2f8 (prec7): byte-identical" >> $R/bitwise.txt || echo "src-2k x2f11 != x2f8" >> $R/bitwise.txt
for i in 1 2; do
  for arm in dp2 rev rev dp2; do
    case $arm in dp2) e=(WM_ACT=x2f);; rev) e=(WM_ACT=x2f WM_X2F_DP2=0);; esac
    BIN=$B bench/ctx/sweep.sh $R/speed-$arm 16 greedy $FX/src-8k.tokens $FX/src-32k.tokens -- "${e[@]}"
  done
done
echo done > $R/DONE
