#!/bin/bash
# PP-8 gates (target/prec7): L0, window-test x2f / x2, bitwise WM_GR_T1=0 vs default (2K score-tail), decode A/B.
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
R=bench/runs/pp8; mkdir -p $R/raw
B=target/prec7/release/strata-wm
W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
for t in x2a x2f; do WM_GPU_TESTS=1 flock $GPU_LOCK $(ls target/prec7/release/deps/$t-* | grep -v "\.d$") --test-threads 1 --nocapture > $R/l0-$t.txt 2>&1; done
for arm in "x2f WM_ACT=x2f" "x2 WM_ACT=x2"; do
  set -- $arm; n=$1; shift
  env WM_Q8_PLANES=1 WM_GRAPH=1 "$@" flock "$GPU_LOCK" $B window-test $W > $R/wt-$n.txt 2>&1
done
export MD GPU_LOCK BIN=$B CFG_x2f8="WM_ACT=x2f" CFG_x2f8t0="WM_ACT=x2f WM_GR_T1=0" CFG_x2n8="WM_ACT=x2" CFG_x2n8t0="WM_ACT=x2 WM_GR_T1=0"
K=/mnt/StorageMedia/agent/pp-kl
CONFIGS="x2f8 x2f8t0 x2n8 x2n8t0" bench/qual/kl_ctx.sh $K $R/kl-raw.txt 256 /mnt/StorageMedia/agent/stratarustus-ctx/src-2k.tokens
for m in x2f8 x2n8; do cmp -s $K/src-2k/$m/logits.bin $K/src-2k/${m}t0/logits.bin && echo "$m == ${m}t0: byte-identical" || echo "$m != ${m}t0"; done > $R/bitwise.txt
cmp -s $K/src-2k/x2f8/logits.bin $K/src-2k/x2f7/logits.bin && echo "x2f8 == x2f7 (prec6): byte-identical" >> $R/bitwise.txt || echo "x2f8 != x2f7" >> $R/bitwise.txt
cmp -s $K/src-2k/x2n8/logits.bin $K/src-2k/x2n/logits.bin && echo "x2n8 == x2n (prec6): byte-identical" >> $R/bitwise.txt || echo "x2n8 != x2n" >> $R/bitwise.txt
# decode A/B: 64-token prompt, 256 greedy, 3 rotations
for i in 1 2 3; do
  for arm in "int8" "x2f WM_ACT=x2f" "x2ft0 WM_ACT=x2f WM_GR_T1=0" "x2 WM_ACT=x2" "x2t0 WM_ACT=x2 WM_GR_T1=0"; do
    set -- $arm; n=$1; shift
    env WM_Q8_PLANES=1 WM_GRAPH=1 WM_SPEC=off WM_MAX_CTX=1024 "$@" flock "$GPU_LOCK" $B generate --gpus 0,1 --tp --tokens-file $R/raw/p64.tokens --max-new 256 $W > $R/raw/ab-$n-$i.out 2> $R/raw/ab-$n-$i.log
    printf "%s\t%s\t%s\n" $n $i "$(grep -o 'median [0-9.]* ms/token' $R/raw/ab-$n-$i.log)" >> $R/decode-ab.tsv
  done
done
echo done > $R/DONE8
