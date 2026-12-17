#!/bin/bash
# int8 default byte-compatibility of the newest binary (all PP-11..15 code; every new path opt-in): score-tail logits
# of the default config must equal prod's (RC2-era bytes) on src-2k and src-8k; window-test 60/60 + rollback.
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
export BIN=${BIN:-target/prec11/release/strata-wm} MD GPU_LOCK CFG_int8c="WM_PP_TAG=int8"
R=bench/runs/ppcompat; mkdir -p $R; K=/mnt/StorageMedia/agent/pp-kl; FX=/mnt/StorageMedia/agent/stratarustus-ctx
echo "binary: $(sha256sum $BIN)" > $R/config.txt
env WM_Q8_PLANES=1 WM_GRAPH=1 flock $GPU_LOCK $BIN window-test $MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf > $R/wt-int8.txt 2>&1
rm -rf $K/src-2k/int8c $K/src-8k/int8c
CONFIGS="int8c" bench/qual/kl_ctx.sh $K $R/kl-raw.txt 256 $FX/src-2k.tokens $FX/src-8k.tokens
for f in src-2k src-8k; do cmp -s $K/$f/prod/logits.bin $K/$f/int8c/logits.bin && echo "$f int8 == prod: byte-identical" || echo "$f int8 != prod"; done > $R/bitwise.txt
grep -h "passed\|failed\|/60" $R/wt-int8.txt | tail -3 >> $R/bitwise.txt
echo done > $R/DONE
