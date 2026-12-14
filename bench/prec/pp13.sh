#!/bin/bash
# PP-13: K / V / QSA-key storage isolation (score-tail K = 256, fresh process per config, same token ids).
# WM_KV: f16 (K f16, V f16; default) | k16 (K f16, V f32) | v16 (K f32, V f16) | f32. WM_QSA_COMP: f16 (default) | f32.
# Activations: a32 = f32 (window prefill) and x2f (chunk prefill, PP-11 dispatch). 2K is dense (<= 2051 tokens):
# QSA cannot matter there (negative control x2f_f16_q32 must equal x2f_f16_q16 bytewise). exact13 = a32_f32_q32
# on this binary (must equal the historical exact bytes).
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
export MD GPU_LOCK BIN=${BIN:-target/prec8/release/strata-wm}
R=bench/runs/pp13; mkdir -p $R
K=/mnt/StorageMedia/agent/pp-kl; FX=/mnt/StorageMedia/agent/stratarustus-ctx
c2k=""; c8k=""
for a in a32 x2f; do
  act=$([ $a = a32 ] && echo WM_ACT=f32 || echo WM_ACT=x2f)
  for kv in f16 k16 v16 f32; do
    for q in 16 32; do
      n=${a}_${kv}_q$q; qs=$([ $q = 32 ] && echo WM_QSA_COMP=f32 || echo "")
      export CFG_$n="$act WM_KV=$kv $qs"
      c8k="$c8k $n"; [ $q = 16 ] && c2k="$c2k $n"
    done
  done
done
c2k="$c2k x2f_f16_q32"
export CFG_exact13="WM_ACT=f32 WM_KV=f32 WM_QSA_COMP=f32"
{ echo "binary: $(sha256sum $BIN)"; echo "commit: $(git rev-parse HEAD) + uncommitted (git diff --stat below)"; git diff --stat | tail -1; } > $R/config.txt
for n in $c8k exact13; do v=CFG_$n; echo "$n: ${!v}"; done >> $R/config.txt
CONFIGS="exact13$c2k" bench/qual/kl_ctx.sh $K $R/kl-raw-2k.txt 256 $FX/src-2k.tokens
CONFIGS="exact13$c8k" bench/qual/kl_ctx.sh $K $R/kl-raw-8k.txt 256 $FX/src-8k.tokens
for f in src-2k src-8k; do cmp -s $K/$f/exact/logits.bin $K/$f/exact13/logits.bin && echo "$f exact13 == exact: byte-identical" || echo "$f exact13 != exact"; done > $R/controls.txt
cmp -s $K/src-2k/x2f_f16_q16/logits.bin $K/src-2k/x2f_f16_q32/logits.bin && echo "src-2k QSA f16 == f32 (dense): byte-identical" >> $R/controls.txt || echo "src-2k QSA f16 != f32 (dense!)" >> $R/controls.txt
cmp -s $K/src-2k/x2f_f16_q16/logits.bin $K/src-2k/x2f11/logits.bin && echo "src-2k x2f_f16_q16 == x2f11: byte-identical" >> $R/controls.txt || echo "src-2k x2f_f16_q16 != x2f11" >> $R/controls.txt
echo done > $R/DONE
