#!/bin/bash
# PP-15: phase split, adaptive x2 for the prompt chunks + x2f for decode / verify / decoded tail
# (`WM_ACT=x2f WM_ACT_PREFILL=x2`, explicit phase guard, mode stamps on every plane read). prec11.
# Controls: x2f15 (WM_ACT=x2f on this binary) must be byte-identical to x2f11 (prec8) on src-2k / src-8k.
# Quality: score-tail KL vs exact on the five pooled fixtures for x2f15 / split15 / x215 (all-adaptive), same binary.
# Gates: window-test 60/60 + rollback for split; no PP-15 stamp mismatch in any log.
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
export BIN=${BIN:-target/prec11/release/strata-wm} MD GPU_LOCK
R=bench/runs/pp15; mkdir -p $R; K=/mnt/StorageMedia/agent/pp-kl; FX=/mnt/StorageMedia/agent/stratarustus-ctx
W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
{ echo "binary: $(sha256sum $BIN)"; echo "commit: $(git rev-parse HEAD) + uncommitted"; } > $R/config.txt
env WM_Q8_PLANES=1 WM_GRAPH=1 WM_ACT=x2f WM_ACT_PREFILL=x2 flock $GPU_LOCK $BIN window-test $W > $R/wt-split.txt 2>&1
export CFG_x2f15="WM_ACT=x2f" CFG_split15="WM_ACT=x2f WM_ACT_PREFILL=x2" CFG_x215="WM_ACT=x2"
CONFIGS="x2f15 split15 x215" bench/qual/kl_ctx.sh $K $R/kl-raw.txt 256 $FX/src-2k.tokens $FX/src-8k.tokens $FX/src-32k.tokens $FX/prose-24k.tokens $FX/json-24k.tokens
for f in src-2k src-8k; do cmp -s $K/$f/x2f11/logits.bin $K/$f/x2f15/logits.bin && echo "$f x2f15 == x2f11: byte-identical" || echo "$f x2f15 != x2f11"; done > $R/controls.txt
grep -l "PP-15" $K/*/split15/log $K/*/x2f15/log 2>/dev/null | sed 's/^/STAMP MISMATCH in /' >> $R/controls.txt
grep -h "chunk\|prefill" $K/src-32k/split15/log | head -3 >> $R/controls.txt
PY=upstream/.venv/bin/python
{ for a in x2f15 split15 x215; do printf "%-8s" $a; for f in src-2k src-8k src-32k prose-24k json-24k; do printf " %s" "$($PY bench/oracle/kl.py $K/$f/exact $K/$f/$a 2>&1 | tail -1 | sed 's/.*KL mean \([^ ]*\).*/\1/')"; done; echo; done
  echo "-- paired x2f15 -> split15 (pooled, block bootstrap)"; $PY bench/qual/kl_paired.py $K exact x2f15 split15 src-2k src-8k src-32k prose-24k json-24k | tail -1
  echo "-- paired x2f15 -> x215"; $PY bench/qual/kl_paired.py $K exact x2f15 x215 src-2k src-8k src-32k prose-24k json-24k | tail -1
  echo "-- paired x215 -> split15"; $PY bench/qual/kl_paired.py $K exact x215 split15 src-2k src-8k src-32k prose-24k json-24k | tail -1
} > $R/summary.txt 2>&1
echo done > $R/DONE
