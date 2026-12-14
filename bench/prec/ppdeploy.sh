#!/bin/bash
# Deployment qualification of the commit-7e7cbdc binary (frozen copy): int8 default byte-equal to production's
# score-tail logits (src-2k / src-8k); x2f and split byte-equal to the measured prec11 binary (PP-15 dumps);
# window-test 60/60 + rollback in int8 and split.
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
export BIN=${BIN:-target/deploy-7e7cbdc/strata-wm} MD GPU_LOCK
export CFG_int8d="WM_PP_TAG=int8d" CFG_x2fd="WM_ACT=x2f" CFG_splitd="WM_ACT=x2f WM_ACT_PREFILL=x2"
R=bench/runs/ppdeploy; mkdir -p $R; K=/mnt/StorageMedia/agent/pp-kl; FX=/mnt/StorageMedia/agent/stratarustus-ctx
W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
until [ -f bench/runs/pp18/GPU_DONE ]; do sleep 20; done
{ echo "binary: $(sha256sum $BIN)"; echo "commit: 7e7cbdc"; } > $R/config.txt
env WM_Q8_PLANES=1 WM_GRAPH=1 flock $GPU_LOCK $BIN window-test $W > $R/wt-int8.txt 2>&1
env WM_Q8_PLANES=1 WM_GRAPH=1 WM_ACT=x2f WM_ACT_PREFILL=x2 flock $GPU_LOCK $BIN window-test $W > $R/wt-split.txt 2>&1
rm -rf $K/src-2k/{int8d,x2fd,splitd} $K/src-8k/{int8d,x2fd,splitd}
CONFIGS="int8d x2fd splitd" bench/qual/kl_ctx.sh $K $R/kl-raw.txt 256 $FX/src-2k.tokens $FX/src-8k.tokens
touch $R/GPU_DONE
for f in src-2k src-8k; do
  for p in "prod int8d" "x2f15 x2fd" "split15 splitd"; do set -- $p
    cmp -s $K/$f/$1/logits.bin $K/$f/$2/logits.bin && echo "$f $2 == $1: byte-identical" || echo "$f $2 != $1: DIFFERENT"; done
done > $R/bitwise.txt
for m in int8 split; do echo "$m: $(grep -h '/60' $R/wt-$m.txt | tr '\n' ' ')"; done >> $R/bitwise.txt
grep -l "PP-15: planes" $R/*.txt $K/src-*/splitd/*.log 2>/dev/null | sed 's/^/STAMP MISMATCH in /' >> $R/bitwise.txt
echo done > $R/DONE
