#!/bin/bash
# PP-3d: exact-route replay. Token-by-token engine runs on a fixture (decode path everywhere; eager because taps are on),
# exact mode first (its routing is the reference), then each mode with its own routing and with the exact routing
# forced (WM_ROUTE_REPLAY). KL vs the exact run on the last 257 positions. usage: ppreplay.sh <fixture.tokens> <tag>
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
f=$1; tag=$2; O=/mnt/StorageMedia/agent/pp-replay/$tag; mkdir -p $O
B=${BIN:-target/prec4/release/strata-wm}
W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
n=$(awk -F, '{print NF}' $f); from=$((n - 257))
run() { a=$1; shift; mkdir -p $O/$a; env WM_Q8_PLANES=1 WM_MAX_CTX=$((n + 512)) "$@" flock $GPU_LOCK $B ref-forward $O/$a --gpus 0,1 --tp --tokens-file $f --logits-from $from $W 2> $O/$a.log || tail -3 $O/$a.log; }
[ -f $O/exact/routing.txt ] || run exact WM_ACT=f32 WM_KV=f32 WM_QSA_COMP=f32
for m in ${MODES:-int8 x2 x2f}; do
  e=$(case $m in int8) echo "";; act32) echo WM_ACT=f32;; *) echo WM_ACT=$m;; esac)
  run $m $e
  run $m-rp $e WM_ROUTE_REPLAY=$O/exact/routing.txt
done
for a in $(for m in ${MODES:-int8 x2 x2f}; do echo $m $m-rp; done); do
  printf "%-8s %s | %s\n" $a "$(upstream/.venv/bin/python bench/oracle/kl.py $O/exact $O/$a --from $from 2>&1 | tail -1 | sed 's/.*: n=/n=/')" "$(grep 'overridden' $O/$a.log)"
done
