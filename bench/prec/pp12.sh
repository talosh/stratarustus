#!/bin/bash
# PP-12: trustworthy route comparisons (prec9 binary: WM_ROUTE_DUMP, validated WM_ROUTE_REPLAY with GPU-side weights).
# 1. teacher-forced token-by-token runs on src-2k (decode path only, eager): exact (reference routing.txt v2 + natural
#    dump), exact self-replay (must reproduce exact's logits bytewise, every decision identical), an altered replay
#    (one decision changed: must be consumed, logits equal before that position and different after), and int8 / x2f / x2
#    natural (dump) and replayed. 2. score-tail runs (chunked prefill + 256 decode rows) on src-8k with natural dumps:
#    routing across the prefill rows and the decode tail. Natural comparisons: bench/prec/routecmp.py.
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
B=${BIN:-target/prec9/release/strata-wm}
O=/mnt/StorageMedia/agent/pp-route; R=bench/runs/pp12; mkdir -p $O $R
FX=/mnt/StorageMedia/agent/stratarustus-ctx
W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
PY=upstream/.venv/bin/python
{ echo "binary: $(sha256sum $B)"; echo "commit: $(git rev-parse HEAD) + uncommitted"; for f in src-2k src-8k; do echo "$f: $(sha256sum $FX/$f.tokens)"; done; } > $R/config.txt
f=$FX/src-2k.tokens; n=$(awk -F, '{print NF}' $f); from=$((n - 257))
tf() { a=$1; shift; [ -s $O/tf/$a/logits.bin ] && return; mkdir -p $O/tf/$a; rm -f $O/tf/$a.routes
  env WM_Q8_PLANES=1 WM_MAX_CTX=$((n + 512)) "$@" flock $GPU_LOCK $B ref-forward $O/tf/$a --gpus 0,1 --tp --tokens-file $f --logits-from $from $W > $O/tf/$a.log 2>&1 \
    || { echo "FAIL $a"; tail -3 $O/tf/$a.log; }
  echo "$a: $* | $(grep 'route replay:' $O/tf/$a.log | tail -1)" >> $R/arms.txt; }
EX="WM_ACT=f32 WM_KV=f32 WM_QSA_COMP=f32"
tf exact $EX WM_ROUTE_DUMP=$O/tf/exact.routes
tf exact-self $EX WM_ROUTE_REPLAY=$O/tf/exact/routing.txt
# altered: position n-200, layer 20: the rank-8 expert replaced by the reference's rank-9 expert (id9 from the dump)
$PY - $O/tf/exact/routing.txt $O/tf/exact.routes $((n - 200)) 20 > $O/tf/alt-routing.txt <<'PYEOF'
import struct, sys
rt, dump, P, L = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
data = open(dump, "rb").read(); id9 = None
for off in range(0, len(data), 84):
    r = struct.unpack_from("<IHH8i8fIff", data, off)
    if r[0] == P and r[1] == L and r[2] == 0: id9 = r[19]
assert id9 is not None
for line in open(rt):
    w = line.split()
    if line.startswith("#") or int(w[0]) != P or int(w[1]) != L: sys.stdout.write(line); continue
    w[-1] = f"{id9}:0"; print(" ".join(w)); print(f"altered ({P}, {L}): rank-8 -> {id9}", file=sys.stderr)
PYEOF
tf exact-alt $EX WM_ROUTE_REPLAY=$O/tf/alt-routing.txt
for m in int8 x2f x2; do
  e=$([ $m = int8 ] && echo "" || echo WM_ACT=$m)
  tf $m $e WM_ROUTE_DUMP=$O/tf/$m.routes
  tf $m-rp $e WM_ROUTE_REPLAY=$O/tf/exact/routing.txt
done
{
  echo "## teacher-forced src-2k ($n tokens), KL vs exact over positions >= $from"
  cmp -s $O/tf/exact/logits.bin $O/tf/exact-self/logits.bin && echo "exact-self == exact: byte-identical logits" || echo "exact-self != exact (FAIL)"
  for a in exact-alt int8 int8-rp x2f x2f-rp x2 x2-rp; do
    printf "%-10s %s\n" $a "$($PY bench/oracle/kl.py $O/tf/exact $O/tf/$a --from $from 2>&1 | tail -1 | sed 's/.*: n=/n=/')"
  done
  $PY bench/prec/logit_first_diff.py $O/tf/exact $O/tf/exact-alt 2>/dev/null || true
  echo "## natural routes, teacher-forced (all positions; and the scored tail >= $from)"
  $PY bench/prec/routecmp.py $O/tf/exact.routes $O/tf/int8.routes $O/tf/x2f.routes $O/tf/x2.routes --json $R/natural-tf.json
  $PY bench/prec/routecmp.py $O/tf/exact.routes $O/tf/int8.routes $O/tf/x2f.routes $O/tf/x2.routes --from $from
} > $R/summary.txt 2>&1
# 2. score-tail (chunked prefill rows + decode tail) natural dumps on src-8k
f=$FX/src-8k.tokens; n=$(awk -F, '{print NF}' $f)
for a in exact int8 x2f x2; do
  e=$(case $a in exact) echo $EX;; int8) echo "";; *) echo WM_ACT=$a;; esac)
  [ -s $O/st8k/$a/logits.bin ] && continue; mkdir -p $O/st8k/$a; rm -f $O/st8k/$a.routes
  env WM_Q8_PLANES=1 WM_GRAPH=1 WM_MAX_CTX=$((n + 64)) $e WM_ROUTE_DUMP=$O/st8k/$a.routes flock $GPU_LOCK $B ref-forward $O/st8k/$a --gpus 0,1 --tp --no-taps --score-tail 256 --tokens-file $f $W > $O/st8k/$a.log 2>&1 || { echo "FAIL st8k $a"; tail -3 $O/st8k/$a.log; }
done
{
  echo "## natural routes, src-8k score-tail (prefill rows 0..$((n - 258)) by each mode's prefill path, then 256 decode rows)"
  $PY bench/prec/routecmp.py $O/st8k/exact.routes $O/st8k/int8.routes $O/st8k/x2f.routes $O/st8k/x2.routes --json $R/natural-st8k.json
  echo "-- decode tail only"
  $PY bench/prec/routecmp.py $O/st8k/exact.routes $O/st8k/int8.routes $O/st8k/x2f.routes $O/st8k/x2.routes --from $((n - 257))
  for a in int8 x2f x2; do printf "%-6s %s\n" $a "$($PY bench/oracle/kl.py $O/st8k/exact $O/st8k/$a 2>&1 | tail -1 | sed 's/.*: n=/n=/')"; done
} >> $R/summary.txt 2>&1
echo done > $R/DONE
