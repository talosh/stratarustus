#!/bin/bash
# PP-3d: engine (token by token: decode kernels only) on l2-code1 in x2f / x2, plus x2f restricted to one family at a time
# (WM_X2_ONLY), against wm-ref f32 and the CPU x2 emulations.
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
O=bench/oracle/out; B=${BIN:-target/prec4/release/strata-wm}
W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
run() { n=$1; shift; mkdir -p $O/l2-code1-pp-$n; env WM_Q8_PLANES=1 WM_GRAPH=1 "$@" flock $GPU_LOCK $B ref-forward $O/l2-code1-pp-$n --gpus 0,1 --tp --tokens-file $O/l2-code1/seq.txt $W 2> $O/l2-code1-pp-$n.log || tail -3 $O/l2-code1-pp-$n.log; }
run x2f WM_ACT=x2f
run x2 WM_ACT=x2
run int8
for f in attn gdn shexp gr ple head; do run x2f-$f WM_ACT=x2f WM_X2_ONLY=$f; run x2-$f WM_ACT=x2 WM_X2_ONLY=$f; done
for d in x2f x2 int8 $(for f in attn gdn shexp gr ple head; do echo x2f-$f x2-$f; done); do
  printf "%-10s vs f32: " $d; upstream/.venv/bin/python bench/oracle/kl.py $O/l2-code1-wmref $O/l2-code1-pp-$d 2>&1 | tail -1 | sed 's/.*: n=/n=/'
done
for d in x2f x2; do e=$([ $d = x2f ] && echo x2f || echo x2a); printf "%-10s vs CPU %s: " $d $e; upstream/.venv/bin/python bench/oracle/kl.py $O/l2-code1-wmref-$e $O/l2-code1-pp-$d 2>&1 | tail -1 | sed 's/.*: n=/n=/'; done
