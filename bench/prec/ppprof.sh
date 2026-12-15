#!/bin/bash
# PP-8: decode kernel profile (nsys CUDA trace, graphs traced per node): short prompt (first 64 tokens of src-2k),
# 256 new greedy tokens, int8 vs x2f vs x2 on target/prec6. Kernel summaries in bench/runs/pp8/<arm>-kern.txt.
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
R=bench/runs/pp8; mkdir -p $R/raw
B=target/prec6/release/strata-wm
W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
cut -d, -f1-64 /mnt/StorageMedia/agent/stratarustus-ctx/src-2k.tokens > $R/raw/p64.tokens
for arm in "int8" "x2f WM_ACT=x2f" "x2 WM_ACT=x2"; do
  set -- $arm; n=$1; shift
  env WM_Q8_PLANES=1 WM_GRAPH=1 WM_SPEC=off WM_MAX_CTX=1024 "$@" flock "$GPU_LOCK" nsys profile -t cuda --cuda-graph-trace=node -f true -o $R/raw/$n \
    $B generate --gpus 0,1 --tp --tokens-file $R/raw/p64.tokens --max-new 256 $W > $R/raw/$n.out 2> $R/raw/$n.log
  nsys stats -q --report cuda_gpu_kern_sum --format csv $R/raw/$n.nsys-rep > $R/$n-kern.csv 2>&1
done
echo done > $R/DONE
