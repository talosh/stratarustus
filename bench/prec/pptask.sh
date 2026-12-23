#!/bin/bash
# PP-Q: task-level quality per arm (bench/qual/tasks.py; items in $O, made by `tasks.py prep`). Arms run one at a time
# under the GPU lock. usage: pptask.sh <arm>...   arms: prod int8 x2f x2 split exact act32
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
O=/mnt/StorageMedia/agent/pp-tasks
W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
P=${BINP:-target/prec/release/strata-wm}
for a in "$@"; do
  case $a in
    prod) set -- target/p5k-db3b305/strata-wm ;;
    int8) set -- $P ;;
    x2f) set -- $P WM_ACT=x2f ;;
    x2) set -- $P WM_ACT=x2 ;;
    split) set -- $P WM_ACT=x2f WM_ACT_PREFILL=x2 ;;
    act32) set -- $P WM_ACT=f32 ;;
    exact) set -- $P WM_ACT=f32 WM_KV=f32 WM_QSA_COMP=f32 ;;
  esac
  b=$1; shift
  flock "$GPU_LOCK" python3 bench/qual/tasks.py run $O $a $b $W WM_KV_STORAGE=resident "$@" 2> $O/$a.log || echo "$a failed: $(tail -2 $O/$a.log)"
done
