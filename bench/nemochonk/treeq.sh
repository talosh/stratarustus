#!/usr/bin/env bash
# treeq.sh EXAMPLE NAME [PATCH.py ..]: the committed tree's sources into tree-q, patched there, one example built for the RTX cards: bin/EXAMPLE.NAME
set -eo pipefail
N=/nvme/strata-nemochonk; Q=$N/tree-q; X=$1 NAME=$2; shift 2
rsync -a --delete --exclude target /nvme/stratarustus-nemo/crates/ $Q/crates/; cp /nvme/stratarustus-nemo/Cargo.* $Q/
for p in "$@"; do python3 -I $N/scratch/$p $Q /tmp/claude-1001/s/301294541430/scratchpad/q-cuda-nemo.rs /tmp/claude-1001/s/301294541430/scratchpad/q-engine-nemo.rs; done
cd $Q; r=0; CARGO_TARGET_DIR=$N/target75 WM_CUDA_ARCH=sm_75 cargo build --release --offline -p wm-engine --example $X > $N/logs/treeq.log 2>&1 || r=$?
grep -E '^error|error:|Finished' -A6 $N/logs/treeq.log | cut -c1-220 | head -40
[ $r = 0 ] && cp $N/target75/release/examples/$X $N/bin/$X.$NAME && echo "built bin/$X.$NAME"
