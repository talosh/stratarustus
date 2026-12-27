#!/usr/bin/env bash
# treeq_server.sh NAME [PATCH.py ..]: strata-wm from tree-q for the RTX cards: bin/strata-wm.NAME
set -eo pipefail
N=/nvme/strata-nemochonk; Q=$N/tree-q; NAME=$1; shift
rsync -a --delete --exclude target /nvme/stratarustus-nemo/crates/ $Q/crates/; cp /nvme/stratarustus-nemo/Cargo.* $Q/
for p in "$@"; do python3 -I $N/scratch/$p $Q; done
cd $Q; r=0; CARGO_TARGET_DIR=$N/target75 WM_CUDA_ARCH=sm_75 cargo build --release --offline -p strata-wm > $N/logs/treeq.log 2>&1 || r=$?
grep -E '^error|error:|Finished' -A6 $N/logs/treeq.log | cut -c1-220 | head -40
[ $r = 0 ] && cp $N/target75/release/strata-wm $N/bin/strata-wm.$NAME && echo "built bin/strata-wm.$NAME"
