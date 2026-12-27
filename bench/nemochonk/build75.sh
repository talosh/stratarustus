#!/usr/bin/env bash
# build75.sh NAME [PATCH.py]: nemo_run for the RTX cards alone, with a temporary patch of the example; to bin/nemo_run.NAME only if it built
set -o pipefail
cd /nvme/stratarustus-nemo; N=/nvme/strata-nemochonk
cp crates/wm-engine/examples/nemo_run.rs $N/scratch/nemo_run.keep.rs
[ -n "$2" ] && { python3 -I "$2" || { cp $N/scratch/nemo_run.keep.rs crates/wm-engine/examples/nemo_run.rs; exit 1; }; }
CARGO_TARGET_DIR=$N/target75 WM_CUDA_ARCH=sm_75 cargo build --release --offline -p wm-engine --example nemo_run > $N/logs/build75.log 2>&1; r=$?
cp $N/scratch/nemo_run.keep.rs crates/wm-engine/examples/nemo_run.rs
grep -E '^error|error:|^warning: unused|Finished' -A6 $N/logs/build75.log | cut -c1-220 | head -${LAST:-40}
[ $r = 0 ] && cp $N/target75/release/examples/nemo_run $N/bin/nemo_run.$1 && echo "built bin/nemo_run.$1"
