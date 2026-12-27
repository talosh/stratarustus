#!/usr/bin/env bash
# buildslow.sh NAME [SED of ballast.cu]: nemo_run with slow_patch.py (and force_patch.py), the sources restored afterwards
cd /nvme/stratarustus-nemo; N=/nvme/strata-nemochonk; K=$(mktemp -d); cp crates/wm-engine/src/nemo.rs crates/wm-cuda/kernels/ballast.cu $K/
trap 'cp $K/nemo.rs crates/wm-engine/src/nemo.rs; cp $K/ballast.cu crates/wm-cuda/kernels/ballast.cu; rm -r $K' EXIT
python3 -I $N/scratch/slow_patch.py || exit 1
[ -n "$2" ] && { sed -i "$2" crates/wm-cuda/kernels/ballast.cu; cmp -s $K/ballast.cu crates/wm-cuda/kernels/ballast.cu && { echo "the sed changed nothing"; exit 1; }; }
$N/bin/build75.sh $1 $N/scratch/force_patch.py
