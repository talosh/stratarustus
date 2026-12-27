#!/usr/bin/env bash
# ktest1.sh FILTER: builds the kernel tests for the RTX cards and runs those that match on GPU 0 and 1, all lines; nothing runs unless it built
cd /nvme/stratarustus-nemo; export CARGO_TARGET_DIR=/nvme/strata-nemochonk/target75 WM_CUDA_ARCH=sm_75
O=$(cargo test --release --offline -p wm-cuda --test nemo_kernels --no-run 2>&1) || { grep -E '^(error|warning)|-->|\.cu\(' <<< "$O" | cut -c1-200; echo "NOT BUILT"; exit 1; }
T=$(ls -t $CARGO_TARGET_DIR/release/deps/nemo_kernels-* | grep -v "\.d$" | head -1); [ -x "$T" ] || { echo "no test program"; exit 1; }
for g in ${GPUS:-0 1}; do (WM_GPU_TESTS=1 WM_GPU=$g CUDA_DEVICE_ORDER=PCI_BUS_ID timeout ${LIMIT:-90} $T --nocapture --test-threads 1 $1 2>&1 | grep -vE '^$|^running|note:|^failures' | cut -c1-200 | sed "s/^/gpu$g /") & done; wait
