#!/usr/bin/env bash
# kernel tests on GPU 0 and 1 at once: ktest.sh [FILTER]
cd /nvme/stratarustus-nemo; export CARGO_TARGET_DIR=/nvme/strata-nemochonk/target WM_CUDA_ARCH=sm_75
timeout 110 cargo test --release --offline -p wm-cuda --test nemo_kernels --no-run 2>&1 | grep -E '^(error|warning)|-->|\.cu\('; T=$(ls -t $CARGO_TARGET_DIR/release/deps/nemo_kernels-* | grep -v '\.d$' | head -1)
for g in 0 1; do (WM_GPU_TESTS=1 WM_GPU=$g CUDA_DEVICE_ORDER=PCI_BUS_ID timeout 60 $T --nocapture --test-threads 1 $1 2>&1 | grep -E 'test result|FAILED|panicked|gdp chunk|chunk of|  state|the other way|latents of' | tail -${LAST:-7} | sed "s/^/gpu$g /") & done; wait
