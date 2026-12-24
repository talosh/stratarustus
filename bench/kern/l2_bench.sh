#!/bin/bash
# T103: build and run bench/kern/l2_bench.cu against the engine's kernel archive. usage: l2_bench.sh [card index]
set -e; cd "$(dirname "$0")/../.."; A=$(ls -t target/release/build/wm-cuda-*/out/libwmcuda.a | head -1)
/usr/local/cuda-12.9/bin/nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -mno-avx -o target/l2_bench bench/kern/l2_bench.cu "$A" -lcudart_static
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${1:-1} flock /nvme/stratarustus-data/gpu.lock target/l2_bench
