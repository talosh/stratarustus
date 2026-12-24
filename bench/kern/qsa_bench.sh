#!/bin/bash
# T104 / T106: build and run a decode-attention kernel bench. usage: qsa_bench.sh [card index] [qsa_bench|pv_bench]
set -e; cd "$(dirname "$0")/../.."; mkdir -p target; B=${2:-qsa_bench}
/usr/local/cuda-12.9/bin/nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -mno-avx -o target/$B bench/kern/$B.cu
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${1:-1} flock /nvme/stratarustus-data/gpu.lock target/$B
