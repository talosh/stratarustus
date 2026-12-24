#!/bin/bash
# builds target/expert_bench from the engine's kernel sources (ARCH, default sm_75)
set -e; cd "$(dirname "$0")/../.."; export PATH=/usr/local/cuda-12.9/bin:$PATH; O=target/expert_obj; mkdir -p $O
for f in crates/wm-cuda/kernels/moe_q6k.cu bench/kern/expert_bench.cu; do
  o=$O/$(basename $f .cu).o; [ $o -nt $f ] || nice -n 15 nvcc -O3 -std=c++17 -arch=${ARCH:-sm_75} -Xcompiler -mno-avx -c $f -o $o &
done; wait; nvcc -arch=${ARCH:-sm_75} -o target/expert_bench $O/*.o
