#!/bin/bash
# builds target/fuse_bench from the engine's kernel sources (ARCH, default sm_75), the parts in parallel
set -e; cd "$(dirname "$0")/../.."; export PATH=/usr/local/cuda-12.9/bin:$PATH; O=target/fuse_obj; mkdir -p $O
for f in crates/wm-cuda/kernels/{gdn_step,q8_0_matvec_dp4a,elementwise}.cu bench/kern/fuse_bench.cu; do
  o=$O/$(basename $f .cu).o; [ $o -nt $f ] || nice -n 15 nvcc -O3 -std=c++17 -arch=${ARCH:-sm_75} -Xcompiler -mno-avx -c $f -o $o &
done; wait; nvcc -arch=${ARCH:-sm_75} -o target/fuse_bench $O/*.o
