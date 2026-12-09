#!/bin/bash
# Builds bench/upstream/*.cpp against the pinned upstream test build (upstream/build/gguf-tests, configured like
# tools/upstream.sh's but with -DSTRATA_BUILD_TESTS=ON). Outputs to bench/upstream/bin/ (gitignored).
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
B=$ROOT/upstream/build/gguf-tests
CUDA=${CUDA_HOME:-/usr/local/cuda-12.9}
L=$CUDA/targets/x86_64-linux/lib
mkdir -p "$ROOT/bench/upstream/bin"
for src in "$ROOT"/bench/upstream/*.cpp; do
    out=$ROOT/bench/upstream/bin/$(basename "$src" .cpp)
    g++ -O3 -std=c++17 -mno-avx -I"$ROOT/upstream/strata/engine/include" -I"$CUDA/include" "$src" -o "$out" \
        -Wl,-rpath,$L "$B/libstrata_kernels.a" "$B/libstrata_core.a" -ldl "$L/libcublas.so" "$L/libculibos.a" \
        "$L/libcublasLt.so" "$B/libstrata_pf_fp4.a" "$B/libstrata_quant.a" -L$L -lcudadevrt -lcudart_static -lrt -lpthread -ldl
    echo "built $out"
done
