// NM114: kernels that wait for another stream, beside the ones they wait for. Turing splits an SM's 96 KB into L1 and shared memory, 32 or 64 KB of it shared, for two SMs together, and a block
// starts only where the split suits its kernel or nothing runs. The large share goes to a kernel whose blocks, as many as fit on an SM by their threads, need more than 32 KB; so once a waiting block
// of a kernel with the small one sits on every pair, no such kernel starts (`bench/nemochonk/hold2.cu`; test `others_start_beside_what_waits`). A waiting kernel that may cover all pairs therefore
// asks for the large share itself: beside its blocks both sorts start.
#pragma once
#include <cuda_runtime.h>
// bytes of shared memory to add for that at the launch of `k` in blocks of `threads`, `waiting` of which wait; fewer blocks than pairs need nothing
template <class... A>
size_t beside(void (*k)(A...), int threads, int waiting) {
    cudaFuncAttributes a;
    if (2 * waiting < wm_sms() || cudaFuncGetAttributes(&a, k)) return 0;
    const size_t want = (32768 / (1024 / threads) / 256 + 1) * 256;
    return a.sharedSizeBytes < want ? want - a.sharedSizeBytes : 0;
}
