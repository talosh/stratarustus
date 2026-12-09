// Device-synchronised two-card exchange (E042): no host events, so each card's stream can be fed by its own host
// thread (and later captured into a graph). Mapped pinned host memory per card c holds two data slots [2][n] and a
// sequence counter seq_c (number of puts). Calls alternate put, inject on each card.
//   xchg_put    : slot (seq_c % 2) <- x; fence (system); seq_c += 1     (8 CTAs; the last one publishes seq)
//   xchg_inject : r = seq_own; wait until seq_other >= r; v = own + other slot (r - 1) % 2;
//                 h[s][i] += inj[s] * v[i] (the hyper-connection write)  (8 CTAs, each waits)
// Slot reuse is safe: a card writes slot s again two puts later, after its inject has waited for the other card's
// next put, which the other card's stream orders after its read of slot s.
#include <cstdint>

namespace {
constexpr int HC = 4, CTAS = 8, ICTAS = 1;

// CTAS blocks each copy a share; the last block to finish (device counter `done`) fences and publishes seq + 1.
__global__ void __launch_bounds__(256) xchg_put_k(const float* __restrict__ x, float* slots, volatile unsigned* seq, unsigned* done, int n) {
    __shared__ unsigned s_sh;
    if (threadIdx.x == 0) s_sh = *seq;   // one PCIe read per block; only this card writes seq, after all blocks read it
    __syncthreads();
    const unsigned s = s_sh;
    float* dst = slots + (size_t) (s & 1) * n;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += CTAS * 256) dst[i] = x[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(done, 1u) == CTAS - 1) {
            *done = 0;
            __threadfence_system();
            *seq = s + 1;
        }
    }
}

// Round r on this card = own seq (its put of round r is complete: same stream, earlier). Wait for the other card's
// seq to reach it, then read the other card's slot (r - 1) & 1.
__global__ void __launch_bounds__(1024) xchg_inject_k(float* __restrict__ h, const float* __restrict__ own, const volatile float* other_slots,
                                                     const volatile unsigned* own_seq, const volatile unsigned* other_seq,
                                                     const float* __restrict__ inj, int n) {
    __shared__ unsigned r;
    if (threadIdx.x == 0) {
        r = *own_seq;
        while (*other_seq < r) {
        }
        __threadfence_system();
    }
    __syncthreads();
    const volatile float* o = other_slots + (size_t) ((r - 1) & 1) * n;
    for (int i = blockIdx.x * 1024 + threadIdx.x; i < n; i += ICTAS * 1024) {
        const float v = own[i] + o[i];
#pragma unroll
        for (int s = 0; s < HC; ++s) h[s * n + i] += inj[s] * v;
    }
}
}  // namespace

extern "C" int wm_xchg_put(const float* x, float* slots, unsigned* seq, unsigned* done, int n, void* s) {
    xchg_put_k<<<CTAS, 256, 0, (cudaStream_t) s>>>(x, slots, seq, done, n);
    return (int) cudaGetLastError();
}
extern "C" int wm_xchg_inject(float* h, const float* own, const float* other_slots, const unsigned* own_seq, const unsigned* other_seq,
                              const float* inj, int n, void* s) {
    xchg_inject_k<<<ICTAS, 1024, 0, (cudaStream_t) s>>>(h, own, other_slots, own_seq, other_seq, inj, n);
    return (int) cudaGetLastError();
}
