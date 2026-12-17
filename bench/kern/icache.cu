// PS-4 probe: issue rate of straight-line loop bodies by code size. If the rate drops where the body outgrows an
// instruction cache level, the prompt GEMMs' 8-18 KB loops (bench/kern/sass_loops.py) pay for instruction fetch on every
// iteration, and their rolled variants (WM_ROLL=1, half the body) are worth having; if it stays flat, PS-4 is moot.
//
// Every variant executes the same number of instructions per thread: a body of N instructions, repeated (total / N) times.
// Two mixes: `fma` = FFMA on 8 independent chains per thread; `dot` = DP4A on 8 chains (what the GEMMs mostly issue).
// Registers only (no memory), 2 CTAs of 256 threads per SM as the GEMMs, so latency is covered by 16 warps per SM.
//
// build: nvcc -O3 -std=c++17 -arch=sm_61 -Xcompiler -mno-avx -o target/ps/icache bench/kern/icache.cu
// sizes: cuobjdump -sass target/ps/icache | bench/kern/sass_loops.py icache_k   (the body sizes below are nominal)
// usage: icache [rounds=7] [clock MHz, for instructions per clock; default: the card's maximum]
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

template <bool DOT> __device__ __forceinline__ void op8(int (&v)[8], int a, int b) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if constexpr (DOT) asm volatile("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(v[i]) : "r"(a), "r"(b));
        else asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+r"(v[i]) : "r"(a), "r"(b));
    }
}
// N8 groups of 8 instructions, expanded by halves
template <int N8, bool DOT> __device__ __forceinline__ void body(int (&v)[8], int a, int b) {
    if constexpr (N8 == 1) op8<DOT>(v, a, b);
    else if constexpr (N8 > 1) {
        body<N8 / 2, DOT>(v, a, b);
        body<N8 - N8 / 2, DOT>(v, a, b);
    }
}
template <int N8, bool DOT>
__global__ void __launch_bounds__(256, 2) icache_k(int* out, int a, int b, int iters) {
    int v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = threadIdx.x * 7 + i;
#pragma unroll 1
    for (int it = 0; it < iters; ++it) body<N8, DOT>(v, a, b);
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s ^= v[i];
    if (s == 0x12345678) out[0] = s;  // keeps the chains alive; never true in practice
}

static float g_clk = 0.f;
static int g_sm = 0;
struct Row {
    const char* mix;
    int n;
    void (*run)(int* out, int iters);
    std::vector<float> ms;
};
template <int N8, bool DOT> static void launch(int* out, int iters) {
    icache_k<N8, DOT><<<g_sm * 2 * 4, 256>>>(out, DOT ? 0x01020304 : 0x3f7ffffe, DOT ? 0x04030201 : 0x33000000, iters);
}
int main(int argc, char** argv) {
    const int rounds = argc > 1 ? atoi(argv[1]) : 7;
    int dev = 0, mhz = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&g_sm, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaDeviceGetAttribute(&mhz, cudaDevAttrClockRate, dev));
    g_clk = argc > 2 ? atof(argv[2]) * 1e3f : (float) mhz;  // kHz
    int* out;
    CK(cudaMalloc(&out, 4));
    // instructions per body: 10.7 bytes each on Maxwell / Pascal (three 8-byte words + a control word), 16 on Volta and later
#define R(N8) {"fma", 8 * N8, launch<N8, false>, {}}, {"dot", 8 * N8, launch<N8, true>, {}}
    std::vector<Row> rows = {R(12), R(24), R(48), R(72), R(84), R(96), R(108), R(120), R(144), R(192), R(240), R(288), R(384), R(480), R(576), R(768), R(1152), R(1536)};
    const long total = 1536L * 8 * 24;
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int r = -1; r < rounds; ++r)
        for (size_t i = 0; i < rows.size(); ++i) {
            Row& q = rows[(i + (r + 1) * 5) % rows.size()];
            CK(cudaEventRecord(a));
            q.run(out, (int) (total / q.n));
            CK(cudaEventRecord(b));
            CK(cudaEventSynchronize(b));
            float ms;
            CK(cudaEventElapsedTime(&ms, a, b));
            if (r >= 0) q.ms.push_back(ms);
        }
    CK(cudaGetLastError());
    printf("%d SMs, %.0f MHz assumed; warp instructions per clock and SM (median of %d, interleaved)\n", g_sm, g_clk / 1e3f, rounds);
    printf("mix  instr/body  ~KB (Pascal)  ms       instr/clk/SM  vs the smallest body\n");
    for (const char* mix : {"fma", "dot"}) {
        float base = 0.f;
        for (Row& q : rows) {
            if (strcmp(q.mix, mix)) continue;
            std::sort(q.ms.begin(), q.ms.end());
            const float ms = q.ms[q.ms.size() / 2];
            const long it = total / q.n;
            const double ins = (double) it * (q.n + 3) * 8 * 2 * 4;  // warps per SM: 8 per CTA x 8 CTAs; + loop counter, compare, branch
            const double ipc = ins / (ms * 1e-3 * g_clk * 1e3);
            if (base == 0.f) base = (float) ipc;
            printf("%-4s %6d      %6.1f        %7.3f  %5.2f         %.3f\n", mix, q.n, q.n * 32.0 / 3 / 1024, ms, ipc, ipc / base);
        }
    }
    return 0;
}
