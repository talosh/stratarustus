// Q6R-1: empirical P5000 (GP104, sm_61) operand-delivery model, v2 of hwpeak.cu.
// Separates instruction throughput (many independent operations, many warps) from dependent load-to-use latency
// (one warp, one chain), and measures mixed streams (LDS / SHFL / LDG with DP4A), warp-count and ILP sweeps,
// vector widths, bank conflicts, broadcast and the shared-load address patterns of the production kernels.
// Rates are per SM per SM clock, with the SM clock measured (clock64 against events), not the nominal one.
//
// build: nvcc -O3 -std=c++17 -arch=sm_61 -o target/q6r/hwpeak2 bench/kern/hwpeak2.cu
// run:   CUDA_VISIBLE_DEVICES=0 target/q6r/hwpeak2 [filter]
// SASS:  cuobjdump -sass target/q6r/hwpeak2 | grep -E 'LDS|SHFL|LDG|IDP4A'
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static int g_sms = 0;
static double g_hz = 0;  // measured SM clock
static const char* g_filter = nullptr;

template <typename F> static float time_ms(F f, int reps = 5) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    f();
    CK(cudaDeviceSynchronize());
    float best = 1e9;
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(a);
        f();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float m;
        cudaEventElapsedTime(&m, a, b);
        best = std::min(best, m);
    }
    CK(cudaGetLastError());
    return best;
}

// ---- clock calibration: every block spins for N SM cycles
__global__ void k_spin(long long n, int* o) {
    const long long t0 = clock64();
    while (clock64() - t0 < n) {}
    if (threadIdx.x == 1000) o[0] = 1;
}

static bool want(const char* name) { return !g_filter || strstr(name, g_filter); }

// warp instructions per SM clock from a launch of `blocks` x `thr` threads, each issuing `per_thread` instructions
static void report_tp(const char* name, float ms, int blocks, int thr, double per_thread, const char* note = "") {
    const double warps = (double) blocks * thr / 32;
    const double wi = warps * per_thread / g_sms;           // warp instructions per SM
    const double cyc = ms * 1e-3 * g_hz;                    // SM cycles
    printf("  %-44s %7.3f warp-instr/clk/SM  (%6.1f lanes/clk)  %s\n", name, wi / cyc, 32 * wi / cyc, note);
}

// =====================================================================================================================
// 1. Shared-memory loads: throughput by vector width and address pattern
// =====================================================================================================================
enum Pat { CONSEC, BCAST, STR2, STR4, STR8, STR32, Q4, EXPPROD, EXPT, Q8, HALF16, MMQ, MMQW, TWO };
static const char* pat_name[] = {"32 consecutive", "broadcast (1 address)", "stride 2 words", "stride 4 words", "stride 8 words",
                                  "stride 32 words", "4 distinct consecutive vectors", "expert prod {0,4,32,36}",
                                  "expert transposed {0,4,8,12}", "8 distinct consecutive", "16 distinct consecutive", "mmq x rows",
                                  "mmq w rows (2 rows, 20-word pitch)", "2 distinct consecutive"};
template <int VEC, int PAT> __device__ __forceinline__ int lane_off(int l) {
    switch (PAT) {
    case CONSEC: return l * VEC;
    case BCAST: return 0;
    case STR2: return l * 2;
    case STR4: return l * 4;
    case STR8: return l * 8;
    case STR32: return l * 32;
    case Q4: return (l & 3) * VEC;
    case EXPPROD: { const int q = l & 3; return 32 * (q >> 1) + 4 * (q & 1); }
    case EXPT: return 4 * (l & 3);
    case Q8: return (l & 7) * VEC;
    case HALF16: return (l & 15) * VEC;
    case MMQ: return (l & 15) * 20 + 0;
    case MMQW: return (l >> 4) * 20;  // mmq weight tile: rows ty = 2w, 2w + 1 of a warp, 16 lanes each
    case TWO: return (l >> 4) * VEC;  // mmq_bench x tile: 16 rows of a padded [64][20]-word tile (KS/4 + 4)
    }
    return 0;
}
constexpr int SW = 2048;  // shared words per block (8 KiB: up to 8 blocks of 256 threads per SM)
template <int VEC, int PAT, int U>
__global__ void k_lds(int* o, int it, int sh) {
    __shared__ __align__(16) int s[SW];
    for (int i = threadIdx.x; i < SW; i += blockDim.x) s[i] = i * 2654435761u;
    __syncthreads();
    const int l = threadIdx.x & 31;
    const int lo = lane_off<VEC, PAT>(l);
    int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (int i = 0; i < it; ++i) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            // base: multiples of 64 words keep the bank pattern; & (SW - 1) keeps the low bits (banks) unchanged
            const int w = (((i * U + u) * 64 + (sh & 0xC0)) + lo) & (SW - 1);
            int v;
            if (VEC == 4) {
                const int4 x = *(const int4*) &s[w];
                v = x.x ^ x.y ^ x.z ^ x.w;
            } else if (VEC == 2) {
                const int2 x = *(const int2*) &s[w];
                v = x.x ^ x.y;
            } else {
                v = s[w];
            }
            if ((u & 3) == 0) acc0 += v; else if ((u & 3) == 1) acc1 += v; else if ((u & 3) == 2) acc2 += v; else acc3 += v;
        }
    }
    if ((acc0 ^ acc1 ^ acc2 ^ acc3) == 0x12345) o[0] = 1;
}
template <int VEC, int PAT> static void run_lds(int* o) {
    char name[96];
    snprintf(name, sizeof name, "LDS.%d %s", 32 * VEC, pat_name[PAT]);
    if (!want(name)) return;
    const int blocks = g_sms * 8, thr = 256, it = 2048, U = 8;
    const float ms = time_ms([&] { k_lds<VEC, PAT, U><<<blocks, thr>>>(o, it, 0); });
    report_tp(name, ms, blocks, thr, (double) it * U);
}

// =====================================================================================================================
// 2. Dependent latency (one warp, one chain), in SM cycles from clock64
// =====================================================================================================================
__global__ void k_lat_lds32(int* o, long long* cyc, int n) {
    __shared__ int s[1024];
    for (int i = threadIdx.x; i < 1024; i += 32) s[i] = (i + 33) & 1023;
    __syncwarp();
    int p = threadIdx.x;
    p = s[p];
    const long long t0 = clock64();
    for (int i = 0; i < n; ++i) p = s[p];
    const long long t1 = clock64();
    if (threadIdx.x == 0) cyc[0] = t1 - t0;
    if (p == -1) o[0] = p;
}
__global__ void k_lat_lds128(int* o, long long* cyc, int n) {
    __shared__ __align__(16) int4 s[256];
    for (int i = threadIdx.x; i < 256; i += 32) s[i] = make_int4((i + 9) & 255, i, i, i);
    __syncwarp();
    int p = threadIdx.x & 3;
    const long long t0 = clock64();
    for (int i = 0; i < n; ++i) {
        const int4 v = s[p];
        p = v.x;
    }
    const long long t1 = clock64();
    if (threadIdx.x == 0) cyc[0] = t1 - t0;
    if (p == -1) o[0] = p;
}
__global__ void k_lat_shfl(int* o, long long* cyc, int n) {
    int v = threadIdx.x;
    const int src = (threadIdx.x + 1) & 31;
    const long long t0 = clock64();
    for (int i = 0; i < n; ++i) v = __shfl_sync(0xffffffffu, v, src);
    const long long t1 = clock64();
    if (threadIdx.x == 0) cyc[0] = t1 - t0;
    if (v == -1) o[0] = v;
}
__global__ void k_lat_shfl_idx(int* o, long long* cyc, int n) {
    // the shuffled value selects the next source lane (an indexed exchange whose lane comes from data)
    int v = (threadIdx.x + 1) & 31;
    const long long t0 = clock64();
    for (int i = 0; i < n; ++i) v = __shfl_sync(0xffffffffu, v, v) ;
    const long long t1 = clock64();
    if (threadIdx.x == 0) cyc[0] = t1 - t0;
    if (v == -1) o[0] = v;
}
__global__ void k_lat_dp4a(int* o, long long* cyc, int n, int a) {
    int v = threadIdx.x;
    const long long t0 = clock64();
    for (int i = 0; i < n; ++i) v = __dp4a(v, a, v);
    const long long t1 = clock64();
    if (threadIdx.x == 0) cyc[0] = t1 - t0;
    if (v == 0x12345) o[0] = v;
}
__global__ void k_lat_ffma(int* o, long long* cyc, int n, float a) {
    float v = threadIdx.x;
    const long long t0 = clock64();
    for (int i = 0; i < n; ++i) v = fmaf(v, a, v);
    const long long t1 = clock64();
    if (threadIdx.x == 0) cyc[0] = t1 - t0;
    if (v == 1.2345f) o[0] = 1;
}
__global__ void k_lat_i2f(int* o, long long* cyc, int n) {
    int v = threadIdx.x;
    const long long t0 = clock64();
    for (int i = 0; i < n; ++i) v = (int) (float) v + 1;  // I2F + F2I chain (both conversions)
    const long long t1 = clock64();
    if (threadIdx.x == 0) cyc[0] = t1 - t0;
    if (v == 0x12345) o[0] = v;
}
// pointer chase through global memory: __ldg (read-only / texture path) or a plain load (L2 only by default on sm_61)
template <bool NC>
__global__ void k_lat_ldg(const int* __restrict__ a, int* o, long long* cyc, int n) {
    int p = 0;
    for (int i = 0; i < 4; ++i) p = NC ? __ldg(a + p) : a[p];  // warm
    p = 0;
    const long long t0 = clock64();
    for (int i = 0; i < n; ++i) p = NC ? __ldg(a + p) : *(volatile const int*) (a + p);
    const long long t1 = clock64();
    if (threadIdx.x == 0) cyc[0] = t1 - t0;
    if (p == -1) o[0] = p;
}

// =====================================================================================================================
// 3. Independent throughput of SHFL, LDG (L1 hit), DP4A with ILP / warp sweeps
// =====================================================================================================================
template <int U>
__global__ void k_shfl(int* o, int it) {
    int v[4] = {(int) threadIdx.x, 1, 2, 3};
    const int l = threadIdx.x & 31;
    for (int i = 0; i < it; ++i) {
#pragma unroll
        for (int u = 0; u < U; ++u) v[u & 3] += __shfl_sync(0xffffffffu, v[(u + 1) & 3], (l + u + i) & 31);
    }
    if ((v[0] ^ v[1] ^ v[2] ^ v[3]) == 0x12345) o[0] = 1;
}
// LDG through the read-only path, footprint `fp` int4s per block (L1/tex hits when small), VEC 1 or 4 words
template <int VEC, int U>
__global__ void k_ldg(const int* __restrict__ a, int* o, int it, int fp_mask) {
    const int l = threadIdx.x;
    int acc[4] = {0, 0, 0, 0};
    for (int i = 0; i < it; ++i) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int idx = ((i * U + u) * 32 + l) & fp_mask;
            if (VEC == 4) {
                const int4 x = __ldg((const int4*) a + idx);
                acc[u & 3] += x.x ^ x.y ^ x.z ^ x.w;
            } else {
                acc[u & 3] += __ldg(a + idx);
            }
        }
    }
    if ((acc[0] ^ acc[1] ^ acc[2] ^ acc[3]) == 0x12345) o[0] = 1;
}
template <int CH>
__global__ void k_dp4a_ilp(int* o, int it, int a) {
    int v[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) v[c] = threadIdx.x + c;
    for (int i = 0; i < it; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int c = 0; c < CH; ++c) v[c] = __dp4a(v[c], a, v[c]);
    int s = 0;
#pragma unroll
    for (int c = 0; c < CH; ++c) s += v[c];
    if (s == 0x12345) o[0] = s;
}

// =====================================================================================================================
// 4. Mixed streams: per iteration NL loads (LDS.128 / LDS.32 / SHFL / LDG.128) whose values feed ND DP4A each
//    (the GEMM shape: a loaded operand reused ND times) over 8 independent accumulator chains
// =====================================================================================================================
enum Src { S_LDS128, S_LDS32, S_SHFL, S_LDG128, S_NONE };
template <int SRC, int NL, int ND>
__global__ void k_mix(const int* __restrict__ g, int* o, int it, int wsel) {
    __shared__ __align__(16) int s[SW];
    for (int i = threadIdx.x; i < SW; i += blockDim.x) s[i] = i * 2654435761u;
    __syncthreads();
    const int l = threadIdx.x & 31;
    int acc[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[c] = c;
    int w[4] = {wsel, wsel * 3, wsel * 5, wsel * 7};  // weights in registers
    int carry = l;
    for (int i = 0; i < it; ++i) {
#pragma unroll
        for (int n = 0; n < NL; ++n) {
            int4 x;
            const int base = ((i * NL + n) * 64) & (SW - 1);
            if (SRC == S_LDS128) x = *(const int4*) &s[(base + 4 * (l & 3)) & (SW - 1)];
            else if (SRC == S_LDS32) { const int v = s[(base + l) & (SW - 1)]; x = make_int4(v, v, v, v); }
            else if (SRC == S_SHFL) { const int v = __shfl_sync(0xffffffffu, carry, (l + i + n) & 31); x = make_int4(v, v ^ 1, v ^ 2, v ^ 3); }
            else if (SRC == S_LDG128) x = __ldg((const int4*) g + (((i * NL + n) * 32 + l) & 1023));
            else x = make_int4(carry, carry + 1, carry + 2, carry + 3);
            const int xs[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int d = 0; d < ND; ++d) acc[d & 7] = __dp4a(w[d & 3], xs[d & 3], acc[d & 7]);
            if (SRC == S_SHFL || SRC == S_NONE) carry ^= acc[n & 7];
        }
    }
    int sum = 0;
#pragma unroll
    for (int c = 0; c < 8; ++c) sum += acc[c];
    if (sum == 0x12345) o[0] = sum;
}
template <int SRC, int NL, int ND> static void run_mix(const char* src, const int* g, int* o, int blocks_per_sm = 8, int thr = 256) {
    char name[96];
    snprintf(name, sizeof name, "mix %s x%d : %d DP4A, %d warps/SM", src, NL, ND, blocks_per_sm * thr / 32);
    if (!want(name)) return;
    const int blocks = g_sms * blocks_per_sm, it = 1024;
    const float ms = time_ms([&] { k_mix<SRC, NL, ND><<<blocks, thr>>>(g, o, it, 3); });
    const double warps = (double) blocks * thr / 32 / g_sms, cyc = ms * 1e-3 * g_hz;
    const double dp = warps * it * ND / cyc, ld = warps * it * NL / cyc;
    printf("  %-44s DP4A %5.1f lanes/clk (%4.1f%% of 128)  loads %6.3f warp-instr/clk\n", name, 32 * dp, 100 * 32 * dp / 128, ld);
}

int main(int argc, char** argv) {
    if (argc > 1) g_filter = argv[1];
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    g_sms = p.multiProcessorCount;
    int *o;
    long long* dc;
    CK(cudaMalloc(&o, 64));
    CK(cudaMalloc(&dc, 64));
    {
        const long long n = 50000000;  // ~29 ms at 1.7 GHz
        const float ms = time_ms([&] { k_spin<<<g_sms, 32>>>(n, o); }, 3);
        g_hz = n / (ms * 1e-3);
    }
    printf("%s, %d SMs, measured SM clock %.0f MHz, smem/SM %zu KiB, regs/SM %d\n", p.name, g_sms, g_hz / 1e6, p.sharedMemPerMultiprocessor >> 10,
           p.regsPerMultiprocessor);

    printf("\n[1] shared loads, throughput (8 blocks x 256 threads per SM, 8 independent loads per iteration)\n");
    run_lds<1, CONSEC>(o); run_lds<1, BCAST>(o); run_lds<1, STR2>(o); run_lds<1, STR4>(o); run_lds<1, STR8>(o); run_lds<1, STR32>(o);
    run_lds<2, CONSEC>(o); run_lds<2, BCAST>(o); run_lds<2, HALF16>(o); run_lds<2, Q8>(o); run_lds<2, STR4>(o);
    run_lds<4, CONSEC>(o); run_lds<4, BCAST>(o); run_lds<4, Q4>(o); run_lds<4, Q8>(o); run_lds<4, HALF16>(o);
    run_lds<4, EXPPROD>(o); run_lds<4, EXPT>(o); run_lds<4, STR8>(o); run_lds<4, MMQ>(o); run_lds<4, MMQW>(o); run_lds<4, TWO>(o);

    printf("\n[2] dependent latency (one warp, one chain), SM cycles per operation\n");
    auto L = [&](const char* name, int n, auto f) {
        if (!want(name)) return;
        f(n);
        CK(cudaDeviceSynchronize());
        long long c;
        CK(cudaMemcpy(&c, dc, 8, cudaMemcpyDeviceToHost));
        printf("  %-44s %6.1f cycles\n", name, (double) c / n);
    };
    const int n = 4096;
    L("LDS.32 load-to-use", n, [&](int n) { k_lat_lds32<<<1, 32>>>(o, dc, n); });
    L("LDS.128 load-to-use", n, [&](int n) { k_lat_lds128<<<1, 32>>>(o, dc, n); });
    L("SHFL.IDX (constant lane)", n, [&](int n) { k_lat_shfl<<<1, 32>>>(o, dc, n); });
    L("SHFL.IDX (data-dependent lane)", n, [&](int n) { k_lat_shfl_idx<<<1, 32>>>(o, dc, n); });
    L("IDP4A dependent", n, [&](int n) { k_lat_dp4a<<<1, 32>>>(o, dc, n, 3); });
    L("FFMA dependent", n, [&](int n) { k_lat_ffma<<<1, 32>>>(o, dc, n, 1.0001f); });
    L("I2F + F2I + IADD chain", n, [&](int n) { k_lat_i2f<<<1, 32>>>(o, dc, n); });
    {
        // chase arrays: stride 33 words in 1024 words (L1 / tex), 256 Ki words (L2), 64 Mi words (DRAM, 64 KiB strides)
        auto chase = [&](size_t words, size_t stride) {
            std::vector<int> h(words);
            for (size_t i = 0; i < words; ++i) h[i] = (int) ((i + stride) % words);
            int* d;
            CK(cudaMalloc(&d, words * 4));
            CK(cudaMemcpy(d, h.data(), words * 4, cudaMemcpyHostToDevice));
            return d;
        };
        int* a1 = chase(1024, 33);
        int* a2 = chase(256 << 10, 1031);
        int* a3 = chase(64 << 20, (16 << 10) + 7);
        L("LDG __ldg, L1/tex hit (4 KiB)", 2048, [&](int n) { k_lat_ldg<true><<<1, 32>>>(a1, o, dc, n); });
        L("LDG plain, L2 hit (4 KiB)", 2048, [&](int n) { k_lat_ldg<false><<<1, 32>>>(a1, o, dc, n); });
        L("LDG __ldg, 1 MiB (L2 hit, tex miss)", 2048, [&](int n) { k_lat_ldg<true><<<1, 32>>>(a2, o, dc, n); });
        L("LDG __ldg, 256 MiB (DRAM)", 1024, [&](int n) { k_lat_ldg<true><<<1, 32>>>(a3, o, dc, n); });
        cudaFree(a1); cudaFree(a2); cudaFree(a3);
    }

    printf("\n[3] independent throughput\n");
    {
        const int blocks = g_sms * 8, thr = 256, it = 2048;
        if (want("SHFL.IDX independent")) report_tp("SHFL.IDX independent", time_ms([&] { k_shfl<8><<<blocks, thr>>>(o, it); }), blocks, thr, it * 8.0);
        int* g;
        CK(cudaMalloc(&g, 64 << 20));
        CK(cudaMemset(g, 1, 64 << 20));
        if (want("LDG.32 __ldg, 4 KiB footprint (L1 hit)"))
            report_tp("LDG.32 __ldg, 4 KiB footprint (L1 hit)", time_ms([&] { k_ldg<1, 8><<<blocks, thr>>>(g, o, it, 1023); }), blocks, thr, it * 8.0);
        if (want("LDG.128 __ldg, 16 KiB footprint (L1 hit)"))
            report_tp("LDG.128 __ldg, 16 KiB footprint (L1 hit)", time_ms([&] { k_ldg<4, 8><<<blocks, thr>>>(g, o, it, 1023); }), blocks, thr, it * 8.0);
        if (want("LDG.128 __ldg, 1 MiB footprint (L2)"))
            report_tp("LDG.128 __ldg, 1 MiB footprint (L2)", time_ms([&] { k_ldg<4, 8><<<blocks, thr>>>(g, o, it, (1 << 16) - 1); }), blocks, thr, it * 8.0);
        printf("  IDP4A by independent chains per thread and warps per SM (lanes/clk/SM; peak 128):\n");
        for (int wps : {4, 8, 16, 32, 64}) {
            printf("    %2d warps/SM:", wps);
            const int b = g_sms * (wps >= 8 ? wps / 8 : 1), t = wps >= 8 ? 256 : wps * 32, it2 = 1024;
            auto one = [&](auto kern, int ch) {
                const float ms = time_ms([&] { kern<<<b, t>>>(o, it2, 3); });
                const double wi = (double) b * t / 32 / g_sms * it2 * 8 * ch, cyc = ms * 1e-3 * g_hz;
                printf("  %d ch %5.1f", ch, 32 * wi / cyc);
            };
            one(k_dp4a_ilp<1>, 1); one(k_dp4a_ilp<2>, 2); one(k_dp4a_ilp<4>, 4); one(k_dp4a_ilp<8>, 8);
            printf("\n");
        }
        printf("\n[4] mixed streams: loaded operand feeding ND DP4A (8 accumulator chains)\n");
        run_mix<S_NONE, 1, 16>("none", g, o);
        for (int nd : {4, 8, 16, 32}) {
            switch (nd) {
            case 4: run_mix<S_LDS128, 1, 4>("LDS.128", g, o); run_mix<S_LDS32, 1, 4>("LDS.32", g, o); run_mix<S_SHFL, 1, 4>("SHFL", g, o); run_mix<S_LDG128, 1, 4>("LDG.128 L1", g, o); break;
            case 8: run_mix<S_LDS128, 1, 8>("LDS.128", g, o); run_mix<S_LDS32, 1, 8>("LDS.32", g, o); run_mix<S_SHFL, 1, 8>("SHFL", g, o); run_mix<S_LDG128, 1, 8>("LDG.128 L1", g, o); break;
            case 16: run_mix<S_LDS128, 1, 16>("LDS.128", g, o); run_mix<S_LDS32, 1, 16>("LDS.32", g, o); run_mix<S_SHFL, 1, 16>("SHFL", g, o); run_mix<S_LDG128, 1, 16>("LDG.128 L1", g, o); break;
            case 32: run_mix<S_LDS128, 1, 32>("LDS.128", g, o); run_mix<S_LDS32, 1, 32>("LDS.32", g, o); run_mix<S_SHFL, 1, 32>("SHFL", g, o); run_mix<S_LDG128, 1, 32>("LDG.128 L1", g, o); break;
            }
        }
        printf("  warps per SM with LDS.128 x1 : 16 DP4A:\n");
        run_mix<S_LDS128, 1, 16>("LDS.128", g, o, 1, 256);
        run_mix<S_LDS128, 1, 16>("LDS.128", g, o, 2, 256);
        run_mix<S_LDS128, 1, 16>("LDS.128", g, o, 4, 256);
        run_mix<S_LDS128, 1, 16>("LDS.128", g, o, 6, 256);
        cudaFree(g);
    }
    return 0;
}
