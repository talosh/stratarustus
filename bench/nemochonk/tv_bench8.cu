// 8-bit main matrices, each launch another matrix (no help from L2), engine's kernels against variants with an exponent per 32 activations. tv_bench8 [rounds]
// from: A main matrix times 1..4 rows on Turing's tensor cores, sign + 7 bits of mantissa and EB = 4, 3, 2 bits of exponent (code 0: gradual underflow, as f16 itself does),
// one exponent per 32 activations; against the engine's mv_k. tv_bench3 [rounds]
#include "../../crates/wm-cuda/kernels/nemo.cu"
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#define F __device__ __forceinline__
F void tmma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
F uint32_t f2(float a, float b) { return (uint32_t) __half_as_ushort(__float2half_rn(a)) | (uint32_t) __half_as_ushort(__float2half_rn(b)) << 16; }
F uint32_t mv_sh(uint32_t v, int d) { return d >= 0 ? v << d : v >> -d; }
constexpr int KM = 3072;
extern "C" int nemo_matvec8(const uint32_t* w, const uint8_t* sc, const float* x, float* y, int rows, int k, int t, uint32_t base, int round, void* s);
F float sc8(uint32_t c, uint32_t base) { return __uint_as_float(((c & 255u) << 20) + base); }
template <int T, int B, int S> __global__ void t8_k(const uint4* __restrict__ w, const uint16_t* __restrict__ s, const float* __restrict__ x, float* __restrict__ y, int rows, int k, uint32_t base, int round) {
    __shared__ __align__(16) uint32_t xs[T * KM / 2];
    __shared__ float xe[KM / 32][T], xg[KM / 32][T], red[S > 1 ? B * (S - 1) : 1][32][4];
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, G = k / 32, q = lane & 3;
#pragma unroll
    for (int t = 0; t < T; ++t)
        for (int g = wid * 8 + (lane >> 2); g < G; g += B * S * 8) {
            const float2* p = (const float2*) x + (size_t) t * (k / 2) + g * 16 + q;
            float2 u[4]; uint32_t m = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) { u[j] = p[4 * j]; m = max(m, max(__float_as_uint(u[j].x) & 0x7fffffffu, __float_as_uint(u[j].y) & 0x7fffffffu)); }
            m = max(m, __shfl_xor_sync(0xffffffffu, m, 1)); m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
            const uint32_t up = min(268u - (m >> 23), 254u); const float d = __uint_as_float(up << 23);
            uint32_t h[4]; float v = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) { h[j] = f2(u[j].x * d, u[j].y * d); v += __half2float(__ushort_as_half((unsigned short) h[j])) + __half2float(__ushort_as_half((unsigned short) (h[j] >> 16))); }
            *(uint4*) &xs[t * (k / 2) + g * 16 + q * 4] = make_uint4(h[0], h[1], h[2], h[3]);
            v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (q == 0) { xe[g][t] = __uint_as_float((254u - up) << 23); xg[g][t] = -1152.f * v; }
        }
    __syncthreads();
    const int band = blockIdx.x * B + wid / S, part = wid % S, g = lane >> 2; float o[4] = {};
    if (band * 16 < rows) {
        const int from = part * (G / S), to = from + G / S, t0 = min(2 * q, T - 1), t1 = min(2 * q + 1, T - 1);
        const uint4* wp = w + (size_t) band * G * 32 + lane; const uint16_t* sp = s + (size_t) band * 8 * G + g * G; const uint32_t* xp = xs + (g < T ? g : 0) * (k / 2) + q * 4;
        uint4 wn[4]; uint2 sn;
#pragma unroll
        for (int i = 0; i < 4; ++i) wn[i] = wp[(size_t) (from + i) * 32];
        sn = *(const uint2*) (sp + from);
        for (int c = from; c < to; c += 4) {
            const uint4 wc[4] = {wn[0], wn[1], wn[2], wn[3]}; const uint2 sc = sn;
            if (c + 4 < to) {
#pragma unroll
                for (int i = 0; i < 4; ++i) wn[i] = wp[(size_t) (c + 4 + i) * 32];
                sn = *(const uint2*) (sp + c + 4);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint4 b = make_uint4(0, 0, 0, 0); if (g < T) b = *(const uint4*) (xp + (c + i) * 16);
                const uint32_t v[4] = {wc[i].x, wc[i].y, wc[i].z, wc[i].w}, bb[4] = {b.x, b.y, b.z, b.w};
                float a[4]; a[0] = a[2] = xg[c + i][t0], a[1] = a[3] = xg[c + i][t1];
#pragma unroll
                for (int j = 0; j < 4; ++j) tmma(a, (v[j] & 0x00ff00ffu) | 0x64006400u, ((v[j] >> 8) & 0x00ff00ffu) | 0x64006400u, bb[j]);
                const uint32_t z = (i < 2 ? sc.x : sc.y) >> (16 * (i & 1)); const float s0 = sc8(z, base), s1 = sc8(z >> 8, base), f0 = xe[c + i][t0], f1 = xe[c + i][t1];
                o[0] = fmaf(a[0] * s0, f0, o[0]), o[1] = fmaf(a[1] * s0, f1, o[1]), o[2] = fmaf(a[2] * s1, f0, o[2]), o[3] = fmaf(a[3] * s1, f1, o[3]);
            }
        }
    }
    if (S > 1) {
        if (part)
#pragma unroll
            for (int i = 0; i < 4; ++i) red[wid / S * (S - 1) + part - 1][lane][i] = o[i];
        __syncthreads(); if (part) return;
#pragma unroll
        for (int p = 0; p < S - 1; ++p)
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] += red[wid / S * (S - 1) + p][lane][i];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) { const int t = 2 * q + (i & 1), r = band * 16 + g + (i >> 1) * 8; if (t < T && r < rows) y[(size_t) t * rows + r] = round ? bf(o[i]) : o[i]; }
}
typedef void (*Go)(const void*, const void*, const float*, float*, int, int);
template <int T, int B, int S> static void go(const void* w, const void* s, const float* x, float* y, int rows, int k) { t8_k<T, B, S><<<(rows + 16 * B - 1) / (16 * B), B * S * 32>>>((const uint4*) w, (const uint16_t*) s, x, y, rows, k, 100u << 23, 1); }
#define V(T) {go<T, 4, 2>, go<T, 2, 2>, go<T, 2, 4>, go<T, 1, 4>, go<T, 1, 2>, go<T, 4, 1>, go<T, 1, 8>}
static Go tab[3][7] = {V(1), V(2), V(3)};
static const char* vn[7] = {"4 x 2", "2 x 2", "2 x 4", "1 x 4", "1 x 2", "4 x 1", "1 x 8"};
int main(int c, char** av) {
    const int rounds = c > 1 ? atoi(av[1]) : 3; cudaDeviceProp dp; cudaGetDeviceProperties(&dp, 0); printf("%s, %d SMs\n", dp.name, dp.multiProcessorCount);
    struct Sh { int rows, k, per; const char* n; } sh[] = {{9264, 3072, 32, "gdp in"}, {3072, 768, 61, "gdp out, lat up"}, {2048, 3072, 38, "up"}, {3072, 2048, 38, "down"}, {768, 3072, 30, "lat down"}, {512, 3072, 30, "router"}, {6144, 3072, 4, "dense up"}, {131072, 3072, 1, "head"}};
    const size_t pool = (size_t) 1700 << 20; char* w; float *x, *y; if (cudaMalloc(&w, pool)) return puts("no memory"), 1; cudaMalloc(&x, 3072 * 16); cudaMalloc(&y, 131072 * 16); cudaMemset(w, 0x5a, pool);
    { std::vector<float> h(3072 * 4); srand(3); for (auto& v : h) v = rand() / (float) RAND_MAX - 0.5f; cudaMemcpy(x, h.data(), h.size() * 4, cudaMemcpyHostToDevice); }
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); printf("us a launch     "); for (auto& h : sh) printf("| %-15s", h.n); puts("| ms a window");
    for (int kd = -2; kd < 7; ++kd) for (int T : {1, 3}) {
        double tot = 0; printf("%-14s %d", kd == -2 ? "engine, 12" : kd < 0 ? "engine, 8" : vn[kd], T);
        for (auto& h : sh) { std::vector<float> z; const size_t bytes = ((size_t) h.rows * h.k * (kd == -2 ? 25 : 17) / 16 * (kd == -2 ? 1 : 1) + 4095) / 4096 * 4096; const int rep = std::max(3, (int) std::min<size_t>(300, pool / bytes)); size_t at = 0;
            const size_t wb = (size_t) h.rows * h.k / 2 * (kd == -2 ? 3 : 2); const int v = kd >= 0 && h.k / 32 % (4 * (kd == 0 || kd == 1 || kd == 4 ? 2 : kd == 5 ? 1 : kd == 6 ? 8 : 4)) ? 1 : kd;
            for (int r = -1; r < rounds; ++r) { cudaEventRecord(a); for (int i = 0; i < rep; ++i) { if (at + bytes > pool) at = 0; const char* W = w + at; at += bytes;
                    if (kd == -2) nemo_matvec((const uint32_t*) W, (const uint8_t*) W + wb, x, y, h.rows, h.k, T, 1, 0); else if (kd == -1) nemo_matvec8((const uint32_t*) W, (const uint8_t*) W + wb, x, y, h.rows, h.k, T, 100u << 23, 1, 0); else tab[T - 1][v](W, W + wb, x, y, h.rows, h.k); }
                cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); if (r >= 0) z.push_back(ms * 1e3 / rep); }
            std::sort(z.begin(), z.end()); tot += z[z.size() / 2] * h.per / 1e3; printf("| %-15.1f", z[z.size() / 2]); }
        printf("| %.2f\n", tot);
    }
    printf("last error %d\n", (int) cudaGetLastError());
}
