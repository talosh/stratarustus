// NM66: 8-bit main matrices times 1..8 rows whose inputs lie prepared in VRAM: bands a block (B), warps a band (S), groups asked for ahead (A), against the engine's kernels.
// Every launch takes another matrix, as a reply window does. mvn_bench [T ..]
#include "../../stratarustus-nemo/crates/wm-cuda/kernels/nemo_chunk.cu"
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>
// FEW: at most four rows, so half the lanes have no inputs to load
template <int S, int P, bool FEW, int A>
__global__ void __launch_bounds__(S * 32) mvp_k(const uint4* __restrict__ w, const uint16_t* __restrict__ s, const uint4* __restrict__ x, const float4* __restrict__ e, float* __restrict__ y,
                                                int rows, int k, int t, uint32_t base, int round) {
    __shared__ float red[S - 1][32][P * 4];
    const int lane = threadIdx.x & 31, part = threadIdx.x >> 5, G = k / 32, q = lane & 3, g = lane >> 2, band = blockIdx.x;
    float o[P][4] = {};
    const int from = G / 2 * part / S * 2, to = G / 2 * (part + 1) / S * 2;
    const uint4* wp = w + (size_t) band * G * 32 + lane;
    const uint16_t* sp = s + (size_t) band * 8 * G + g * G;
    for (int c = from; c < to; c += A) {
        uint4 v[A], b[P][A];
        float4 f[P][A];
        uint32_t h[A / 2];
#pragma unroll
        for (int i = 0; i < A; ++i) {
            if (c + i < to) v[i] = wp[(size_t) (c + i) * 32];
#pragma unroll
            for (int p = 0; p < P; ++p) {
                b[p][i] = make_uint4(0, 0, 0, 0);
                if (c + i < to) {
                    if (!FEW || g < 4) b[p][i] = x[(size_t) (p * G + c + i) * 32 + lane];
                    f[p][i] = e[(size_t) (p * G + c + i) * 4 + q];
                }
            }
            if (i % 2 == 0 && c + i < to) h[i / 2] = *(const uint32_t*) (sp + c + i);
        }
#pragma unroll
        for (int i = 0; i < A; ++i) {
            if (c + i >= to) break;
            const uint32_t u[4] = {v[i].x, v[i].y, v[i].z, v[i].w}, hh = h[i / 2] >> (16 * (i & 1));
            const float s0 = scale8(hh, base), s1 = scale8(hh >> 8, base);
#pragma unroll
            for (int p = 0; p < P; ++p) {
                const uint32_t d[4] = {b[p][i].x, b[p][i].y, b[p][i].z, b[p][i].w};
                const float4 m = f[p][i];
                float a[4] = {m.z, m.w, m.z, m.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) mma1(a, (u[j] & 0x00ff00ffu) | 0x64006400u, ((u[j] >> 8) & 0x00ff00ffu) | 0x64006400u, d[j]);
                o[p][0] = fmaf(a[0] * s0, m.x, o[p][0]), o[p][1] = fmaf(a[1] * s0, m.y, o[p][1]), o[p][2] = fmaf(a[2] * s1, m.x, o[p][2]), o[p][3] = fmaf(a[3] * s1, m.y, o[p][3]);
            }
        }
    }
    if (part)
#pragma unroll
        for (int i = 0; i < P * 4; ++i) red[part - 1][lane][i] = o[i >> 2][i & 3];
    __syncthreads();
    if (part) return;
#pragma unroll
    for (int p = 0; p < S - 1; ++p)
#pragma unroll
        for (int i = 0; i < P * 4; ++i) o[i >> 2][i & 3] += red[p][lane][i];
#pragma unroll
    for (int i = 0; i < P * 4; ++i) {
        const int u = (i >> 2) * 8 + 2 * q + (i & 1), r = band * 16 + g + ((i >> 1) & 1) * 8;
        if (u < t && r < rows) y[(size_t) u * rows + r] = round ? bf(o[i >> 2][i & 3]) : o[i >> 2][i & 3];
    }
}
struct Var { const char* name; void (*go)(const uint4*, const uint16_t*, const uint4*, const float4*, float*, int, int, int, uint32_t, cudaStream_t); };
template <int S, int A> void go(const uint4* w, const uint16_t* s, const uint4* x, const float4* e, float* y, int rows, int k, int t, uint32_t base, cudaStream_t st) {
    const int n = (rows + 15) / 16;
    if (t <= 4) mvp_k<S, 1, true, A><<<n, S * 32, 0, st>>>(w, s, x, e, y, rows, k, t, base, 1);
    else if (t <= 8) mvp_k<S, 1, false, A><<<n, S * 32, 0, st>>>(w, s, x, e, y, rows, k, t, base, 1);
    else mvp_k<S, 2, false, A><<<n, S * 32, 0, st>>>(w, s, x, e, y, rows, k, t, base, 1);
}
#define V(S, A) {#S " warps, " #A " at once", go<S, A>}
int main(int argc, char** argv) {
    cudaDeviceProp dp; cudaGetDeviceProperties(&dp, 0); printf("%s, %d SMs\n", dp.name, dp.multiProcessorCount);
    struct Sh { int rows, k, per; const char* n; } sh[] = {{9264, 3072, 32, "gdp in"}, {3072, 768, 60, "gdp out,lat up"}, {2048, 3072, 36, "ffn up"}, {3072, 2048, 36, "ffn down"},
        {512, 3072, 28, "gate"}, {768, 3072, 28, "lat down"}, {1280, 3072, 0, "both"}, {6144, 3072, 4, "dense up"}, {3072, 6144, 4, "dense down"}, {640, 3072, 8, "kv"}};
    const size_t pool = (size_t) 1700 << 20; char* w; float *x, *y; uint32_t* tmp;
    if (cudaMalloc(&w, pool)) return puts("no memory"), 1;
    cudaMalloc(&x, 6144 * 16 * 4); cudaMalloc(&y, 9280 * 16 * 4); cudaMalloc(&tmp, 16 * (6144 / 2 + 6144 / 16) * 4); cudaMemset(w, 0x5a, pool);
    { std::vector<float> h(6144 * 16); srand(3); for (auto& v : h) v = rand() / (float) RAND_MAX - 0.5f; cudaMemcpy(x, h.data(), h.size() * 4, cudaMemcpyHostToDevice); }
    const Var vs[] = {V(8, 2), V(12, 2), V(16, 2), V(6, 2), V(4, 2)};
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); cudaStream_t st; cudaStreamCreate(&st);
    std::vector<int> Ts; for (int i = 1; i < argc; ++i) Ts.push_back(atoi(argv[i])); if (Ts.empty()) Ts = {3};
    for (int T : Ts) {
        printf("%d rows, us a launch", T); for (auto& h : sh) printf("| %-14s", h.n); puts("| ms a window");
        for (int v = -2; v < (int) (sizeof vs / sizeof *vs); ++v) {
            double tot = 0; printf("%-20s", v == -2 ? "engine" : v == -1 ? "engine, wide" : vs[v].name);
            for (auto& h : sh) {
                std::vector<float> z; const size_t bytes = ((size_t) h.rows * h.k * 33 / 32 + 4095) / 4096 * 4096, wb = (size_t) h.rows * h.k; const int rep = 60; size_t at = 0;
                float* e = (float*) (tmp + (size_t) (T + 7) / 8 * 8 * (h.k / 2));
                prep8_k<<<(T + 7) / 8 * 8, 256, 0, st>>>(x, (uint4*) tmp, e, nullptr, 1152.f, h.k, T);
                for (int r = -1; r < 5; ++r) {
                    cudaEventRecord(a, st);
                    for (int i = 0; i < rep; ++i) {
                        if (at + bytes > pool) at = 0;
                        const char* W = w + at; at += bytes;
                        const uint8_t* sc = (const uint8_t*) W + wb;
                        if (v == -2) nemo_matvec8((const uint32_t*) W, sc, x, y, h.rows, h.k, T, 0x3a000000, 1, st);
                        else if (v == -1) nemo_matvec8w((const uint32_t*) W, sc, x, y, h.rows, h.k, T, 0x3a000000, 1, tmp, st);
                        else vs[v].go((const uint4*) W, (const uint16_t*) sc, (const uint4*) tmp, (const float4*) e, y, h.rows, h.k, T, 0x3a000000, st);
                    }
                    cudaEventRecord(b, st); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); if (r >= 0) z.push_back(ms * 1e3 / rep);
                }
                std::sort(z.begin(), z.end()); tot += z[z.size() / 2] * h.per / 1e3; printf("| %-14.1f", z[z.size() / 2]); fflush(stdout);
            }
            printf("| %.2f\n", tot);
        }
    }
    printf("last error %d\n", (int) cudaGetLastError());
}
