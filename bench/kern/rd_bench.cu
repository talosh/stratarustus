// T030 / T091: read reuse in the expert and SwiGLU tensor-core kernels against production's, bitwise and timed.
// Includes tc.cuh alone (not prefill.cu), so a build takes seconds. The clock moves between runs: base, variant, base in one
// go, and the ratio uses the mean of the two bases (wr_bench.cu's method).
// build (PART=1|2|3: which gate_up set): nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -mno-avx [-DONLY=1|2|3] -o target/rd_bench bench/kern/rd_bench.cu
// run:   [SEED=n] CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 target/rd_bench [rows ...]
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <random>
#include <vector>
#ifndef ONLY
#define ONLY 0
#endif
namespace {
__device__ __forceinline__ float silu(float v) { return v / (1.f + __expf(-v)); }
__device__ __forceinline__ float i2f(int v) { return __int_as_float(0x4B400000 + v) - 12582912.f; }
constexpr int QKK = 256, GB8 = 1680, Q6R_S = 128;
__device__ __forceinline__ const uint8_t* q6s_blk(const uint8_t* base, size_t gi) { return base + (gi >> 3) * GB8 + (gi & 7) * 208; }
#include "../../crates/wm-cuda/kernels/tc.cuh"
#include "tc_rd.cuh"
}  // namespace
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
#ifndef PART
#define PART 1
#endif
static uint64_t s_ = 88172645463325252ull;
static uint64_t rnd() { s_ ^= s_ << 13, s_ ^= s_ >> 7, s_ ^= s_ << 17; return s_; }
template <class T> static T* up(const std::vector<T>& h) {
    T* d; CK(cudaMalloc(&d, h.size() * sizeof(T))); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d;
}
template <class F> static double med(F f, int n = 11) {
    std::vector<float> v;
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < n; ++i) { cudaEventRecord(a); f(); cudaEventRecord(b); CK(cudaEventSynchronize(b)); float ms; cudaEventElapsedTime(&ms, a, b); v.push_back(ms); }
    cudaEventDestroy(a), cudaEventDestroy(b);
    std::sort(v.begin(), v.end()); return v[n / 2];
}
static std::vector<float> h0, h1;
template <class B, class F> static void cmp(const char* what, const char* n, int t, B base, F f, float* y0, float* y1, size_t ny) {
    CK(cudaMemset(y0, 0, ny * 4)); CK(cudaMemset(y1, 0xff, ny * 4));
    const double a = med(base), b = med(f), c = med(base);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    h0.resize(ny), h1.resize(ny);
    CK(cudaMemcpy(h0.data(), y0, ny * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h1.data(), y1, ny * 4, cudaMemcpyDeviceToHost));
    printf("%-8s T %4d %-24s base %7.3f / %7.3f  this %7.3f ms  x%.3f  %s\n", what, t, n, a, c, b, (a + c) / 2 / b, memcmp(h0.data(), h1.data(), ny * 4) ? "DIFF" : "bitwise");
    fflush(stdout);
}
int main(int argc, char** argv) {
    std::vector<int> ts;
    for (int i = 1; i < argc; ++i) ts.push_back(atoi(argv[i]));
    if (ts.empty()) ts = {64, 128, 256, 512, 1024, 2048};
    if (const char* e = getenv("SEED")) s_ ^= strtoull(e, nullptr, 0) * 0x9E3779B97F4A7C15ull;
#if ONLY == 0 || ONLY == 1
    {   // shared-expert SwiGLU 1024 x 2048 (planar Q8)
        const int rows = 1024, k = 2048, nb = k / 32;
        auto mk = [&] { std::vector<uint8_t> w((size_t) rows * k + (size_t) rows * nb * 2); for (size_t i = 0; i < (size_t) rows * k; ++i) w[i] = (uint8_t) (int8_t) ((int) (rnd() % 255) - 127);
            for (size_t i = 0; i < (size_t) rows * nb; ++i) ((uint16_t*) (w.data() + (size_t) rows * k))[i] = 0x1000 + rnd() % 0x0800; return up(w); };
        uint8_t *w = mk(), *u = mk();
        for (int t : ts) {
            std::vector<int8_t> x((size_t) t * k); for (auto& v : x) v = (int) (rnd() % 255) - 127;
            std::vector<float> xd((size_t) t * nb); for (auto& v : xd) v = (rnd() % 1000 + 1) * 1e-5f;
            int8_t* dx = up(x); float *dd = up(xd), *y0, *y1; const size_t ny = (size_t) t * rows;
            CK(cudaMalloc(&y0, ny * 4)); CK(cudaMalloc(&y1, ny * 4));
            const dim3 gr((t + 63) / 64, (rows + 63) / 64);
            auto base = [&] { mmq_tc_k<true><<<gr, 256>>>(w, u, dx, dd, y0, rows, k, t); };
            cmp("swiglu", "NG2 NJ8 64x64 2/SM", t, base, [&] { mmq_rs_k<2, 8, 64, 2><<<gr, (wr_th<2, 8, 64>)>>>(w, u, dx, dd, y1, rows, k, t); }, y0, y1, ny);
            const dim3 g2((t + 63) / 64, (rows + 127) / 128);
            cmp("swiglu", "NG2 NJ8 128x64 1/SM", t, base, [&] { mmq_rs_k<2, 8, 128, 1><<<g2, (wr_th<2, 8, 128>)>>>(w, u, dx, dd, y1, rows, k, t); }, y0, y1, ny);
            cudaFree(dx), cudaFree(dd), cudaFree(y0), cudaFree(y1);
        }
    }
#endif
#if ONLY != 1
    {   // routed experts: 256 experts of split Q6_K, random codes and scales, tc_bench.cu's skewed routing
        const int ff = 256, dim = 2048, ne = 256;
        auto mk = [&](size_t blocks) { std::vector<uint8_t> w(blocks / 8 * GB8 + 8); for (size_t i = 0; i + 8 <= w.size(); i += 8) { const uint64_t r = rnd(); memcpy(&w[i], &r, 8); }
            for (size_t b = 0; b < blocks / 8; ++b) for (int i = 0; i < 8; ++i) ((uint16_t*) (w.data() + b * GB8 + 1664))[i] = 0x1000 + rnd() % 0x0800; return up(w); };
        uint8_t *gt = mk((size_t) ne * ff * 8), *ub = mk((size_t) ne * ff * 8), *dn = mk((size_t) ne * dim);
        for (int t : ts) {
            std::vector<int> ids((size_t) t * 8), offs(257, 0), perm((size_t) t * 8);
            for (int r = 0; r < t; ++r) for (int s = 0; s < 8; ++s) { bool dup; do { const double v = (rnd() % 100000) / 1e5; ids[r * 8 + s] = (int) (v * v * 256) & 255; dup = false; for (int q = 0; q < s; ++q) dup |= ids[r * 8 + q] == ids[r * 8 + s]; } while (dup); }
            for (int i : ids) ++offs[i + 1];
            for (int e = 0; e < 256; ++e) offs[e + 1] += offs[e];
            { auto o = offs; for (int p = 0; p < t * 8; ++p) perm[o[ids[p]]++] = p; }
            auto tl = [&](int nt) { std::vector<int2> v; for (int e = 0; e < 256; ++e) for (int b = offs[e]; b < offs[e + 1]; b += nt) v.push_back(make_int2(e, b)); return v; };
            auto h16 = tl(TCP), hs = tl(Q6R_S);
            int *of = up(offs), *pe = up(perm), *n16 = up(std::vector<int>{(int) h16.size()}), *ns = up(std::vector<int>{(int) hs.size()});
            int2 *t16 = up(h16), *ts_ = up(hs);
            const int mt = t * 8 / TCP + 256, ms = t * 8 / Q6R_S + 256;   // the engine's grids
            auto planes = [&](size_t n, int8_t*& a, int8_t*& b, float*& d) { std::vector<int8_t> p(n), r(n); std::vector<float> s(n / 32);
                for (auto& v : p) v = (int) (rnd() % 255) - 127; for (auto& v : r) v = (int8_t) rnd(); for (auto& v : s) v = (rnd() % 1000 + 1) * 1e-7f; a = up(p), b = up(r), d = up(s); };
#if ONLY == 0 || ONLY == 2
            {
                int8_t *q1, *q2; float *d2, *y0, *y1; planes((size_t) t * dim, q1, q2, d2);
                const size_t ny = (size_t) t * 8 * ff; CK(cudaMalloc(&y0, ny * 4)); CK(cudaMalloc(&y1, ny * 4));
                auto base = [&] { moe_tc_k<true><<<dim3(ff / 64, mt), 256>>>(gt, ub, of, pe, t16, n16, q1, q2, d2, y0, ff, dim); };
                auto h24 = tl(24), h32 = tl(32);
                int *n24 = up(std::vector<int>{(int) h24.size()}), *n32 = up(std::vector<int>{(int) h32.size()});
                int2 *t24 = up(h24), *t32 = up(h32);
#define G(NM, NW, CT, ONCE, FS, NT) cmp("gate_up", #NM "," #NW "," #CT "," #ONCE "," #FS "," #NT, t, base, [&] { moe_rd_k<true, NM, NW, CT, ONCE, FS, NT><<<dim3(ff / (4 * NM * NW), t * 8 / NT + 256), 32 * NW>>>(gt, ub, of, pe, NT == 16 ? t16 : NT == 24 ? t24 : t32, NT == 16 ? n16 : NT == 24 ? n24 : n32, q1, q2, d2, y1, ff, dim); }, y0, y1, ny)
#if PART == 3      // the adopted kernel as it stands in tc.cuh
                cmp("gate_up", "moe_tc_k<true, 6>", t, base, [&] { moe_tc_k<true, 6><<<dim3(ff / 64, mt), 256>>>(gt, ub, of, pe, t16, n16, q1, q2, d2, y1, ff, dim); }, y0, y1, ny);
                G(2, 8, 2, false, 6, 16); G(2, 8, 2, true, 5, 16);   // the screened forms, same process
#elif PART == 1    // T092: the fetch point
                G(2, 8, 2, false, 2, 16); G(2, 8, 2, true, 2, 16); G(2, 8, 2, false, 4, 16); G(2, 8, 2, true, 4, 16);
                G(2, 8, 2, false, 5, 16); G(2, 8, 2, true, 5, 16); G(2, 8, 2, false, 6, 16); G(2, 8, 2, true, 6, 16);
#else              // T093: pairs per tile
                G(2, 8, 2, true, 4, 16); G(2, 8, 2, true, 4, 24); G(2, 8, 2, true, 6, 24); G(2, 8, 1, true, 4, 24);
                G(2, 8, 1, true, 4, 32); G(2, 8, 1, true, -1, 32); G(2, 8, 2, true, 6, 32); G(2, 4, 2, true, 4, 32);
#endif
                cudaFree(n24), cudaFree(n32), cudaFree(t24), cudaFree(t32);
                cudaFree(q1), cudaFree(q2), cudaFree(d2), cudaFree(y0), cudaFree(y1);
            }
#endif
#if ONLY == 0 || ONLY == 3
            {
                int8_t *q1, *q2; float *d2, *y0, *y1; planes((size_t) t * 8 * ff, q1, q2, d2);
                const size_t ny = (size_t) t * 8 * dim; CK(cudaMalloc(&y0, ny * 4)); CK(cudaMalloc(&y1, ny * 4));
                auto base = [&] { moe_tc_em_k<<<dim3(dim / 128, ms), 256>>>(dn, of, pe, ts_, ns, q1, q2, d2, y0, dim, ff); };
#define E(NM, NW, CT, ONCE) cmp("down", #NM "," #NW "," #CT "," #ONCE, t, base, [&] { moe_rd_em_k<NM, NW, CT, ONCE><<<dim3(dim / (8 * NM * NW), ms), 32 * NW>>>(dn, of, pe, ts_, ns, q1, q2, d2, y1, dim, ff); }, y0, y1, ny)
                E(2, 8, 2, false);     // control
                E(2, 8, 2, true);      // T091 (a)
                E(4, 4, 2, false);     // T030 (c)
                E(4, 4, 2, true);      // both
                E(4, 8, 1, true);
                cudaFree(q1), cudaFree(q2), cudaFree(d2), cudaFree(y0), cudaFree(y1);
            }
#endif
            cudaFree(of), cudaFree(pe), cudaFree(n16), cudaFree(ns), cudaFree(t16), cudaFree(ts_);
        }
    }
#endif
}
