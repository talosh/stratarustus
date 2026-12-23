// T095 / T096 / T098: prompt launches too small to fill the card, at the engine's shapes. Each candidate runs between two runs of
// the production kernel; the table gives production time / candidate time (median) and whether the outputs are bitwise equal.
// build (F = 1 router GEMM, 2 GatedResidual down, 3 GDN recurrence, 4 indexer projections):
//   sed -n '/^\/\/ E113: the same/,/^\/\/ ---- rows/p' crates/wm-cuda/kernels/prefill.cu > target/sgemm2.inc
//   sed -n '/^\/\/ E105: the same products/,/^#include "fgemm.cuh"/p' crates/wm-cuda/kernels/qsa.cu | head -n -1 > target/bf16gemm.inc
//   nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -mno-avx -Itarget -DFPART=$F -o target/fill_bench$F bench/kern/fill_bench.cu
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
#if FPART == 3
#include "../../crates/wm-cuda/kernels/gdn_step.cu"
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#endif
#define CK(x) do { auto r_ = (x); if (r_ != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(r_)); exit(1); } } while (0)
namespace {
#if FPART == 1 || FPART == 4
#include "../../crates/wm-cuda/kernels/fgemm.cuh"
#if FPART == 1
#include "sgemm2.inc"
#else
constexpr int NSEL = 2051, RING = 1024;  // qsa.cu's
#include "bf16gemm.inc"
#endif
#elif FPART == 2
__device__ __forceinline__ float silu(float v) { return v / (1.f + __expf(-v)); }
__device__ __forceinline__ float i2f(int v) { return __int_as_float(0x4B400000 + v) - 12582912.f; }
constexpr int QKK = 256, GB8 = 1680, Q6R_S = 128;
__device__ __forceinline__ const uint8_t* q6s_blk(const uint8_t* base, size_t gi) { return base + (gi >> 3) * GB8 + (gi & 7) * 208; }
#include "../../crates/wm-cuda/kernels/tc.cuh"
#endif
#include "fill.cuh"
template <typename T> T* dev(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
std::mt19937 rng(getenv("SEED") ? atoi(getenv("SEED")) : 1);
std::vector<float> normal(size_t n, float sd) { std::normal_distribution<float> d(0.f, sd); std::vector<float> v(n); for (auto& x : v) x = d(rng); return v; }
struct Cand { const char* name; std::function<void()> run; };
double us(const std::function<void()>& f, int n) {
    CK(cudaDeviceSynchronize());
    const auto a = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) f();
    CK(cudaDeviceSynchronize());
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / n;
}
// out: buffers to compare after one run from the state reset() leaves
void table(int t, const std::function<void()>& base, const std::vector<Cand>& cs, const std::function<void()>& reset, const std::vector<std::pair<void*, size_t>>& out) {
    auto snap = [&](const std::function<void()>& f) {
        for (auto& o : out) CK(cudaMemset(o.first, 0x5a, o.second));
        reset(); f(); CK(cudaDeviceSynchronize());
        std::vector<char> h;
        for (auto& o : out) { const size_t n = h.size(); h.resize(n + o.second); CK(cudaMemcpy(h.data() + n, o.first, o.second, cudaMemcpyDeviceToHost)); }
        CK(cudaGetLastError());
        return h;
    };
    const auto ref = snap(base);
    reset(); us(base, 4);
    for (static int warm = 0; !warm; warm = 1) us(base, (int) (1e6 / us(base, 4)));
    const int n = std::max(2, (int) (4000 / us(base, 4)));
    printf("t %5d  production %7.1f us ", t, us(base, n));
    for (auto& c : cs) {
        const bool same = snap(c.run) == ref;
        std::vector<double> r;
        reset();
        double b0 = us(base, n);
        for (int i = 0; i < 9; ++i) { const double v = us(c.run, n), b1 = us(base, n); r.push_back((b0 + b1) / 2 / v); b0 = b1; }
        std::sort(r.begin(), r.end());
        printf(" | %s x%.3f %s", c.name, r[4], same ? "=" : "DIFF");
    }
    printf("\n"); fflush(stdout);
}
}  // namespace
int main() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0)); printf("%s, %d SMs, part %d\n", p.name, p.multiProcessorCount, FPART);
    const int T = 2048, sizes[] = {256, 512, 1024, 1920, 2048};
#if FPART == 1
    const int R = 257, K = 2048;
    float *w = dev(normal((size_t) R * K, 0.02f)), *x = dev(normal((size_t) T * K, 1.f)), *y; CK(cudaMalloc(&y, (size_t) T * R * 4));
#define RT(TM, TN) Cand{#TM "x" #TN, [&, t] { fgemm_k<float, TM, TN, false, true><<<dim3(R / TM, (t + TN - 1) / TN), 256>>>(w, x, K, y, R, R, K, t); }}
    for (int t : {64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048})
        table(t, [&] { sgemm2_k<float><<<dim3((R + 63) / 64, (t + 127) / 128), 256>>>(w, x, y, R, K, t); },
              {{"chosen", [&, t] { if (!fgemm<float, false, true>(w, x, K, y, R, R, K, t, 0)) sgemm2_k<float><<<dim3((R + 63) / 64, (t + 127) / 128), 256>>>(w, x, y, R, K, t); }}, RT(64, 128), RT(64, 64), RT(64, 32), RT(32, 32), RT(32, 16)}, [] {}, {{y, (size_t) t * R * 4}});
#elif FPART == 4
    const int K = 2048;
    for (int R : {128, 512}) {
        auto fw = normal((size_t) R * K, 0.02f);
        std::vector<uint16_t> hw(fw.size()); for (size_t i = 0; i < fw.size(); ++i) { uint32_t b; memcpy(&b, &fw[i], 4); hw[i] = b >> 16; }
        uint16_t* w = dev(hw); float *x = dev(normal((size_t) T * K, 1.f)), *y; CK(cudaMalloc(&y, (size_t) T * R * 4));
        printf("%d rows\n", R);
#define IX(TM, TN) Cand{#TM "x" #TN, [&, t] { fgemm_k<uint16_t, TM, TN, true, false><<<dim3(R / TM, (t + TN - 1) / TN), 256>>>(w, x, K, y, R, R, K, t); }}
        for (int t : {64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048})
            table(t, [&] { bf16_gemm_k<<<dim3(R / 64, (t + 63) / 64), 256>>>(w, 0, x, K, y, R, R, K, nullptr, t, 0, 0); },
                  {{"chosen", [&, t] { fgemm<uint16_t, true, false>(w, x, K, y, R, R, K, t, 0); }}, IX(64, 128), IX(64, 64), IX(64, 32)}, [] {}, {{y, (size_t) t * R * 4}});
        CK(cudaFree(w)); CK(cudaFree(x)); CK(cudaFree(y));
    }
#elif FPART == 2
    const int R = 256, K = 8192, NB = K / 32;
    std::vector<uint8_t> hw((size_t) R * K + (size_t) R * NB * 2); for (size_t i = 0; i < (size_t) R * K; ++i) hw[i] = rng();
    { auto s = normal((size_t) R * NB, 0.01f); for (size_t i = 0; i < s.size(); ++i) { const __half h = __float2half(s[i]); memcpy(&hw[(size_t) R * K + 2 * i], &h, 2); } }
    std::vector<int8_t> hx((size_t) T * K); for (auto& v : hx) v = (int8_t) ((int) (rng() % 255) - 127);
    uint8_t* w = dev(hw); int8_t* xq = dev(hx); float *xd = dev(normal((size_t) T * NB, 0.01f)), *y; CK(cudaMalloc(&y, (size_t) T * R * 4));
#define WR(NA, NJ, RT, CT) Cand{#NA "," #NJ "," #RT "," #CT, [&, t] { mmq_wr_k<NA, NJ, RT, CT><<<dim3((t + 63) / 64, (R + RT - 1) / RT), (wr_th<NA, NJ, RT>)>>>(w, xq, xd, y, R, K, t); }}
    for (int t : {64, 128, 192, 256, 384, 512, 576, 640, 1024, 2048})
        table(t, [&] { mmq_tc_k<false><<<dim3((t + 63) / 64, (R + 127) / 128), 256>>>(w, nullptr, xq, xd, y, R, K, t); },
              {WR(2, 4, 32, 2), WR(1, 8, 32, 2), WR(1, 4, 16, 2), WR(2, 4, 64, 2)}, [] {}, {{y, (size_t) t * R * 4}});
#else
    const int NK = 8, NV = 16, C = DK * 2 * NK + DV * NV, LD = C + 2 * NV;
    auto hqk = normal((size_t) T * NK * 2 * DK, 1.f);
    for (size_t r = 0; r < hqk.size(); r += DK) { float n = 0; for (int i = 0; i < DK; ++i) n += hqk[r + i] * hqk[r + i]; n = 1 / sqrtf(n); for (int i = 0; i < DK; ++i) hqk[r + i] *= n; }
    float *c = dev(normal((size_t) T * C, 0.3f)), *qk = dev(hqk), *ab = dev(normal((size_t) T * LD, 1.f)), *S0 = dev(normal((size_t) NV * DK * DV, 0.1f));
    std::vector<float> hA(NV), hd(NV); for (int j = 0; j < NV; ++j) hA[j] = -(1.f + j), hd[j] = -5.f + 0.2f * j;
    float *A = dev(hA), *dt = dev(hd), *S, *o; CK(cudaMalloc(&S, (size_t) NV * DK * DV * 4)); CK(cudaMalloc(&o, (size_t) T * NV * DV * 4));
    const dim3 g(NV, DV / 32);
#define GA c, C, qk, ab + C, ab + C + NV, LD, A, dt, S, o, NK, NV, t
    for (int t : sizes)
        table(t, [&] { gdn_rec_pipe_k<<<g, 128>>>(GA); },
              {{"2 warps", [&, t] { gdn_rec_p_k<2><<<g, 64>>>(GA); }}, {"2 keep", [&, t] { gdn_rec_kp_k<2, true, false><<<g, 64>>>(GA); }},
               {"2 no barrier", [&, t] { gdn_rec_kp_k<2, false, true><<<g, 64>>>(GA); }}, {"2 both", [&, t] { gdn_rec_kp_k<2, true, true><<<g, 64>>>(GA); }},
               {"4 both", [&, t] { gdn_rec_kp_k<4, true, true><<<g, 128>>>(GA); }}, {"1 both", [&, t] { gdn_rec_kp_k<1, true, true><<<g, 32>>>(GA); }}},
              [&] { CK(cudaMemcpy(S, S0, (size_t) NV * DK * DV * 4, cudaMemcpyDeviceToDevice)); }, {{o, (size_t) t * NV * DV * 4}, {S, (size_t) NV * DK * DV * 4}});
#endif
}
