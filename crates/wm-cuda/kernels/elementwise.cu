#include "xspin.cuh"
#include <cstdlib>
// Small ops for the M3 v0 decode loop (docs/QWEN4_MATH.md). f32 throughout.
#include <cstdint>
#include "cc.cuh"

namespace {
constexpr int D = 2048, HC = 4;
__device__ __forceinline__ float sigm(float v) { return 1.f / (1.f + __expf(-v)); }

// V11: weights as f32 or BF16 (widened exactly: bits << 16), so a BF16 copy gives the f32 copy's products
__device__ __forceinline__ float ldw(const float* p) { return __ldg(p); }
__device__ __forceinline__ float ldw(const uint16_t* p) { return __uint_as_float((uint32_t) __ldg(p) << 16); }
__device__ __forceinline__ float4 ldw4(const float* p) { return __ldg((const float4*) p); }
__device__ __forceinline__ float4 ldw4(const uint16_t* p) {
    const uint2 u = __ldg((const uint2*) p);
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}
// y [rows] = W [rows][k] . x, f32 weights (router, PLE projections after BF16/F16 -> f32 at load). Warp per row.
template <typename W>
__global__ void f32_matvec_k(const W* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int k) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= rows) return;
    const W* wr = w + (size_t) row * k;
    float s = 0.f;
    for (int i = threadIdx.x; i < k; i += 32) s += ldw(wr + i) * x[i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (threadIdx.x == 0) y[row] = s;
}
// E062: k = 2048 fixed; each lane batches 16 weight and 16 input loads into registers, then runs the same fma chain
// (i = lane, lane + 32, ... ascending) and the same xor reduction as f32_matvec_k: bit-identical, more loads in flight.
template <int RPB, typename W>
__global__ void __launch_bounds__(32 * RPB) f32_matvec_2048_k(const W* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows) {
    const int row = blockIdx.x * RPB + threadIdx.y;
    if (row >= rows) return;
    const W* wr = w + (size_t) row * 2048 + threadIdx.x;
    const float* xr = x + threadIdx.x;
    float s = 0.f;
#pragma unroll
    for (int j0 = 0; j0 < 64; j0 += 16) {
        float wv[16], xv[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            wv[j] = ldw(wr + (j0 + j) * 32);
            xv[j] = __ldg(xr + (j0 + j) * 32);
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) s += wv[j] * xv[j];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (threadIdx.x == 0) y[row] = s;
}
// E059: T rows (x [T][k], y [T][rows]); per row the same fma chain as f32_matvec_k (i = lane, lane + 32, ...),
// unrolled so that loads are issued ahead: bit-identical, fewer stalls.
template <int T, typename W>
__global__ void f32_matvec_t_k(const W* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int k) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= rows) return;
    const W* wr = w + (size_t) row * k;
    float s[T];
#pragma unroll
    for (int t = 0; t < T; ++t) s[t] = 0.f;
#pragma unroll 8
    for (int i = threadIdx.x; i < k; i += 32) {
        const float wv = ldw(wr + i);
#pragma unroll
        for (int t = 0; t < T; ++t) s[t] += wv * __ldg(x + (size_t) t * k + i);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s[t] += __shfl_xor_sync(0xffffffffu, s[t], o);
        if (threadIdx.x == 0) y[(size_t) t * rows + row] = s[t];
    }
}
// RC2-G8 (`WM_MV_SMEM=1`, T >= 3): f32_matvec_t_k with x [T][k] staged in shared memory once per block of 8 rows (warps);
// per row the same fma chain (lane-strided i, ascending, s += w * x) and shuffle tree: bit-identical (bench/kern/mv_bench.cu).
template <int T>
__global__ void __launch_bounds__(256) f32_matvec_ts_k(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int k) {
    extern __shared__ float xs[];   // [T][k]
    const int tid = threadIdx.y * 32 + threadIdx.x;
    for (int i = tid; i < T * k / 4; i += 256) ((float4*) xs)[i] = __ldg((const float4*) x + i);
    __syncthreads();
    const int row = blockIdx.x * 8 + threadIdx.y;
    if (row >= rows) return;
    const float* wr = w + (size_t) row * k;
    float s[T];
#pragma unroll
    for (int t = 0; t < T; ++t) s[t] = 0.f;
#pragma unroll 16
    for (int i = threadIdx.x; i < k; i += 32) {
        const float wv = ldw(wr + i);
#pragma unroll
        for (int t = 0; t < T; ++t) s[t] += wv * xs[t * k + i];
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s[t] += __shfl_xor_sync(0xffffffffu, s[t], o);
        if (threadIdx.x == 0) y[(size_t) t * rows + row] = s[t];
    }
}
// T039 (opt-in, `WM_MV_AHEAD=1`: faster alone, +0.1% in the engine): k = 2048, T = 1..6; a warp per row, 4 rows share x [T][k] in shared memory. Half of a
// lane's 64 weights are requested before the staging, the rest 32 ahead. Same fma chain and shuffle tree: bitwise.
template <int T, typename W>
__global__ void __launch_bounds__(128) f32_matvec_ah_k(const W* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows) {
    constexpr int K = 2048, N = K / 32, PF = 32;
    __shared__ __align__(16) float xs[T][K];
    const int lane = threadIdx.x, tid = threadIdx.y * 32 + lane, row = blockIdx.x * 4 + threadIdx.y;
    const bool on = row < rows;
    const W* wr = w + (size_t) row * K + lane;
    float v[N], s[T];
    if (on)
#pragma unroll
        for (int i = 0; i < PF; ++i) v[i] = ldw(wr + 32 * i);
    for (int i = tid; i < T * K / 4; i += 128) ((float4*) xs)[i] = __ldg((const float4*) x + i);
    __syncthreads();
    if (!on) return;
#pragma unroll
    for (int t = 0; t < T; ++t) s[t] = 0.f;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        if (i + PF < N) v[i + PF] = ldw(wr + 32 * (i + PF));
#pragma unroll
        for (int t = 0; t < T; ++t) s[t] += v[i] * xs[t][32 * i + lane];
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s[t] += __shfl_xor_sync(0xffffffffu, s[t], o);
        if (lane == 0) y[(size_t) t * rows + row] = s[t];
    }
}
// E061: exchange receive fused with the hyper-connection inject: h [4][D] += (o [D] + r [D]) * inj [4], where r is the
// peer's partial (read once per d, from mapped host memory). Same operations as axpy (o + 1 * r) then hc_inject.
__global__ void add_inject_k(float* __restrict__ h, const float* __restrict__ o, const float* r, const float* __restrict__ inj) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const float v = o[d] + r[d];
#pragma unroll
    for (int s = 0; s < HC; ++s) h[s * D + d] += v * inj[s];
}
// h [4][D] += o [D] * inj [4]
__global__ void hc_inject_k(float* __restrict__ h, const float* __restrict__ o, const float* __restrict__ inj) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < HC * D) h[i] += o[i % D] * inj[i / D];
}
// a = silu(g) * u
__global__ void swiglu_k(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = g[i] * sigm(g[i]) * u[i];
}
// y += w * x, w a host scalar
__global__ void axpy_k(float* __restrict__ y, const float* __restrict__ x, float w, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += w * x[i];
}
// y += sigmoid(*gl) * x, gl a device scalar (the shared expert's gate logit)
__global__ void gated_add_k(float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ gl, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += sigm(*gl) * x[i];
}
// out [D] = mean over the 4 streams of h
__global__ void stream_mean_k(const float* __restrict__ h, float* __restrict__ out) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < D) out[d] = (h[d] + h[D + d] + h[2 * D + d] + h[3 * D + d]) / (float) HC;
}
}  // namespace

extern "C" {
int wm_add_inject(float* h, const float* o, const float* r, const float* inj, void* s) {
    add_inject_k<<<D / 256, 256, 0, (cudaStream_t) s>>>(h, o, r, inj);
    return (int) cudaGetLastError();
}
// RC2-G3: add_inject_k for t rows (o, r [t][D], h [t][4][D], inj [t][4]); same per-element operations.
__global__ void add_inject_rows_k(float* __restrict__ h, const float* __restrict__ o, const float* r, const float* __restrict__ inj, int t) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t * D) return;
    const int tt = i / D, d = i % D;
    const float v = o[i] + r[i];
#pragma unroll
    for (int s = 0; s < HC; ++s) h[((size_t) tt * HC + s) * D + d] += v * inj[tt * HC + s];
}
// T115: add_inject_rows_k that waits for the other card's partial itself (xspin.cuh): launched right behind this card's own, no event
__global__ void add_inject_spin_k(float* __restrict__ h, const float* __restrict__ o, float* r, const float* __restrict__ inj, int* late) {
    const int i = blockIdx.x * 128 + threadIdx.x, tt = i / (D / 4), d = i % (D / 4);
    float4* hp[HC];
    float4 hv[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) hp[s] = (float4*) (h + ((size_t) tt * HC + s) * D) + d, hv[s] = *hp[s];
    const float4 a = __ldg((const float4*) o + i), j = __ldg((const float4*) inj + tt), b = xrecv4(r + 4 * i, late);
    const float v[4] = {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}, in[HC] = {j.x, j.y, j.z, j.w};
#pragma unroll
    for (int s = 0; s < HC; ++s) *hp[s] = make_float4(hv[s].x + v[0] * in[s], hv[s].y + v[1] * in[s], hv[s].z + v[2] * in[s], hv[s].w + v[3] * in[s]);
}
extern "C" int wm_add_inject_spin(float* h, const float* o, float* r, const float* inj, int t, int* late, void* s) {
    add_inject_spin_k<<<t * (D / 512), 128, 0, (cudaStream_t) s>>>(h, o, r, inj, late);
    return (int) cudaGetLastError();
}
// n values of a slot start empty
extern "C" int wm_xspin_clear(float* p, int n, void* s) { return (int) cudaMemsetAsync(p, 0xff, (size_t) n * 4, (cudaStream_t) s); }
extern "C" int wm_add_inject_rows(float* h, const float* o, const float* r, const float* inj, int t, void* s) {
    add_inject_rows_k<<<(t * D + 255) / 256, 256, 0, (cudaStream_t) s>>>(h, o, r, inj, t);
    return (int) cudaGetLastError();
}
extern "C++" {
template <typename W>
static bool matvec_ahead(const W* w, const float* x, float* y, int rows, int k, int t, void* st) {
    static const bool on = [] { const char* e = getenv("WM_MV_AHEAD"); return e && e[0] == '1'; }();
    if (!on || k != 2048 || t < 1 || t > 6) return false;  // 48 KB of shared memory hold 6 rows
    const dim3 g((rows + 3) / 4), b(32, 4);
    cudaStream_t s = (cudaStream_t) st;
#define AH(TT) case TT: f32_matvec_ah_k<TT, W><<<g, b, 0, s>>>(w, x, y, rows); break;
    switch (t) { AH(1) AH(2) AH(3) AH(4) AH(5) AH(6) }
#undef AH
    return true;
}
template <typename W>
static int matvec_t_any(const W* w, const float* x, float* y, int rows, int k, int t, void* st) {
    if (matvec_ahead(w, x, y, rows, k, t, st)) return (int) cudaGetLastError();
    const dim3 g((rows + 3) / 4), b(32, 4);
    cudaStream_t s = (cudaStream_t) st;
    switch (t) {
        case 1: f32_matvec_t_k<1, W><<<g, b, 0, s>>>(w, x, y, rows, k); break;
        case 2: f32_matvec_t_k<2, W><<<g, b, 0, s>>>(w, x, y, rows, k); break;
        case 3: f32_matvec_t_k<3, W><<<g, b, 0, s>>>(w, x, y, rows, k); break;
        case 4: f32_matvec_t_k<4, W><<<g, b, 0, s>>>(w, x, y, rows, k); break;
        case 5: f32_matvec_t_k<5, W><<<g, b, 0, s>>>(w, x, y, rows, k); break;
        case 6: f32_matvec_t_k<6, W><<<g, b, 0, s>>>(w, x, y, rows, k); break;
        case 7: f32_matvec_t_k<7, W><<<g, b, 0, s>>>(w, x, y, rows, k); break;
        case 8: f32_matvec_t_k<8, W><<<g, b, 0, s>>>(w, x, y, rows, k); break;
        default: return 1;
    }
    return (int) cudaGetLastError();
}
}
int wm_f32_matvec_t(const float* w, const float* x, float* y, int rows, int k, int t, void* st) {
    static const bool sm = [] { const char* e = std::getenv("WM_MV_SMEM"); return e && e[0] == '1'; }();
    const size_t smb = (size_t) t * k * 4;
    if (sm && t >= 3 && t <= 8 && k % 4 == 0 && smb <= 48 * 1024) {
        const dim3 g((rows + 7) / 8), b(32, 8);
        cudaStream_t s = (cudaStream_t) st;
        switch (t) {
            case 3: f32_matvec_ts_k<3><<<g, b, smb, s>>>(w, x, y, rows, k); break;
            case 4: f32_matvec_ts_k<4><<<g, b, smb, s>>>(w, x, y, rows, k); break;
            case 5: f32_matvec_ts_k<5><<<g, b, smb, s>>>(w, x, y, rows, k); break;
            default: return matvec_t_any(w, x, y, rows, k, t, st);
        }
        return (int) cudaGetLastError();
    }
    return matvec_t_any(w, x, y, rows, k, t, st);
}
int wm_bf16_matvec_t(const uint16_t* w, const float* x, float* y, int rows, int k, int t, void* st) { return matvec_t_any(w, x, y, rows, k, t, st); }
int wm_f32_matvec_v(const float* w, const float* x, float* y, int rows, int k, int v, void* s);
int wm_f32_matvec(const float* w, const float* x, float* y, int rows, int k, void* s) {
    // E059: T = 1 stays on the original kernel (the unrolled template measured slower at T = 1); same bits
    static const int v2 = [] { const char* e = std::getenv("WM_F32_V2"); return e ? std::atoi(e) : 0; }();
    return wm_f32_matvec_v(w, x, y, rows, k, v2, s);
}
extern "C++" {
template <typename W>
static int matvec_any(const W* w, const float* x, float* y, int rows, int k, int v, void* s) {
    if (matvec_ahead(w, x, y, rows, k, 1, s)) return (int) cudaGetLastError();
    if (k == 2048 && v == 1) {
        f32_matvec_2048_k<4, W><<<(rows + 3) / 4, dim3(32, 4), 0, (cudaStream_t) s>>>(w, x, y, rows);
        return (int) cudaGetLastError();
    }
    if (k == 2048 && v == 2) {
        f32_matvec_2048_k<2, W><<<(rows + 1) / 2, dim3(32, 2), 0, (cudaStream_t) s>>>(w, x, y, rows);
        return (int) cudaGetLastError();
    }
    f32_matvec_k<W><<<(rows + 3) / 4, dim3(32, 4), 0, (cudaStream_t) s>>>(w, x, y, rows, k);
    return (int) cudaGetLastError();
}
}
int wm_f32_matvec_v(const float* w, const float* x, float* y, int rows, int k, int v, void* s) { return matvec_any(w, x, y, rows, k, v, s); }
int wm_bf16_matvec(const uint16_t* w, const float* x, float* y, int rows, int k, void* s) {
    static const int v2 = [] { const char* e = std::getenv("WM_F32_V2"); return e ? std::atoi(e) : 0; }();
    return matvec_any(w, x, y, rows, k, v2, s);
}
int wm_hc_inject(float* h, const float* o, const float* inj, void* s) {
    hc_inject_k<<<HC * D / 256, 256, 0, (cudaStream_t) s>>>(h, o, inj);
    return (int) cudaGetLastError();
}
int wm_swiglu(const float* g, const float* u, float* a, int n, void* s) {
    swiglu_k<<<(n + 255) / 256, 256, 0, (cudaStream_t) s>>>(g, u, a, n);
    return (int) cudaGetLastError();
}
int wm_axpy(float* y, const float* x, float w, int n, void* s) {
    axpy_k<<<(n + 255) / 256, 256, 0, (cudaStream_t) s>>>(y, x, w, n);
    return (int) cudaGetLastError();
}
int wm_gated_add(float* y, const float* x, const float* gl, int n, void* s) {
    gated_add_k<<<(n + 255) / 256, 256, 0, (cudaStream_t) s>>>(y, x, gl, n);
    return (int) cudaGetLastError();
}
int wm_stream_mean(const float* h, float* out, void* s) {
    stream_mean_k<<<D / 256, 256, 0, (cudaStream_t) s>>>(h, out);
    return (int) cudaGetLastError();
}
}

// ---- mapped all-reduce (H2): dst (pinned host memory, mapped) = src; and y += x with x in mapped host memory
namespace {
__global__ void copy_k(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}
}  // namespace
extern "C" int wm_copy_f32(float* dst, const float* src, int n, void* s) {
    copy_k<<<(n + 255) / 256, 256, 0, (cudaStream_t) s>>>(dst, src, n);
    return (int) cudaGetLastError();
}

// T125: three copies of 32-bit words in one launch (n = 0: none)
namespace {
__global__ void copy3_k(float* __restrict__ d0, const float* __restrict__ s0, int n0, float* __restrict__ d1, const float* __restrict__ s1, int n1, float* __restrict__ d2,
                        const float* __restrict__ s2, int n2) {
    int b = blockIdx.x;
    const int b0 = (n0 + 255) / 256, b1 = (n1 + 255) / 256;
    float* d = d0; const float* s = s0; int n = n0;
    if (b >= b0 + b1) d = d2, s = s2, n = n2, b -= b0 + b1; else if (b >= b0) d = d1, s = s1, n = n1, b -= b0;
    const int i = b * 256 + threadIdx.x;
    if (i < n) d[i] = s[i];
}
}  // namespace
extern "C" int wm_copy3(void* d0, const void* s0, int n0, void* d1, const void* s1, int n1, void* d2, const void* s2, int n2, void* s) {
    copy3_k<<<(n0 + 255) / 256 + (n1 + 255) / 256 + (n2 + 255) / 256, 256, 0, (cudaStream_t) s>>>((float*) d0, (const float*) s0, n0, (float*) d1, (const float*) s1, n1, (float*) d2, (const float*) s2, n2);
    return (int) cudaGetLastError();
}

extern "C" int wm_gated_add_at(float* y, const float* x, const float* gl, int n, void* s) {
    return wm_gated_add(y, x, gl, n, s);
}

// ---- E050: greedy selection on the device. One CTA reduces a vocabulary shard to (max value, lowest index of the
// max, isnan(x[0])) with the semantics of wm_core::oracle::argmax: strict >, so the first maximum wins and NaNs
// never win; a NaN at x[0] pins the CPU scan to 0 (reported in out[2], resolved on the host).
namespace {
__device__ __forceinline__ void am_better(float& bv, int& bi, float v, int i) {
    if (v > bv || (v == bv && i < bi)) bv = v, bi = i;   // NaN v: both comparisons false
}
__global__ void __launch_bounds__(1024) argmax_shard_k(const float* __restrict__ x, int n, float* __restrict__ out) {
    __shared__ float sv[32];
    __shared__ int si[32];
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += 1024) am_better(bv, bi, x[i], i);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        am_better(bv, bi, ov, oi);
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sv[warp] = bv, si[warp] = bi;
    __syncthreads();
    if (warp == 0) {
        bv = sv[lane];
        bi = si[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            am_better(bv, bi, ov, oi);
        }
        if (lane == 0) {
            out[0] = bv;
            out[1] = __int_as_float(bi);   // 0x7fffffff: no non-NaN element
            out[2] = isnan(x[0]) ? 1.f : 0.f;
        }
    }
}
}  // namespace
extern "C" int wm_argmax_shard(const float* x, int n, float* out, void* s) {
    argmax_shard_k<<<1, 1024, 0, (cudaStream_t) s>>>(x, n, out);
    return (int) cudaGetLastError();
}

// ---- G2: exact top-K of each logits row on the device (sampling without the full-row download). Row r of x
// (stride n) -> K (value, index) pairs sorted by value descending, ties by lower index: the order of the host top-k
// in serve.rs `dist` (strict > while scanning indices upward). Keys are order-preserving uints (-0 folded into +0, as
// the host compares floats). Three launches per call:
//   A: per (chunk, row) the chunk's largest key (TK_CH chunks per row); any NaN in the row sets flag[r] = 1.
//   B: tau = the K-th largest chunk maximum (>= K distinct elements reach it, so every top-K element does too); each
//      chunk appends its elements with key >= tau to the row's candidate list (cnt[r]).
//   C: candidates (<= TK_CAP) sorted by (key desc, index asc) in shared memory; more candidates (flat rows): an exact
//      single-CTA radix select over the whole row instead. NaN rows (flag) are resolved by the host.
namespace {
constexpr int TK_MAX = 128, TK_CH = 256, TK_CAP = 2048;
__device__ __forceinline__ unsigned tk_key(float v) {
    unsigned u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0;   // -0 == +0
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ bool tk_before(unsigned ka, int ia, unsigned kb, int ib) {   // a ranks before b
    return ka > kb || (ka == kb && ia < ib);
}
__device__ __forceinline__ void tk_chunk(int n, int c, int& lo, int& hi) {
    const int per = (n + TK_CH - 1) / TK_CH;
    lo = min(n, c * per), hi = min(n, lo + per);
}
// A: grid (TK_CH, rows), 256 threads. The last chunk of a row to finish (counter `done`) also computes tau.
// ZERO (T125): it also clears B's element counters, which saves a memset.
template <bool ZERO>
__global__ void __launch_bounds__(256) topk_a_k(const float* __restrict__ x, int n, int K, unsigned* __restrict__ cmax, int* __restrict__ flag,
                                                int* __restrict__ done, unsigned* __restrict__ tau, int* __restrict__ zero) {
    const float* row = x + (size_t) blockIdx.y * n;
    int lo, hi;
    tk_chunk(n, blockIdx.x, lo, hi);
    unsigned m = 0;
    bool nan = false;
    for (int i = lo + threadIdx.x; i < hi; i += 256) {
        const float v = row[i];
        nan |= isnan(v);
        m = max(m, tk_key(v));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
    __shared__ unsigned wm[TK_CH];
    __shared__ bool last;
    const bool anynan = __syncthreads_or(nan);
    if ((threadIdx.x & 31) == 0) wm[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 8; ++w) m = max(m, wm[w]);
        cmax[blockIdx.y * TK_CH + blockIdx.x] = hi > lo ? m : 0u;   // empty chunk: key 0, the lowest
        if (anynan) atomicOr(&flag[blockIdx.y], 1);
        __threadfence();
        last = atomicAdd(&done[blockIdx.y], 1) == TK_CH - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    // tau = the chunk maximum of rank min(K, chunks) - 1 (ties by chunk index); >= that many distinct elements reach it
    const unsigned v = ((volatile unsigned*) cmax)[blockIdx.y * TK_CH + threadIdx.x];
    wm[threadIdx.x] = v;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < TK_CH; ++j) {
        const unsigned w = wm[j];
        rank += (w > v) || (w == v && j < (int) threadIdx.x);
    }
    if (rank == min(K, min(TK_CH, n)) - 1) tau[blockIdx.y] = v;
    if (threadIdx.x == 0) {
        done[blockIdx.y] = 0;   // ready for the next call
        if constexpr (ZERO) zero[blockIdx.y] = 0;
    }
}
// B: grid (TK_CH, rows), 256 threads: each chunk appends its elements with key >= tau
__global__ void __launch_bounds__(256) topk_b_k(const float* __restrict__ x, int n, const unsigned* __restrict__ tau, int* __restrict__ cnt,
                                                unsigned* __restrict__ ck, int* __restrict__ ci) {
    const unsigned t = tau[blockIdx.y];
    const float* row = x + (size_t) blockIdx.y * n;
    int lo, hi;
    tk_chunk(n, blockIdx.x, lo, hi);
    for (int i = lo + threadIdx.x; i < hi; i += 256) {
        const unsigned k = tk_key(row[i]);
        if (k >= t) {
            const int at = atomicAdd(&cnt[blockIdx.y], 1);
            if (at < TK_CAP) ck[blockIdx.y * TK_CAP + at] = k, ci[blockIdx.y * TK_CAP + at] = i;
        }
    }
}
// C helpers: bitonic sort of P (power of two, <= TK_CAP) pairs in shared memory, best first
__device__ void tk_bitonic(unsigned* sk, int* si, int P) {
    for (int size = 2; size <= P; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int t = threadIdx.x; t < P; t += blockDim.x) {
                const int j = t ^ stride;
                if (j > t) {
                    const bool asc = (t & size) == 0;
                    const bool sw = asc ? tk_before(sk[j], si[j], sk[t], si[t]) : tk_before(sk[t], si[t], sk[j], si[j]);
                    if (sw) {
                        const unsigned tk = sk[t];
                        const int ti = si[t];
                        sk[t] = sk[j], si[t] = si[j];
                        sk[j] = tk, si[j] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
}
// exact radix select over a whole row (one CTA of 1024 threads) into sk / si [0, kk), unsorted
__device__ void tk_radix_row(const float* row, int n, int kk, unsigned* sk, int* si) {
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_mask, s_need;
    __shared__ unsigned wsum[2][32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) s_prefix = 0, s_mask = 0, s_need = (unsigned) kk;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const unsigned prefix = s_prefix, mask = s_mask;
        for (int i = tid; i < n; i += 1024) {
            const unsigned k = tk_key(row[i]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned need = s_need, d = 255;
            for (;; --d) {
                if (hist[d] >= need || d == 0) break;
                need -= hist[d];
            }
            s_need = need;
            s_prefix = prefix | (d << shift);
            s_mask = mask | (255u << shift);
        }
        __syncthreads();
    }
    const unsigned T = s_prefix, need_eq = s_need;
    const int n_gt = kk - (int) need_eq;
    unsigned base_gt = 0, base_eq = 0;
    for (int t0 = 0; t0 < n; t0 += 1024) {
        const int i = t0 + tid;
        const unsigned k = i < n ? tk_key(row[i]) : 0u;
        const bool gt = i < n && k > T, eq = i < n && k == T;
        const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
        const unsigned lm = (1u << lane) - 1u;
        if (lane == 0) wsum[0][warp] = __popc(bg), wsum[1][warp] = __popc(be);
        __syncthreads();
        unsigned og = 0, oe = 0, tg = 0, te = 0;
        for (int w = 0; w < 32; ++w) {
            const unsigned a = wsum[0][w], b = wsum[1][w];
            if (w < warp) og += a, oe += b;
            tg += a, te += b;
        }
        if (gt) {
            const unsigned r = base_gt + og + __popc(bg & lm);
            sk[r] = k, si[r] = i;
        }
        if (eq) {
            const unsigned r = base_eq + oe + __popc(be & lm);
            if (r < need_eq) sk[n_gt + r] = k, si[n_gt + r] = i;
        }
        base_gt += tg, base_eq += te;
        __syncthreads();
        if (base_gt >= (unsigned) n_gt && base_eq >= need_eq) break;   // uniform
    }
}
// C: grid rows, 1024 threads. SUM (T125, one row): out = argmax_shard_k's [max, index bits, isnan(x[0])] and top_prob_k<false>'s sum exp(x_i - max), same bits.
template <bool SUM>
__global__ void __launch_bounds__(1024) topk_c_k(const float* __restrict__ x, int n, int K, const int* __restrict__ cnt, const unsigned* __restrict__ ck,
                                                 const int* __restrict__ ci, float* __restrict__ val, int* __restrict__ idx, float* __restrict__ out) {
    __shared__ unsigned sk[TK_CAP];
    __shared__ int si[TK_CAP];
    const float* row = x + (size_t) blockIdx.x * n;
    const int kk = min(K, n), c = cnt[blockIdx.x];
    int m;
    if (c <= TK_CAP) {
        for (int t = threadIdx.x; t < c; t += 1024) sk[t] = ck[blockIdx.x * TK_CAP + t], si[t] = ci[blockIdx.x * TK_CAP + t];
        m = c;
    } else {
        tk_radix_row(row, n, kk, sk, si);
        m = kk;
    }
    int P = 1;
    while (P < m) P <<= 1;
    for (int t = m + threadIdx.x; t < P; t += 1024) sk[t] = 0, si[t] = 0x7fffffff;
    __syncthreads();
    tk_bitonic(sk, si, P);
    if ((int) threadIdx.x < kk) {
        val[(size_t) blockIdx.x * K + threadIdx.x] = row[si[threadIdx.x]];
        idx[(size_t) blockIdx.x * K + threadIdx.x] = si[threadIdx.x];
    }
    if constexpr (SUM) {
        __shared__ float sh[32];
        const float mx = row[si[0]];
        float s = 0.f;
        for (int i = threadIdx.x; i < n; i += 1024) s += __expf(row[i] - mx);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
        __syncthreads();
        if (threadIdx.x < 32) {
            s = sh[threadIdx.x];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (threadIdx.x == 0) out[0] = mx, out[1] = __int_as_float(si[0]), out[2] = isnan(row[0]) ? 1.f : 0.f, out[3] = s;
        }
    }
}
}  // namespace
// scratch: ws >= rows * (TK_CH + 2 * TK_CAP + 3) ints; the `done` counters (zeroed here once per call) reset themselves
extern "C" int wm_topk_rows(const float* x, int n, int K, int rows, float* val, int* idx, int* flag, int* ws, void* s) {
    if (K < 1 || K > TK_MAX || rows < 1) return (int) cudaErrorInvalidValue;
    cudaStream_t st = (cudaStream_t) s;
    int* cnt = ws;            // [rows]
    int* done = ws + rows;    // [rows]
    unsigned* tau = (unsigned*) (ws + 2 * rows);
    unsigned* cmax = tau + rows;
    unsigned* ck = cmax + rows * TK_CH;
    int* ci = (int*) (ck + rows * TK_CAP);
    cudaMemsetAsync(flag, 0, rows * sizeof(int), st);
    cudaMemsetAsync(ws, 0, 2 * rows * sizeof(int), st);
    topk_a_k<false><<<dim3(TK_CH, rows), 256, 0, st>>>(x, n, K, cmax, flag, done, tau, nullptr);
    topk_b_k<<<dim3(TK_CH, rows), 256, 0, st>>>(x, n, tau, cnt, ck, ci);
    topk_c_k<false><<<rows, 1024, 0, st>>>(x, n, K, cnt, ck, ci, val, idx, nullptr);
    return (int) cudaGetLastError();
}
// T125: one row's top K, its maximum and its sum in three launches (argmax_shard, top_sum, two memsets, the top-k's three and the copies before). val, idx and out may
// be pinned host memory; ws as above, all 0 before the first call; flag: set once a NaN was seen, never cleared.
extern "C" int wm_topk_sum(const float* x, int n, int K, float* val, int* idx, int* flag, int* ws, float* out, void* s) {
    if (K < 1 || K > TK_MAX) return (int) cudaErrorInvalidValue;
    cudaStream_t st = (cudaStream_t) s;
    int *cnt = ws, *done = ws + 1;
    unsigned *tau = (unsigned*) (ws + 2), *cmax = tau + 1, *ck = cmax + TK_CH;
    int* ci = (int*) (ck + TK_CAP);
    topk_a_k<true><<<dim3(TK_CH, 1), 256, 0, st>>>(x, n, K, cmax, flag, done, tau, cnt);
    topk_b_k<<<dim3(TK_CH, 1), 256, 0, st>>>(x, n, tau, cnt, ck, ci);
    topk_c_k<true><<<1, 1024, 0, st>>>(x, n, K, cnt, ck, ci, val, idx, out);
    return (int) cudaGetLastError();
}
extern "C" int wm_topk_ws_ints(int rows) { return rows * (TK_CH + 2 * TK_CAP + 3); }
