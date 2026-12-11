#include <cstdlib>
// Small ops for the M3 v0 decode loop (docs/QWEN4_MATH.md). f32 throughout.
#include <cstdint>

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
extern "C++" {
template <typename W>
static int matvec_t_any(const W* w, const float* x, float* y, int rows, int k, int t, void* st) {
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
int wm_f32_matvec_t(const float* w, const float* x, float* y, int rows, int k, int t, void* st) { return matvec_t_any(w, x, y, rows, k, t, st); }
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
