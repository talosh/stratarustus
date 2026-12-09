// Small ops for the M3 v0 decode loop (docs/QWEN4_MATH.md). f32 throughout.
#include <cstdint>

namespace {
constexpr int D = 2048, HC = 4;
__device__ __forceinline__ float sigm(float v) { return 1.f / (1.f + __expf(-v)); }

// y [rows] = W [rows][k] . x, f32 weights (router, PLE projections after BF16/F16 -> f32 at load). Warp per row.
__global__ void f32_matvec_k(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int k) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= rows) return;
    const float* wr = w + (size_t) row * k;
    float s = 0.f;
    for (int i = threadIdx.x; i < k; i += 32) s += wr[i] * x[i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (threadIdx.x == 0) y[row] = s;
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
int wm_f32_matvec(const float* w, const float* x, float* y, int rows, int k, void* s) {
    f32_matvec_k<<<(rows + 3) / 4, dim3(32, 4), 0, (cudaStream_t) s>>>(w, x, y, rows, k);
    return (int) cudaGetLastError();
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
