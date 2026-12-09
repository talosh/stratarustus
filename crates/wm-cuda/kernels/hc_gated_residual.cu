// Hyper-connection GatedResidual for a verify window of T = 1..4 tokens (docs/QWEN4_MATH.md), Qwen4 shapes only:
// D = 2048, HC = 4 (H = 8192), rank R = 256. Weights are the GGUF's Q8_0 tensors as they are on disk.
//
//   A: per token, grouped RMS (4 x 2048) -> n = h * rstd * (1 + w) -> int8 per 32-block in shared memory;
//      then DP4A GEMVs: pre = W_down . n (256 rows, 8 per CTA) and, in one extra CTA, inj = 2 sigmoid(W_inj . n / 4).
//   B: t = silu(pre / 4) -> int8 in shared memory; per output column d the 4 rows s*D + d of W_up:
//      g = sigmoid(W_up . t); x[d] = mean_s g_s * n_s[d] (n recomputed from h and A's rstd).
//
// Replaces norm, quantise, down, act, up, mix and inject (7 dependent steps) with 2 kernels.
#include <cuda_fp16.h>
#include <cstdint>

namespace {
constexpr int D = 2048, HC = 4, H = HC * D, R = 256, QK = 32, BB = 34;
constexpr int NB_H = H / QK;   // 256 blocks per H-row
constexpr int NB_R = R / QK;   // 8 blocks per R-row

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float sigmoidf_(float v) { return 1.f / (1.f + __expf(-v)); }

__device__ __forceinline__ void load_w8(const uint8_t* blk, int sub, int& w0, int& w1, float& dw) {
    dw = __half2float(__ushort_as_half(__ldg((const unsigned short*) blk)));
    const unsigned short* q16 = (const unsigned short*) (blk + 2 + 8 * sub);
    w0 = (int) __ldg(q16) | ((int) __ldg(q16 + 1) << 16);
    w1 = (int) __ldg(q16 + 2) | ((int) __ldg(q16 + 3) << 16);
}

template <int T>
__global__ void __launch_bounds__(256) gr_a(const float* __restrict__ h, const float* __restrict__ nw, const uint8_t* __restrict__ wd,
                                            const uint8_t* __restrict__ wi, float* __restrict__ pre, float* __restrict__ inj,
                                            float* __restrict__ rstd, float eps) {
    __shared__ __align__(16) int8_t xq[T][H];
    __shared__ float xd[T][NB_H];
    __shared__ float ssw[T][8];
    __shared__ float rs[T][HC];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // 1. sum of squares: thread tid owns 32-block tid; group = tid / 64 (warps 2g, 2g+1)
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4* hv = (const float4*) (h + (size_t) t * H + tid * QK);
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < QK / 4; ++i) {
            const float4 a = __ldg(hv + i);
            ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        }
        ss = warp_sum(ss);
        if (lane == 0) ssw[t][warp] = ss;
    }
    __syncthreads();
    if (tid < T * HC) {
        const int t = tid / HC, g = tid % HC;
        rs[t][g] = rsqrtf((ssw[t][2 * g] + ssw[t][2 * g + 1]) / (float) D + eps);
        if (blockIdx.x == 0) rstd[t * HC + g] = rs[t][g];
    }
    __syncthreads();
    // 2. n = h * rstd * (1 + w), int8 per 32-block (d = amax / 127)
    const float4* wv = (const float4*) (nw + tid * QK);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4* hv = (const float4*) (h + (size_t) t * H + tid * QK);
        const float r = rs[t][tid / 64];
        float n[QK];
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < QK / 4; ++i) {
            const float4 a = __ldg(hv + i), w = __ldg(wv + i);
            n[4 * i] = a.x * r * (1.f + w.x);
            n[4 * i + 1] = a.y * r * (1.f + w.y);
            n[4 * i + 2] = a.z * r * (1.f + w.z);
            n[4 * i + 3] = a.w * r * (1.f + w.w);
#pragma unroll
            for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(n[4 * i + j]));
        }
        const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        int* dst = (int*) &xq[t][tid * QK];
#pragma unroll
        for (int i = 0; i < QK / 4; ++i) {
            const int b0 = __float2int_rn(n[4 * i] * id) & 0xff, b1 = __float2int_rn(n[4 * i + 1] * id) & 0xff;
            const int b2 = __float2int_rn(n[4 * i + 2] * id) & 0xff, b3 = __float2int_rn(n[4 * i + 3] * id) & 0xff;
            dst[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        xd[t][tid] = d;
    }
    __syncthreads();
    // 3. GEMV rows: CTAs 0..31 -> W_down rows 8*cta + warp; the last CTA (if wi) -> W_inj rows 0..3
    const bool is_inj = blockIdx.x == R / 8;
    if (is_inj && warp >= HC) return;
    const int row = is_inj ? warp : blockIdx.x * 8 + warp;
    const uint8_t* wr = (is_inj ? wi : wd) + (size_t) row * NB_H * BB;
    const int sub = lane & 3;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int b = lane >> 2; b < NB_H; b += 8) {
        int w0, w1;
        float dw;
        load_w8(wr + (size_t) b * BB, sub, w0, w1, dw);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int2 xv = *(const int2*) &xq[t][b * QK + 8 * sub];
            acc[t] += dw * xd[t][b] * (float) __dp4a(w1, xv.y, __dp4a(w0, xv.x, 0));
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) {
            if (is_inj) inj[t * HC + row] = 2.f * sigmoidf_(v / (float) HC);
            else pre[t * R + row] = v;
        }
    }
}

template <int T>
__global__ void __launch_bounds__(256) gr_b(const float* __restrict__ h, const float* __restrict__ nw, const float* __restrict__ rstd,
                                            const float* __restrict__ pre, const uint8_t* __restrict__ wu, float* __restrict__ x) {
    __shared__ __align__(16) int8_t tq[T][R];
    __shared__ float td[T][NB_R];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // t = silu(pre / 4), int8 per 32-block: warp w quantizes block w of every token
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float a = __ldg(pre + t * R + tid) / (float) HC;
        const float v = a * sigmoidf_(a);
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        tq[t][tid] = (int8_t) __float2int_rn(v * id);
        if (lane == 0) td[t][warp] = d;
    }
    __syncthreads();
    const int col = blockIdx.x * 8 + warp, b = lane >> 2, sub = lane & 3;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const int row = s * D + col;
        int w0, w1;
        float dw;
        load_w8(wu + (size_t) row * NB_R * BB + (size_t) b * BB, sub, w0, w1, dw);
        const float nwr = 1.f + __ldg(nw + row);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int2 xv = *(const int2*) &tq[t][b * QK + 8 * sub];
            const float gsum = warp_sum(dw * td[t][b] * (float) __dp4a(w1, xv.y, __dp4a(w0, xv.x, 0)));
            const float n = __ldg(h + (size_t) t * H + row) * __ldg(rstd + t * HC + s) * nwr;
            acc[t] += sigmoidf_(gsum) * n;
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) x[(size_t) t * D + col] = acc[t] / (float) HC;
    }
}
}  // namespace

// pre [T][256], inj [T][4] (unused if w_inj == null), rstd [T][4], x [T][2048]; all device pointers.
extern "C" int wm_hc_gr_a(const float* h, const float* norm_w, const void* w_down, const void* w_inj, float* pre, float* inj,
                          float* rstd, int t, float eps, void* stream) {
    const int grid = R / 8 + (w_inj != nullptr ? 1 : 0);
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t *wd = (const uint8_t*) w_down, *wi = (const uint8_t*) w_inj;
    switch (t) {
        case 1: gr_a<1><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre, inj, rstd, eps); break;
        case 2: gr_a<2><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre, inj, rstd, eps); break;
        case 3: gr_a<3><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre, inj, rstd, eps); break;
        case 4: gr_a<4><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre, inj, rstd, eps); break;
        default: return 1;
    }
    return (int) cudaGetLastError();
}

extern "C" int wm_hc_gr_b(const float* h, const float* norm_w, const float* rstd, const float* pre, const void* w_up, float* x, int t,
                          void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* wu = (const uint8_t*) w_up;
    switch (t) {
        case 1: gr_b<1><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre, wu, x); break;
        case 2: gr_b<2><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre, wu, x); break;
        case 3: gr_b<3><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre, wu, x); break;
        case 4: gr_b<4><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre, wu, x); break;
        default: return 1;
    }
    return (int) cudaGetLastError();
}
