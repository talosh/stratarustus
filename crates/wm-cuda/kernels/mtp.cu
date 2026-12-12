// E078 / E079 (token rows): kernels for the GPU MTP drafter (wm-engine tp/mtp.rs). The drafter only proposes tokens that exact verify
// windows accept or reject, so these favour simplicity over bit-matching anything.
//   rms_norm   : y = x * rsqrt(mean(x^2) + eps) * w over n values (one CTA)
//   bcast_add  : R [4][2048] = h2 [4][2048] + e [2048]
//   gate_up_q8 : native Q8_0 experts (blob: gate [ff][2048], up [ff][2048], down [2048][ff]); a [k][ff] =
//                silu(gate x) * up x for the k routed experts, x given as int8 per 32-block (quantize_x_q8)
//   down_q8    : y [2048] = sum_j w_j * down_j a_j
#include <cstdint>
#include <cuda_fp16.h>

namespace {
constexpr int BQ = 34;   // Q8_0 block bytes

__device__ __forceinline__ float warp_sum_m(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float silu_m(float v) { return v / (1.f + __expf(-v)); }

__global__ void __launch_bounds__(1024) rms_norm_k(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n, float eps) {
    __shared__ float sh[32];
    x += (size_t) blockIdx.x * n;   // E079: one CTA per row
    y += (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i] * x[i];
    s = warp_sum_m(s);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < blockDim.x / 32 ? sh[threadIdx.x] : 0.f;
        v = warp_sum_m(v);
        if (threadIdx.x == 0) sh[0] = v;
    }
    __syncthreads();
    const float r = rsqrtf(sh[0] / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * r * w[i];
}

__global__ void bcast_add_k(float* __restrict__ R, const float* __restrict__ h2, const float* __restrict__ e) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (i < 4 * 2048) R[(size_t) row * 8192 + i] = h2[(size_t) row * 8192 + i] + e[(size_t) row * 2048 + (i & 2047)];
}

// grid (ff / 8, k), 256 threads: warp = row r of slot j; lane takes blocks lane, lane + 32 (k = 2048: 64 blocks)
__global__ void __launch_bounds__(256) gate_up_q8_k(const uint8_t* __restrict__ ex, size_t blob, const int* __restrict__ ids,
                                                    const int8_t* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ a, int ff) {
    const int j = blockIdx.y, lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5), row = blockIdx.z;
    if (r >= ff) return;
    // E079: token row `row`: ids / weights at row * 8, x at row * 2048, a at row * k * ff
    ids += row * 8;
    xq += (size_t) row * 2048;
    xd += row * 64;
    a += (size_t) row * gridDim.y * ff;
    const size_t rb = 64 * BQ;
    const uint8_t* base = ex + (size_t) ids[j] * blob;
    const uint8_t* g = base + (size_t) r * rb;
    const uint8_t* u = base + (size_t) ff * rb + (size_t) r * rb;
    // E079: lane = half (16 weights) of block it * 16 + lane / 2: one warp load covers 544 contiguous bytes
    const int hf = lane & 1;
    float sg = 0.f, su = 0.f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int b = it * 16 + (lane >> 1);
        const int* x4 = (const int*) (xq + b * 32 + hf * 16);
        const float dx = xd[b];
        const uint8_t* gb = g + b * BQ;
        const uint8_t* ub = u + b * BQ;
        const unsigned short* gq = (const unsigned short*) (gb + 2) + hf * 8;
        const unsigned short* uq = (const unsigned short*) (ub + 2) + hf * 8;
        int ig = 0, iu = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int xv = x4[i];
            ig = __dp4a((int) __ldg(gq + 2 * i) | ((int) __ldg(gq + 2 * i + 1) << 16), xv, ig);
            iu = __dp4a((int) __ldg(uq + 2 * i) | ((int) __ldg(uq + 2 * i + 1) << 16), xv, iu);
        }
        sg += __half2float(__ushort_as_half(__ldg((const unsigned short*) gb))) * dx * (float) ig;
        su += __half2float(__ushort_as_half(__ldg((const unsigned short*) ub))) * dx * (float) iu;
    }
    sg = warp_sum_m(sg);
    su = warp_sum_m(su);
    if (lane == 0) a[(size_t) j * ff + r] = silu_m(sg) * su;
}

// grid (2048 / 8, rows), 256 threads: warp = output row d; lane = half (16 weights) of block lane / 2 of the row,
// looping over the k slots and over blocks 16 apart (E079: coalesced 2-byte weight loads, float4 activations)
__global__ void __launch_bounds__(256) down_q8_k(const uint8_t* __restrict__ ex, size_t blob, const int* __restrict__ ids, const float* __restrict__ w,
                                                 const float* __restrict__ a, float* __restrict__ y, int ff, int k) {
    const int lane = threadIdx.x & 31, d = blockIdx.x * 8 + (threadIdx.x >> 5), row = blockIdx.y;
    if (d >= 2048) return;
    ids += row * 8;
    w += row * 8;
    a += (size_t) row * k * ff;
    y += (size_t) row * 2048;
    const int nb = ff / 32, hf = lane & 1;
    const size_t rbd = (size_t) nb * BQ, down_off = 2 * (size_t) ff * 64 * BQ;
    float acc = 0.f;
    for (int j = 0; j < k; ++j) {
        const uint8_t* rowp = ex + (size_t) __ldg(ids + j) * blob + down_off + (size_t) d * rbd;
        float sj = 0.f;
        for (int b = lane >> 1; b < nb; b += 16) {
            const uint8_t* blk = rowp + (size_t) b * BQ;
            const float dw = __half2float(__ushort_as_half(__ldg((const unsigned short*) blk)));
            const unsigned short* q = (const unsigned short*) (blk + 2) + hf * 8;
            const float4* av = (const float4*) (a + (size_t) j * ff + b * 32 + hf * 16);
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 x = av[i];
                const unsigned short q0 = __ldg(q + 2 * i), q1 = __ldg(q + 2 * i + 1);
                s += (float) (int8_t) (q0 & 0xff) * x.x + (float) (int8_t) (q0 >> 8) * x.y + (float) (int8_t) (q1 & 0xff) * x.z + (float) (int8_t) (q1 >> 8) * x.w;
            }
            sj += dw * s;
        }
        acc += __ldg(w + j) * sj;
    }
    acc = warp_sum_m(acc);
    if (lane == 0) y[d] = acc;
}
// E080: out[3] = 1 / sum_i exp(x_i - out[0]) = the top probability (out[0] = max from argmax_shard).
// RC2-G13 (INV false): out[3] = the sum itself, one vocabulary part's share (the host combines the parts).
template <bool INV>
__global__ void __launch_bounds__(1024) top_prob_k(const float* __restrict__ x, int n, float* __restrict__ out) {
    __shared__ float sh[32];
    const float mx = out[0];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += 1024) s += __expf(x[i] - mx);
    s = warp_sum_m(s);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = warp_sum_m(sh[threadIdx.x]);
        if (threadIdx.x == 0) out[3] = INV ? 1.f / s : s;
    }
}
// E084: h [rows][4][2048] = e [rows][2048] in every stream (token embedding into the residual streams)
__global__ void expand_streams_k(float* __restrict__ h, const float* __restrict__ e) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (i < 8192) h[(size_t) row * 8192 + i] = e[(size_t) row * 2048 + (i & 2047)];
}
}  // namespace

extern "C" int wm_mtp_rms_norm(const float* x, const float* w, float* y, int n, int rows, float eps, void* s) {
    rms_norm_k<<<rows, 1024, 0, (cudaStream_t) s>>>(x, w, y, n, eps);
    return (int) cudaGetLastError();
}
extern "C" int wm_mtp_bcast_add(float* R, const float* h2, const float* e, int rows, void* s) {
    bcast_add_k<<<dim3(32, rows), 256, 0, (cudaStream_t) s>>>(R, h2, e);
    return (int) cudaGetLastError();
}
extern "C" int wm_mtp_gate_up_q8(const void* ex, size_t blob, const int* ids, const int8_t* xq, const float* xd, float* a, int ff, int k, int rows, void* s) {
    gate_up_q8_k<<<dim3((ff + 7) / 8, k, rows), 256, 0, (cudaStream_t) s>>>((const uint8_t*) ex, blob, ids, xq, xd, a, ff);
    return (int) cudaGetLastError();
}
extern "C" int wm_mtp_down_q8(const void* ex, size_t blob, const int* ids, const float* w, const float* a, float* y, int ff, int k, int rows, void* s) {
    if (ff % 32) return 1;
    down_q8_k<<<dim3(2048 / 8, rows), 256, 0, (cudaStream_t) s>>>((const uint8_t*) ex, blob, ids, w, a, y, ff, k);
    return (int) cudaGetLastError();
}
extern "C" int wm_mtp_top_prob(const float* x, int n, float* out, void* s) {
    top_prob_k<true><<<1, 1024, 0, (cudaStream_t) s>>>(x, n, out);
    return (int) cudaGetLastError();
}
extern "C" int wm_mtp_top_sum(const float* x, int n, float* out, void* s) {
    top_prob_k<false><<<1, 1024, 0, (cudaStream_t) s>>>(x, n, out);
    return (int) cudaGetLastError();
}
extern "C" int wm_expand_streams(float* h, const float* e, int rows, void* s) {
    expand_streams_k<<<dim3(32, rows), 256, 0, (cudaStream_t) s>>>(h, e);
    return (int) cudaGetLastError();
}
