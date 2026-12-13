// PLE block on the device (docs/QWEN4_MATH.md, HF Qwen4ExpTextPLELayer), after the host has gathered the token's
// n-gram embedding rows (the row ids depend only on tokens) and the device has run key = W_k emb [8192], value =
// W_v emb [2048]:
//   ple_mix  (4 CTAs, stream s): kn = rms(key_s) * gk_s, qn = rms(h_s) * gq_s, g = (kn . qn) / sqrt(D),
//            g = sign(g) sqrt(max(|g|, 1e-6)), gv_s = sigmoid(g) * value, gvn_s = rms(gv_s) * gc_s
//   ple_conv (per channel c): h += gv + silu(sum_j w[c][j] * X[p - 3 (3 - j)]), X[p] = gvn; X[<0] = 0; ring of 9
#include <cstdint>

namespace {
constexpr int D = 2048, HC = 4, H = D * HC, KERN = 4, DIL = 3;
// E057: 16 slots (>= 9 + 4 - 1): rejected rows of a verify window at positions q..q+3 overwrite slots of q-16..q-13,
// which no later position reads (reads go back 9), so rollback needs no ring snapshot.
constexpr int RING = 16;

__device__ float block_sum(float v, float* sh) {   // 256 threads
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sh[i];
    __syncthreads();
    return s;
}

__global__ void __launch_bounds__(256) ple_mix_k(const float* __restrict__ key, const float* __restrict__ value, const float* __restrict__ h,
                                                 const float* __restrict__ gk, const float* __restrict__ gq, const float* __restrict__ gc,
                                                 float* __restrict__ gv, float* __restrict__ gvn, float eps) {
    __shared__ float sh[8];
    const int s = blockIdx.x, t = threadIdx.x, base = s * D;
    float kv[8], hv[8], ssk = 0.f, ssh = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        kv[i] = key[base + t + 256 * i];
        hv[i] = h[base + t + 256 * i];
        ssk += kv[i] * kv[i];
        ssh += hv[i] * hv[i];
    }
    const float rk = rsqrtf(block_sum(ssk, sh) / D + eps), rh = rsqrtf(block_sum(ssh, sh) / D + eps);
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = base + t + 256 * i;
        dot += kv[i] * rk * gk[c] * hv[i] * rh * gq[c];
    }
    float g = block_sum(dot, sh) / sqrtf((float) D);
    g = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
    const float sg = 1.f / (1.f + __expf(-g));
    float vv[8], ssv = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vv[i] = sg * value[t + 256 * i];
        ssv += vv[i] * vv[i];
    }
    const float rv = rsqrtf(block_sum(ssv, sh) / D + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = base + t + 256 * i;
        gv[c] = vv[i];
        gvn[c] = vv[i] * rv * gc[c];
    }
}

__global__ void ple_conv_k(const float* __restrict__ gv, const float* __restrict__ gvn, const float* __restrict__ w, float* __restrict__ ring,
                           float* __restrict__ h, const int* __restrict__ posp) {
    const int pos = *posp;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H) return;
    const float x0 = gvn[c];
    float acc = w[c * KERN + KERN - 1] * x0;
#pragma unroll
    for (int j = 0; j < KERN - 1; ++j) {
        const int back = (KERN - 1 - j) * DIL;
        if (pos - back >= 0) acc += w[c * KERN + j] * ring[(size_t) ((pos - back) % RING) * H + c];
    }
    ring[(size_t) (pos % RING) * H + c] = x0;
    h[c] += gv[c] + acc / (1.f + __expf(-acc));
}

// ---- T018: the block over t consecutive prompt rows in three launches instead of 2 t. Per row the same expressions as
// ple_mix_k / ple_conv_k; instead of gv / gvn rows only their two scalars per (row, stream) are kept, gate and 1 / rms, and
// the products are redone where needed (__fmul_rn: never fused, as when they were stored): bitwise equal.
__global__ void __launch_bounds__(256) ple_mix_rows_k(const float* __restrict__ key, const float* __restrict__ value, const float* __restrict__ h,
                                                      const float* __restrict__ gk, const float* __restrict__ gq, float2* __restrict__ sr, float eps) {
    __shared__ float sh[8];
    const int s = blockIdx.x, row = blockIdx.y, t = threadIdx.x, base = s * D;
    const float *kr = key + (size_t) row * H, *hr = h + (size_t) row * H, *vr = value + (size_t) row * D;
    float kv[8], hv[8], ssk = 0.f, ssh = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        kv[i] = kr[base + t + 256 * i];
        hv[i] = hr[base + t + 256 * i];
        ssk += kv[i] * kv[i];
        ssh += hv[i] * hv[i];
    }
    const float rk = rsqrtf(block_sum(ssk, sh) / D + eps), rh = rsqrtf(block_sum(ssh, sh) / D + eps);
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = base + t + 256 * i;
        dot += kv[i] * rk * gk[c] * hv[i] * rh * gq[c];
    }
    float g = block_sum(dot, sh) / sqrtf((float) D);
    g = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
    const float sg = 1.f / (1.f + __expf(-g));
    float ssv = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float vv = __fmul_rn(sg, vr[t + 256 * i]);
        ssv += vv * vv;
    }
    const float rv = rsqrtf(block_sum(ssv, sh) / D + eps);
    if (t == 0) sr[(size_t) row * HC + s] = make_float2(sg, rv);
}
// X of chunk row i, channel c
__device__ __forceinline__ float ple_x(const float* value, const float* gc, const float2* sr, int i, int c) {
    const float2 q = sr[(size_t) i * HC + c / D];
    return __fmul_rn(__fmul_rn(__fmul_rn(q.x, value[(size_t) i * D + c % D]), q.y), gc[c]);
}
// grid (H / 256, t); rows before the chunk come from the ring (positions back to pos0 - 9, not yet overwritten)
__global__ void __launch_bounds__(256) ple_conv_rows_k(const float* __restrict__ value, const float* __restrict__ gc, const float2* __restrict__ sr,
                                                       const float* __restrict__ w, const float* __restrict__ ring, float* __restrict__ h, const int* __restrict__ posp) {
    const int c = blockIdx.x * 256 + threadIdx.x, i = blockIdx.y, pos = *posp + i;
    float acc = w[c * KERN + KERN - 1] * ple_x(value, gc, sr, i, c);
#pragma unroll
    for (int j = 0; j < KERN - 1; ++j) {
        const int back = (KERN - 1 - j) * DIL;
        if (pos - back >= 0) acc += w[c * KERN + j] * (i >= back ? ple_x(value, gc, sr, i - back, c) : ring[(size_t) ((pos - back) % RING) * H + c]);
    }
    h[(size_t) i * H + c] += __fmul_rn(sr[(size_t) i * HC + c / D].x, value[(size_t) i * D + c % D]) + acc / (1.f + __expf(-acc));
}
// the ring after the chunk: its last RING rows. grid (H / 256, min(t, RING))
__global__ void __launch_bounds__(256) ple_ring_rows_k(const float* __restrict__ value, const float* __restrict__ gc, const float2* __restrict__ sr,
                                                       float* __restrict__ ring, const int* __restrict__ posp, int t) {
    const int c = blockIdx.x * 256 + threadIdx.x, i = t - 1 - blockIdx.y;
    ring[(size_t) ((*posp + i) % RING) * H + c] = ple_x(value, gc, sr, i, c);
}
static float2* g_sr[8] = {};   // [cap][HC] per device
static int g_sr_cap[8] = {};
}  // namespace

// key [t][H], value [t][D], h [t][H], *pos = the first row's position (rows consecutive)
extern "C" int wm_ple_rows(const float* key, const float* value, const float* gk, const float* gq, const float* gc, const float* conv_w,
                           float* ring, float* h, const int* pos, float eps, int t, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    int dev = 0;
    cudaGetDevice(&dev);
    if (t > g_sr_cap[dev]) {
        if (g_sr[dev]) cudaFree(g_sr[dev]);   // synchronises with the launches that use it
        g_sr_cap[dev] = 0;
        if (cudaMalloc(&g_sr[dev], sizeof(float2) * HC * (size_t) t)) return 2;
        g_sr_cap[dev] = t;
    }
    float2* sr = g_sr[dev];
    ple_mix_rows_k<<<dim3(HC, t), 256, 0, s>>>(key, value, h, gk, gq, sr, eps);
    ple_conv_rows_k<<<dim3(H / 256, t), 256, 0, s>>>(value, gc, sr, conv_w, ring, h, pos);
    ple_ring_rows_k<<<dim3(H / 256, t < RING ? t : RING), 256, 0, s>>>(value, gc, sr, ring, pos, t);
    return (int) cudaGetLastError();
}

extern "C" int wm_ple(const float* key, const float* value, const float* gk, const float* gq, const float* gc, const float* conv_w, float* gv,
                      float* gvn, float* ring, float* h, const int* pos, float eps, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    ple_mix_k<<<HC, 256, 0, s>>>(key, value, h, gk, gq, gc, gv, gvn, eps);
    ple_conv_k<<<H / 256, 256, 0, s>>>(gv, gvn, conv_w, ring, h, pos);
    return (int) cudaGetLastError();
}
