// Indexed-attention decode for one token (M3 v0, docs/QWEN4_MATH.md), f32 KV cache, no QSA indexer (exact while the
// context is <= 2048 tokens: the indexer then selects every visible token):
//   attn_prep : per head (16 q + 2 k CTAs, 256 threads): RMSNorm with the folded gamma, partial RoPE on the first
//               `rope_dims` (rotate-half), K and V appended to the cache at `pos`
//   attn_dec  : per q head: scores over positions 0..pos (kv head h / 8), softmax, weighted V, times sigmoid(gate)
#include <cstdint>

namespace {
constexpr int HD = 256, MAXCTX = 2048;   // head counts are runtime (a card of the H2 split holds 8 q / 1 kv head)

__device__ float block_sum256(float v, float* sh) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sh[i];
    return s;
}
__device__ float block_max256(float v, float* sh) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = sh[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) s = fmaxf(s, sh[i]);
    return s;
}

__global__ void __launch_bounds__(256) attn_prep_k(const float* __restrict__ qg, const float* __restrict__ kin, const float* __restrict__ vin,
                                                   const float* __restrict__ qn, const float* __restrict__ kn, float* __restrict__ q,
                                                   float* __restrict__ kc, float* __restrict__ vc, const int* __restrict__ posp, int rope_dims, float base, float eps,
                                                   int NH, int NKV, int in_stride = 0) {
    // E070: blockIdx.y = window row (inputs at row * in_stride, q scratch at row * NH * HD, pos at posp[row])
    const int row = blockIdx.y;
    qg += (size_t) row * in_stride;
    kin += (size_t) row * in_stride;
    vin += (size_t) row * in_stride;
    q += (size_t) row * NH * HD;
    const int pos = posp[row];
    __shared__ float sh[8], buf[HD];
    const int h = blockIdx.x, d = threadIdx.x;
    const bool isq = h < NH;
    const int kh = h - NH;
    const float x = isq ? qg[h * 2 * HD + d] : kin[kh * HD + d];
    const float ms = block_sum256(x * x, sh) / (float) HD;
    buf[d] = x * rsqrtf(ms + eps) * (isq ? qn[d] : kn[d]);
    __syncthreads();
    float y = buf[d];
    const int half = rope_dims / 2;
    if (d < rope_dims) {
        const int i = d < half ? d : d - half;
        const double ang = (double) pos * pow((double) base, -2.0 * i / rope_dims);
        const float c = (float) cos(ang), s = (float) sin(ang);
        y = d < half ? buf[d] * c - buf[d + half] * s : buf[d] * c + buf[d - half] * s;
    }
    if (isq) {
        q[h * HD + d] = y;
    } else {
        kc[((size_t) pos * NKV + kh) * HD + d] = y;
        vc[((size_t) pos * NKV + kh) * HD + d] = vin[kh * HD + d];
    }
}

__global__ void __launch_bounds__(256) attn_dec_k(const float* __restrict__ q, const float* __restrict__ qg, const float* __restrict__ kc,
                                                  const float* __restrict__ vc, float* __restrict__ o, const int* __restrict__ posp, int NH, int NKV,
                                                  int in_stride = 0, int o_stride = 0) {
    const int row = blockIdx.y;   // E070: window row (same arithmetic per row)
    q += (size_t) row * NH * HD;
    qg += (size_t) row * in_stride;
    o += (size_t) row * o_stride;
    const int n_ctx = posp[row] + 1;
    __shared__ float sh[8], qs[HD], sc[MAXCTX];
    const int h = blockIdx.x, g = h / (NH / NKV), t = threadIdx.x;
    qs[t] = q[h * HD + t];
    __syncthreads();
    const float scale = rsqrtf((float) HD);
    float mx = -INFINITY;
    for (int p = t; p < n_ctx; p += 256) {
        const float* kp = kc + ((size_t) p * NKV + g) * HD;
        float s = 0.f;
        for (int d = 0; d < HD; ++d) s += qs[d] * kp[d];
        sc[p] = s * scale;
        mx = fmaxf(mx, sc[p]);
    }
    mx = block_max256(mx, sh);
    float z = 0.f;
    for (int p = t; p < n_ctx; p += 256) {
        sc[p] = __expf(sc[p] - mx);
        z += sc[p];
    }
    z = block_sum256(z, sh);   // also a barrier for sc
    float acc = 0.f;
    for (int p = 0; p < n_ctx; ++p) acc += sc[p] * vc[((size_t) p * NKV + g) * HD + t];
    const float gate = qg[h * 2 * HD + HD + t];
    o[h * HD + t] = acc / z / (1.f + __expf(-gate));
}
}  // namespace

// nh q heads, nkv kv heads (q head h uses kv head h / (nh / nkv)).
// qg [nh][512] = W_q x (q | gate per head), k, v [nkv][256]; q_norm, k_norm [256]; q [nh][256] scratch;
// kc, vc [max_ctx][nkv][256] (written at pos); o [nh][256].
extern "C" int wm_attn_decode(const float* qg, const float* k, const float* v, const float* q_norm, const float* k_norm, float* q, float* kc,
                              float* vc, float* o, const int* pos, int rope_dims, float base, float eps, int nh, int nkv, void* stream) {
    // pos lives in device memory (graph replay at any position); the caller checks pos < MAXCTX
    if (nh % nkv) return 1;
    cudaStream_t s = (cudaStream_t) stream;
    attn_prep_k<<<nh + nkv, 256, 0, s>>>(qg, k, v, q_norm, k_norm, q, kc, vc, pos, rope_dims, base, eps, nh, nkv);
    attn_dec_k<<<nh, 256, 0, s>>>(q, qg, kc, vc, o, pos, nh, nkv);
    return (int) cudaGetLastError();
}

// E070: t window rows in one launch each (prep for every row first: row j reads only positions <= pos[j], all written
// by rows <= j). qg / k / v of row j at + j * in_stride; q scratch [t][nh][256]; o row j at + j * o_stride; pos [t].
extern "C" int wm_attn_decode_rows(const float* qg, const float* k, const float* v, const float* q_norm, const float* k_norm, float* q, float* kc,
                                   float* vc, float* o, const int* pos, int rope_dims, float base, float eps, int nh, int nkv, int t, int in_stride,
                                   int o_stride, void* stream) {
    if (nh % nkv || t < 1 || t > 8) return 1;
    cudaStream_t s = (cudaStream_t) stream;
    attn_prep_k<<<dim3(nh + nkv, t), 256, 0, s>>>(qg, k, v, q_norm, k_norm, q, kc, vc, pos, rope_dims, base, eps, nh, nkv, in_stride);
    attn_dec_k<<<dim3(nh, t), 256, 0, s>>>(q, qg, kc, vc, o, pos, nh, nkv, in_stride, o_stride);
    return (int) cudaGetLastError();
}
