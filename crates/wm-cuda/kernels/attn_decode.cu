// Indexed-attention decode for one token (M3 v0, docs/QWEN4_MATH.md), f32 KV cache, no QSA indexer (exact while the
// context is <= 2048 tokens: the indexer then selects every visible token):
//   attn_prep : per head (16 q + 2 k CTAs, 256 threads): RMSNorm with the folded gamma, partial RoPE on the first
//               `rope_dims` (rotate-half), K and V appended to the cache at `pos`
//   attn_dec  : per q head: scores over positions 0..pos (kv head h / 8), softmax, weighted V, times sigmoid(gate)
#include <cstdint>
#include <cstdlib>
#include <cuda_fp16.h>
#include "cc.cuh"

namespace {
constexpr int HD = 256, MAXCTX = 2048;
// V1 (vision): interleaved M-RoPE (upstream engine/include/strata/kernels/mrope.hpp at the pin, ggml IMROPE, sections
// 11/11/10): null (the default) = the rotary position is the cell, exactly as before. Set, it is this device's int32
// [cells][3] (t, h, w) table and rotary pair i (0 .. rope_dims/2-1) turns by tab[cell * 3 + i % 3]. Only the angle
// reads it: KV rows, paging and the causal limit stay cell indices.
__device__ const int* g_mrope = nullptr;
__device__ __forceinline__ int mrope_pos(int cell, int pair) {
    const int* t = g_mrope;
    return t ? __ldg(t + (size_t) cell * 3 + pair % 3) : cell;
}
// head counts are runtime (a card of the H2 split holds 8 q / 1 kv head)


// E109: KV cache element type (WM_KV=f16 opt-in: half the memory and read bandwidth; f32 default)
// RC2-G4 (default; `WM_ATTN_LAT=0` reverts) selects the load-ahead small-t selection kernels (same arithmetic).
static bool lat() {
    static const bool v = [] { const char* e = getenv("WM_ATTN_LAT"); return !(e && e[0] == '0'); }();
    return v;
}
template <typename T> __device__ __forceinline__ float kvld(const T* p);
template <> __device__ __forceinline__ float kvld<float>(const float* p) { return *p; }
template <> __device__ __forceinline__ float kvld<__half>(const __half* p) { return __half2float(*p); }
template <typename T> __device__ __forceinline__ void kvst(T* p, float v);
template <> __device__ __forceinline__ void kvst<float>(float* p, float v) { *p = v; }
template <> __device__ __forceinline__ void kvst<__half>(__half* p, float v) { *p = __float2half_rn(v); }
__device__ __forceinline__ float4 kvld4(const float* p) { return __ldg((const float4*) p); }
__device__ __forceinline__ float4 kvld4(const __half* p) {
    const uint2 u = __ldg((const uint2*) p);
    const float2 a = __half22float2(*(const __half2*) &u.x), b = __half22float2(*(const __half2*) &u.y);
    return make_float4(a.x, a.y, b.x, b.y);
}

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

template <typename KT = float, typename VT = KT>
__global__ void __launch_bounds__(256) attn_prep_k(const float* __restrict__ qg, const float* __restrict__ kin, const float* __restrict__ vin,
                                                   const float* __restrict__ qn, const float* __restrict__ kn, float* __restrict__ q,
                                                   KT* __restrict__ kc, VT* __restrict__ vc, const int* __restrict__ posp, int rope_dims, float base, float eps,
                                                   int NH, int NKV, int in_stride = 0, const int* __restrict__ pt = nullptr,
                                                   void* const* __restrict__ hk = nullptr, void* const* __restrict__ hv = nullptr, int ring = 0) {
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
        const double ang = (double) mrope_pos(pos, i) * pow((double) base, -2.0 * i / rope_dims);
        const float c = (float) cos(ang), s = (float) sin(ang);
        y = d < half ? buf[d] * c - buf[d + half] * s : buf[d] * c + buf[d - half] * s;
    }
    if (isq) {
        q[h * HD + d] = y;
    } else {
        // C2: paged KV writes the host copy always and the pool slot only when the page is resident
        long long row = ring ? pos % ring : pos;  // C5: the drafter's ring cache (absolute positions for RoPE)
        if (pt) {
            const int sl = pt[pos >> 2];
            row = sl >= 0 ? (long long) sl * 4 + (pos & 3) : -1;
        }
        const float vv = vin[kh * HD + d];
        if (row >= 0) {
            kvst(kc + ((size_t) row * NKV + kh) * HD + d, y);
            kvst(vc + ((size_t) row * NKV + kh) * HD + d, vv);
        }
        if (hk) {
            constexpr int SEGB = 14, SEGM = (1 << SEGB) - 1;
            kvst((KT*) hk[pos >> SEGB] + ((size_t) (pos & SEGM) * NKV + kh) * HD + d, y);
            kvst((VT*) hv[pos >> SEGB] + ((size_t) (pos & SEGM) * NKV + kh) * HD + d, vv);
        }
    }
}

// E071: scores for the 8 q heads of one kv head over 32 positions per CTA: the K tile [32][256] and the 8 q rows are
// loaded once, coalesced, into padded shared memory; thread (position, head) runs the same d-ordered chain.
template <typename KT = float>
__global__ void __launch_bounds__(256) attn_score8_k(const float* __restrict__ q, const KT* __restrict__ kc, float* __restrict__ scg,
                                                     const int* __restrict__ posp, int NH, int NKV) {
    const int row = blockIdx.y, g = blockIdx.z, t = threadIdx.x;
    const int n_ctx = posp[row] + 1, p0 = blockIdx.x * 32;
    if (p0 >= n_ctx || n_ctx > MAXCTX) return;  // A3: rows past MAXCTX take the sparse path
    __shared__ float kt[32][HD + 1], qs[8][HD + 1];
    for (int i = t; i < 8 * HD; i += 256) qs[i / HD][i % HD] = q[((size_t) row * NH + g * 8 + i / HD) * HD + i % HD];
    for (int i = t; i < 32 * HD; i += 256) {
        const int pr = p0 + i / HD;
        kt[i / HD][i % HD] = pr < n_ctx ? kvld(kc + ((size_t) pr * NKV + g) * HD + i % HD) : 0.f;
    }
    __syncthreads();
    const int h = t & 7, pl = t >> 3, p = p0 + pl;
    if (p >= n_ctx) return;
    const float scale = rsqrtf((float) HD);
    float s = 0.f;
    for (int d = 0; d < HD; ++d) s += qs[h][d] * kt[pl][d];
    scg[((size_t) row * NH + g * 8 + h) * MAXCTX + p] = s * scale;
}
template <typename KT = float, typename VT = KT>
__global__ void __launch_bounds__(256) attn_dec_k(const float* __restrict__ q, const float* __restrict__ qg, const KT* __restrict__ kc,
                                                  const VT* __restrict__ vc, float* __restrict__ o, const int* __restrict__ posp, int NH, int NKV,
                                                  int in_stride = 0, int o_stride = 0, const float* __restrict__ scg = nullptr) {
    const int row = blockIdx.y;   // E070: window row (same arithmetic per row)
    q += (size_t) row * NH * HD;
    qg += (size_t) row * in_stride;
    o += (size_t) row * o_stride;
    const int n_ctx = posp[row] + 1;
    if (n_ctx > MAXCTX) return;  // A3: rows past MAXCTX take the sparse path (attn_sel_*)
    __shared__ float sh[8], qs[HD], sc[MAXCTX];
    const int h = blockIdx.x, g = h / (NH / NKV), t = threadIdx.x;
    qs[t] = q[h * HD + t];
    __syncthreads();
    const float scale = rsqrtf((float) HD);
    float mx = -INFINITY;
    if (scg) {
        // E071: scores precomputed by attn_score8_k (bit-identical chains)
        const float* sg = scg + ((size_t) row * NH + h) * MAXCTX;
        for (int p = t; p < n_ctx; p += 256) {
            sc[p] = sg[p];
            mx = fmaxf(mx, sc[p]);
        }
    } else
    for (int p = t; p < n_ctx; p += 256) {
        const KT* kp = kc + ((size_t) p * NKV + g) * HD;
        float s = 0.f;
        for (int d = 0; d < HD; ++d) s += qs[d] * kvld(kp + d);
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
    for (int p = 0; p < n_ctx; ++p) acc += sc[p] * kvld(vc + ((size_t) p * NKV + g) * HD + t);
    const float gate = qg[h * 2 * HD + HD + t];
    o[h * HD + t] = acc / z / (1.f + __expf(-gate));
}
// ---- A3: attention over an index list (the QSA selection), split-K ----
constexpr int NSEL = 2051, SEL_STRIDE = 2052, SPLIT = 256, NSPLIT = (NSEL + SPLIT - 1) / SPLIT;
// listed positions of a row: all n_ctx while n_ctx <= NSEL, else 512 groups + the open tail
__device__ __forceinline__ int n_sel(int n_ctx) { return n_ctx <= NSEL ? n_ctx : 2048 + n_ctx % 4; }

// grid (ceil(NSEL / 32), t, nkv): scores of the 8 q heads of kv head g over 32 listed positions (as attn_score8_k)
template <typename KT = float>
__global__ void __launch_bounds__(256) attn_sel_score_k(const float* __restrict__ q, const KT* __restrict__ kc, const int* __restrict__ sel,
                                                        float* __restrict__ scs, const int* __restrict__ posp, int NH, int NKV, int dense_skip) {
    const int row = blockIdx.y, g = blockIdx.z, t = threadIdx.x;
    const int n_ctx = posp[row] + 1, j0 = blockIdx.x * 32;
    if (dense_skip > 0 && n_ctx <= MAXCTX) return;
    const int ns = n_sel(n_ctx);
    if (j0 >= ns) return;
    const int* sl = sel + (size_t) row * NSEL;
    __shared__ float kt[32][HD + 1], qs[8][HD + 1];
    for (int i = t; i < 8 * HD; i += 256) qs[i / HD][i % HD] = q[((size_t) row * NH + g * 8 + i / HD) * HD + i % HD];
    for (int i = t; i < 32 * HD; i += 256) {
        const int jj = j0 + i / HD;
        kt[i / HD][i % HD] = jj < ns ? kvld(kc + ((size_t) sl[jj] * NKV + g) * HD + i % HD) : 0.f;
    }
    __syncthreads();
    const int h = t & 7, jl = t >> 3, jj = j0 + jl;
    if (jj >= ns) return;
    const float scale = rsqrtf((float) HD);
    float s = 0.f;
    for (int d = 0; d < HD; ++d) s += qs[h][d] * kt[jl][d];
    scs[((size_t) row * NH + g * 8 + h) * SEL_STRIDE + jj] = s * scale;
}
// grid (nh, t, NSPLIT), 256 threads (d): partial softmax-weighted V over one split of 256 listed positions
// part [t][nh][NSPLIT][2 + HD] = (max, sum of exp, acc[HD])
template <typename VT = float>
__global__ void __launch_bounds__(256) attn_sel_pv_k(const float* __restrict__ scs, const VT* __restrict__ vc, const int* __restrict__ sel,
                                                     float* __restrict__ part, const int* __restrict__ posp, int NH, int NKV, int dense_skip) {
    const int h = blockIdx.x, row = blockIdx.y, sp = blockIdx.z, t = threadIdx.x;
    const int n_ctx = posp[row] + 1;
    if (dense_skip > 0 && n_ctx <= MAXCTX) return;
    const int ns = n_sel(n_ctx), j0 = sp * SPLIT;
    if (j0 >= ns) return;
    const int j1 = min(ns, j0 + SPLIT), g = h / (NH / NKV);
    float* pp = part + (((size_t) row * NH + h) * NSPLIT + sp) * (2 + HD);
    __shared__ float e[SPLIT], sh[8];
    __shared__ int ps[SPLIT];
    const float* sc = scs + ((size_t) row * NH + h) * SEL_STRIDE;
    const int jj = j0 + t;
    float m = -INFINITY;
    if (jj < j1) {
        e[t] = sc[jj];
        ps[t] = sel[(size_t) row * NSEL + jj];
        m = e[t];
    }
    m = block_max256(m, sh);
    float z = 0.f;
    if (jj < j1) {
        e[t] = expf(e[t] - m);
        z = e[t];
    }
    z = block_sum256(z, sh);  // also a barrier for e / ps
    float acc = 0.f;
    for (int i = 0; i < j1 - j0; ++i) acc += e[i] * kvld(vc + ((size_t) ps[i] * NKV + g) * HD + t);
    pp[2 + t] = acc;
    if (t == 0) {
        pp[0] = m;
        pp[1] = z;
    }
}
// RC2-G4: attn_sel_score_k / attn_sel_pv_k with the same arithmetic in the same order, loads issued ahead: the 32
// listed positions' indices are staged in shared memory first and the K tile is fetched with independent unrolled loads
// (half2 for f16 keys), so a thread has its 16-32 gathers in flight at once instead of one index + one key at a time.
template <typename KT>
__device__ __forceinline__ void kt_fill(float (*kt)[HD + 1], const KT* __restrict__ kc, const int* ix, int nvalid, int g, int NKV, int t);
template <>
__device__ __forceinline__ void kt_fill<__half>(float (*kt)[HD + 1], const __half* __restrict__ kc, const int* ix, int nvalid, int g, int NKV, int t) {
    constexpr int PAIRS = HD / 2, PER = 32 * PAIRS / 256;   // 16 half2 per thread
    __half2 v[PER];
#pragma unroll
    for (int u = 0; u < PER; ++u) {
        const int i = t + u * 256, jl = i / PAIRS, d2 = i % PAIRS;
        v[u] = jl < nvalid ? __ldg((const __half2*) (kc + ((size_t) ix[jl] * NKV + g) * HD) + d2) : __float2half2_rn(0.f);
    }
#pragma unroll
    for (int u = 0; u < PER; ++u) {
        const int i = t + u * 256, jl = i / PAIRS, d2 = i % PAIRS;
        kt[jl][2 * d2] = __low2float(v[u]);
        kt[jl][2 * d2 + 1] = __high2float(v[u]);
    }
}
template <>
__device__ __forceinline__ void kt_fill<float>(float (*kt)[HD + 1], const float* __restrict__ kc, const int* ix, int nvalid, int g, int NKV, int t) {
    constexpr int PER = 32 * HD / 256;   // 32 floats per thread
    float v[PER];
#pragma unroll
    for (int u = 0; u < PER; ++u) {
        const int i = t + u * 256, jl = i / HD, d = i % HD;
        v[u] = jl < nvalid ? __ldg(kc + ((size_t) ix[jl] * NKV + g) * HD + d) : 0.f;
    }
#pragma unroll
    for (int u = 0; u < PER; ++u) {
        const int i = t + u * 256;
        kt[i / HD][i % HD] = v[u];
    }
}
template <typename KT = float>
__global__ void __launch_bounds__(256) attn_sel_score_l_k(const float* __restrict__ q, const KT* __restrict__ kc, const int* __restrict__ sel,
                                                          float* __restrict__ scs, const int* __restrict__ posp, int NH, int NKV, int dense_skip) {
    const int row = blockIdx.y, g = blockIdx.z, t = threadIdx.x;
    const int n_ctx = posp[row] + 1, j0 = blockIdx.x * 32;
    if (dense_skip > 0 && n_ctx <= MAXCTX) return;
    const int ns = n_sel(n_ctx);
    if (j0 >= ns) return;
    const int* sl = sel + (size_t) row * NSEL;
    __shared__ float kt[32][HD + 1], qs[8][HD + 1];
    __shared__ int ix[32];
    const int nvalid = min(32, ns - j0);
    if (t < 32) ix[t] = t < nvalid ? sl[j0 + t] : 0;
    {
        float qv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = t + u * 256;
            qv[u] = __ldg(q + ((size_t) row * NH + g * 8 + i / HD) * HD + i % HD);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = t + u * 256;
            qs[i / HD][i % HD] = qv[u];
        }
    }
    __syncthreads();
    kt_fill<KT>(kt, kc, ix, nvalid, g, NKV, t);
    __syncthreads();
    const int h = t & 7, jl = t >> 3, jj = j0 + jl;
    if (jj >= ns) return;
    const float scale = rsqrtf((float) HD);
    float s = 0.f;
    for (int d = 0; d < HD; ++d) s += qs[h][d] * kt[jl][d];
    scs[((size_t) row * NH + g * 8 + h) * SEL_STRIDE + jj] = s * scale;
}
template <typename VT = float>
__global__ void __launch_bounds__(256) attn_sel_pv_l_k(const float* __restrict__ scs, const VT* __restrict__ vc, const int* __restrict__ sel,
                                                       float* __restrict__ part, const int* __restrict__ posp, int NH, int NKV, int dense_skip) {
    const int h = blockIdx.x, row = blockIdx.y, sp = blockIdx.z, t = threadIdx.x;
    const int n_ctx = posp[row] + 1;
    if (dense_skip > 0 && n_ctx <= MAXCTX) return;
    const int ns = n_sel(n_ctx), j0 = sp * SPLIT;
    if (j0 >= ns) return;
    const int j1 = min(ns, j0 + SPLIT), g = h / (NH / NKV);
    float* pp = part + (((size_t) row * NH + h) * NSPLIT + sp) * (2 + HD);
    __shared__ float e[SPLIT], sh[8];
    __shared__ int ps[SPLIT];
    const float* sc = scs + ((size_t) row * NH + h) * SEL_STRIDE;
    const int jj = j0 + t;
    float m = -INFINITY;
    if (jj < j1) {
        e[t] = sc[jj];
        ps[t] = sel[(size_t) row * NSEL + jj];
        m = e[t];
    }
    m = block_max256(m, sh);
    float z = 0.f;
    if (jj < j1) {
        e[t] = expf(e[t] - m);
        z = e[t];
    }
    z = block_sum256(z, sh);  // also a barrier for e / ps
    float acc = 0.f;
    const int n = j1 - j0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = kvld(vc + ((size_t) ps[i + u] * NKV + g) * HD + t);
#pragma unroll
        for (int u = 0; u < 8; ++u) acc += e[i + u] * v[u];
    }
    for (; i < n; ++i) acc += e[i] * kvld(vc + ((size_t) ps[i] * NKV + g) * HD + t);
    pp[2 + t] = acc;
    if (t == 0) {
        pp[0] = m;
        pp[1] = z;
    }
}
// RC2-G7 (default; `WM_ATTN_HG=0` reverts): attn_sel_pv_k for NHG heads of one kv head per CTA. Thread = dim d; each V element is loaded
// once and feeds NHG accumulators. Every head's softmax (block_max256 / block_sum256) and its accumulation over the
// listed positions run in the original order, so part[] is bit-identical (bench/kern/attn_bench.cu). grid (nh / NHG, t, NSPLIT)
template <typename VT, int NHG>
__global__ void __launch_bounds__(256) attn_sel_pv_hg_k(const float* __restrict__ scs, const VT* __restrict__ vc, const int* __restrict__ sel,
                                                        float* __restrict__ part, const int* __restrict__ posp, int NH, int NKV, int dense_skip) {
    const int h0 = blockIdx.x * NHG, row = blockIdx.y, sp = blockIdx.z, t = threadIdx.x;
    const int n_ctx = posp[row] + 1;
    if (dense_skip > 0 && n_ctx <= MAXCTX) return;
    const int ns = n_sel(n_ctx), j0 = sp * SPLIT;
    if (j0 >= ns) return;
    const int j1 = min(ns, j0 + SPLIT), g = h0 / (NH / NKV);
    __shared__ float e[NHG][SPLIT], sh[8], mz[NHG][2];
    __shared__ int ps[SPLIT];
    const int jj = j0 + t;
    if (jj < j1) ps[t] = sel[(size_t) row * NSEL + jj];
#pragma unroll 1
    for (int k = 0; k < NHG; ++k) {
        const float* sc = scs + ((size_t) row * NH + h0 + k) * SEL_STRIDE;
        float m = -INFINITY;
        if (jj < j1) {
            e[k][t] = sc[jj];
            m = e[k][t];
        }
        m = block_max256(m, sh);
        float z = 0.f;
        if (jj < j1) {
            e[k][t] = expf(e[k][t] - m);
            z = e[k][t];
        }
        z = block_sum256(z, sh);
        if (t == 0) {
            mz[k][0] = m;
            mz[k][1] = z;
        }
    }
    __syncthreads();
    float acc[NHG];
#pragma unroll
    for (int k = 0; k < NHG; ++k) acc[k] = 0.f;
    const int n = j1 - j0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = kvld(vc + ((size_t) ps[i + u] * NKV + g) * HD + t);
#pragma unroll
        for (int u = 0; u < 8; ++u)
#pragma unroll
            for (int k = 0; k < NHG; ++k) acc[k] += e[k][i + u] * v[u];
    }
    for (; i < n; ++i) {
        const float v = kvld(vc + ((size_t) ps[i] * NKV + g) * HD + t);
#pragma unroll
        for (int k = 0; k < NHG; ++k) acc[k] += e[k][i] * v;
    }
#pragma unroll
    for (int k = 0; k < NHG; ++k) {
        float* pp = part + (((size_t) row * NH + h0 + k) * NSPLIT + sp) * (2 + HD);
        pp[2 + t] = acc[k];
        if (t == 0) {
            pp[0] = mz[k][0];
            pp[1] = mz[k][1];
        }
    }
}
// T106 scores: a thread owns one listed position and the 8 q heads of its kv head: the K row stays in registers (32 dims at a time, 64 more requested), q is
// broadcast from shared memory. Per output the fma chain of attn_sel_score_l_k (d ascending). grid (ceil(NSEL / B), t, nkv)
__global__ void __launch_bounds__(128) attn_sel_score3_k(const float* __restrict__ q, const __half* __restrict__ kc, const int* __restrict__ sel, float* __restrict__ scs, const int* __restrict__ posp, int NH, int NKV, int dense_skip) {
    const int B = blockDim.x, row = blockIdx.y, g = blockIdx.z, t = threadIdx.x, n_ctx = posp[row] + 1, j0 = blockIdx.x * B, jj = j0 + t;
    if (dense_skip > 0 && n_ctx <= MAXCTX) return;
    const int ns = n_sel(n_ctx);
    if (j0 >= ns) return;
    __shared__ float4 qs[8][HD / 4];
    const int p = __ldg(sel + (size_t) row * NSEL + (jj < ns ? jj : j0));
    for (int i = t; i < 8 * HD / 4; i += B) qs[i / (HD / 4)][i % (HD / 4)] = __ldg((const float4*) (q + ((size_t) row * NH + g * 8) * HD) + i);
    const uint4* kp = (const uint4*) (kc + ((size_t) p * NKV + g) * HD);
    uint4 k0[4], k1[4], k2[4]; float s[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) k0[i] = __ldg(kp + i), k1[i] = __ldg(kp + 4 + i), k2[i] = __ldg(kp + 8 + i);
#pragma unroll
    for (int h = 0; h < 8; ++h) s[h] = 0.f;
    __syncthreads();
#pragma unroll 1
    for (int c = 0; c < HD / 32; ++c) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w[4] = {k0[i].x, k0[i].y, k0[i].z, k0[i].w}; float v[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) { const float2 f = __half22float2(*(const __half2*) &w[j]); v[2 * j] = f.x, v[2 * j + 1] = f.y; }
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float4 a = qs[h][c * 8 + i * 2], b = qs[h][c * 8 + i * 2 + 1]; float z = s[h];
                z = fmaf(a.x, v[0], z), z = fmaf(a.y, v[1], z), z = fmaf(a.z, v[2], z), z = fmaf(a.w, v[3], z), z = fmaf(b.x, v[4], z), z = fmaf(b.y, v[5], z), z = fmaf(b.z, v[6], z), z = fmaf(b.w, v[7], z);
                s[h] = z;
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) { k0[i] = k1[i], k1[i] = k2[i]; if (c < HD / 32 - 3) k2[i] = __ldg(kp + 4 * (c + 3) + i); }
    }
    if (jj >= ns) return;
    const float scale = rsqrtf((float) HD);
#pragma unroll
    for (int h = 0; h < 8; ++h) scs[((size_t) row * NH + g * 8 + h) * SEL_STRIDE + jj] = s[h] * scale;
}
// T106 value sums: attn_sel_pv_hg_k with the heads' softmax reduced together (3 barriers instead of 32), 48 V loads in flight, and the HD dims of a split over
// HD / B blocks. A thread holds HD / B positions of the softmax, each reduced over its original warp of 32. Positions past the end of the list get weight +0 and
// the first position's V: acc starts at +0, so acc + 0 * v leaves every bit of it. grid (nh / NHG * HD / B, t, NSPLIT)
template <int NHG, int B>
__global__ void __launch_bounds__(B) attn_sel_pv3_k(const float* __restrict__ scs, const __half* __restrict__ vc, const int* __restrict__ sel, float* __restrict__ part, const int* __restrict__ posp, int NH, int NKV, int dense_skip) {
    constexpr int P = SPLIT / B, DB = HD / B, L = 16, F4 = NHG / 4;
    const int h0 = blockIdx.x / DB * NHG, d0 = blockIdx.x % DB * B, row = blockIdx.y, sp = blockIdx.z, t = threadIdx.x, lane = t & 31, w = t >> 5, n_ctx = posp[row] + 1;
    if (dense_skip > 0 && n_ctx <= MAXCTX) return;
    const int ns = n_sel(n_ctx), j0 = sp * SPLIT;
    if (j0 >= ns) return;
    const int n = min(ns - j0, SPLIT), g = h0 / (NH / NKV);
    __shared__ __align__(16) float e[SPLIT][NHG]; __shared__ float sh[NHG][8]; __shared__ __align__(16) uint32_t off[SPLIT];   // V byte offsets / 2
    float v[P][NHG], m[NHG], z[NHG];
#pragma unroll
    for (int u = 0; u < P; ++u) {
        const int i = t + u * B, q = i < n ? i : 0;
        off[i] = ((uint32_t) __ldg(sel + (size_t) row * NSEL + j0 + q) * NKV + g) * HD + d0;
#pragma unroll
        for (int k = 0; k < NHG; ++k) { const float x = __ldg(scs + ((size_t) row * NH + h0 + k) * SEL_STRIDE + j0 + q); v[u][k] = i < n ? x : -INFINITY; }
    }
#pragma unroll
    for (int k = 0; k < NHG; ++k) {
        float x = v[0][k];
#pragma unroll
        for (int u = 1; u < P; ++u) x = fmaxf(x, v[u][k]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
        if (lane == 0) sh[k][w] = x;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NHG; ++k) { m[k] = sh[k][0];
#pragma unroll
        for (int i = 1; i < B / 32; ++i) m[k] = fmaxf(m[k], sh[k][i]); }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < P; ++u)
#pragma unroll
        for (int k = 0; k < NHG; ++k) {
            float x = expf(v[u][k] - m[k]);   // exp(-inf) = +0 past the end
            e[t + u * B][k] = x;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
            if (lane == 0) sh[k][u * (B / 32) + w] = x;
        }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NHG; ++k) { z[k] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) z[k] += sh[k][i]; }
    float acc[NHG];
#pragma unroll
    for (int k = 0; k < NHG; ++k) acc[k] = 0.f;
    {
        __half a[L], b[L], c[L]; const __half* vp = vc + t;
        auto fetch = [&](__half* o, int i) {
#pragma unroll
            for (int u = 0; u < L; u += 4) { const uint4 q = *(const uint4*) &off[i + u]; o[u] = __ldg(vp + q.x), o[u + 1] = __ldg(vp + q.y), o[u + 2] = __ldg(vp + q.z), o[u + 3] = __ldg(vp + q.w); }
        };
        fetch(a, 0), fetch(b, L), fetch(c, 2 * L);
#pragma unroll 1
        for (int i = 0; i < SPLIT; i += L) {
#pragma unroll
            for (int u = 0; u < L; ++u) {
                const float x = __half2float(a[u]);
#pragma unroll
                for (int f = 0; f < F4; ++f) { const float4 q = *(const float4*) &e[i + u][4 * f]; acc[4 * f] += q.x * x, acc[4 * f + 1] += q.y * x, acc[4 * f + 2] += q.z * x, acc[4 * f + 3] += q.w * x; }
            }
#pragma unroll
            for (int u = 0; u < L; ++u) a[u] = b[u], b[u] = c[u];
            if (i + 3 * L < SPLIT) fetch(c, i + 3 * L);
        }
    }
#pragma unroll
    for (int k = 0; k < NHG; ++k) {
        float* pp = part + (((size_t) row * NH + h0 + k) * NSPLIT + sp) * (2 + HD);
        pp[2 + d0 + t] = acc[k];
        if (d0 + t == 0) pp[0] = m[k], pp[1] = z[k];
    }
}
// T106: the two kernels above for decode windows with an f16 KV; `WM_ATTN_V3` forces them off (0) or on, unset: on from sm_75 (never measured on a P5000)
static int g_v3 = -1;   // bench/kern/pv_bench.cu sets it
static bool v3() {
    if (g_v3 < 0) { const char* e = getenv("WM_ATTN_V3"); g_v3 = e ? e[0] != '0' : wm_cc() >= 75; }
    return g_v3;
}
static bool hg() {
    static const bool v = [] { const char* e = getenv("WM_ATTN_HG"); return !(e && e[0] == '0'); }();
    return v;
}
// E093 (t >= 32 rows; decode and verify windows keep the per-head kernels, which have more blocks at small t): scores of the 8 q heads of kv head g over 64 listed positions; thread = (position, quarter of HD), K row from
// global in registers, q from shared (quarter stride padded), quarters reduced by shuffles. grid (ceil(NSEL / 64), t, nkv)
template <typename KT = float, bool RF = false>
__global__ void __launch_bounds__(256) attn_sel_score64_k(const float* __restrict__ q, const KT* __restrict__ kc, const int* __restrict__ sel,
                                                          float* __restrict__ scs, const int* __restrict__ posp, int NH, int NKV, int dense_skip) {
    constexpr int QS = HD / 4 + 4;  // padded quarter stride
    // V14 (RF): grid (t, chunks, nkv), rows fastest: concurrent blocks read the same stretch of the KV (L2 hits)
    const int row = RF ? blockIdx.x : blockIdx.y, g = blockIdx.z, t = threadIdx.x;
    const int n_ctx = posp[row] + 1, j0 = (RF ? blockIdx.y : blockIdx.x) * 64;
    if (dense_skip > 0 && n_ctx <= MAXCTX) return;
    if (sel == nullptr && n_ctx > MAXCTX) return;  // dense mode (implicit list 0..pos): rows past MAXCTX are QSA's
    const int ns = n_sel(n_ctx);
    if (j0 >= ns) return;
    __shared__ __align__(16) float qs[8][4 * QS];
    for (int i = t; i < 8 * HD; i += 256) {
        const int h = i / HD, d = i % HD;
        qs[h][(d / (HD / 4)) * QS + d % (HD / 4)] = q[((size_t) row * NH + g * 8 + h) * HD + d];
    }
    __syncthreads();
    const int jl = t >> 2, qt = t & 3, jj = j0 + jl;
    float acc[8] = {};
    if (jj < ns) {
        const KT* kr = kc + ((size_t) (sel ? sel[(size_t) row * NSEL + jj] : jj) * NKV + g) * HD + qt * (HD / 4);
#pragma unroll 4
        for (int d = 0; d < HD / 4; d += 4) {
            const float4 kv = kvld4(kr + d);
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float4 qv = *(const float4*) &qs[h][qt * QS + d];
                acc[h] += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            }
        }
    }
    const float scale = rsqrtf((float) HD);
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        float v = acc[h];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        if (qt == 0 && jj < ns) scs[((size_t) row * NH + g * 8 + h) * SEL_STRIDE + jj] = v * scale;
    }
}
// T014: attn_sel_score64_k (RF order) with U positions per thread: the q rows are read from shared memory once for the U
// positions (there they are the bottleneck: 8 float4 loads for every float4 of K). THR threads = THR / 4 positions x 4
// quarters, a block covers THR / 4 * U positions. Each (position, quarter, head) sum takes the same products in the same
// order and the quarters reduce by the same shuffles: bitwise equal. grid (t, ceil(NSEL / (THR / 4 * U)), nkv)
__device__ __forceinline__ void kvld8(const float* p, float4* o) { o[0] = __ldg((const float4*) p), o[1] = __ldg((const float4*) p + 1); }
__device__ __forceinline__ void kvld8(const __half* p, float4* o) {
    const uint4 u = __ldg((const uint4*) p);
    const float2 a = __half22float2(*(const __half2*) &u.x), b = __half22float2(*(const __half2*) &u.y);
    const float2 c = __half22float2(*(const __half2*) &u.z), d = __half22float2(*(const __half2*) &u.w);
    o[0] = make_float4(a.x, a.y, b.x, b.y), o[1] = make_float4(c.x, c.y, d.x, d.y);
}
template <typename KT, int THR, int U>
__global__ void __launch_bounds__(THR) attn_sel_score_mp_k(const float* __restrict__ q, const KT* __restrict__ kc, const int* __restrict__ sel,
                                                           float* __restrict__ scs, const int* __restrict__ posp, int NH, int NKV, int dense_skip) {
    constexpr int QS = HD / 4 + 4, PB = THR / 4;
    const int row = blockIdx.x, g = blockIdx.z, t = threadIdx.x;
    const int n_ctx = posp[row] + 1, j0 = blockIdx.y * PB * U;
    if (dense_skip > 0 && n_ctx <= MAXCTX) return;
    if (sel == nullptr && n_ctx > MAXCTX) return;
    const int ns = n_sel(n_ctx);
    if (j0 >= ns) return;
    __shared__ __align__(16) float qs[8][4 * QS];
#pragma unroll 4
    for (int i = t; i < 8 * HD / 4; i += THR) {
        const int h = i / (HD / 4), d = i % (HD / 4);  // float4 d of head h
        *(float4*) &qs[h][(d / (HD / 16)) * QS + (d % (HD / 16)) * 4] = __ldg((const float4*) (q + ((size_t) row * NH + g * 8 + h) * HD) + d);
    }
    __syncthreads();
    const int jl = t >> 2, qt = t & 3;
    float acc[U][8];
    const KT* kr[U];
    bool ok[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const int jj = j0 + u * PB + jl;
        ok[u] = jj < ns;
        // positions past the list read the row of the block's first position; their sums are dropped
        const int jr = ok[u] ? jj : j0;
        kr[u] = kc + ((size_t) (sel ? sel[(size_t) row * NSEL + jr] : jr) * NKV + g) * HD + qt * (HD / 4);
#pragma unroll
        for (int h = 0; h < 8; ++h) acc[u][h] = 0.f;
    }
    for (int d = 0; d < HD / 4; d += 8) {
        float4 kv[U][2];
#pragma unroll
        for (int u = 0; u < U; ++u) kvld8(kr[u] + d, kv[u]);
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float4 qv = *(const float4*) &qs[h][qt * QS + d + 4 * e];
#pragma unroll
                for (int u = 0; u < U; ++u) acc[u][h] += qv.x * kv[u][e].x + qv.y * kv[u][e].y + qv.z * kv[u][e].z + qv.w * kv[u][e].w;
            }
    }
    const float scale = rsqrtf((float) HD);
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            float v = acc[u][h];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (qt == 0 && ok[u]) scs[((size_t) row * NH + g * 8 + h) * SEL_STRIDE + j0 + u * PB + jl] = v * scale;
        }
}
// E093: the same partials with all 8 q heads of a kv head in one block: each V row is loaded once for the 8 heads
// (attn_sel_pv_k loads it per head). grid (t, NSPLIT, nkv), 256 threads (d). Max / sum per head by one warp.
template <typename VT = float>
__global__ void __launch_bounds__(256) attn_sel_pv8_k(const float* __restrict__ scs, const VT* __restrict__ vc, const int* __restrict__ sel,
                                                      float* __restrict__ part, const int* __restrict__ posp, int NH, int NKV, int dense_skip) {
    const int row = blockIdx.x, sp = blockIdx.y, g = blockIdx.z, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int n_ctx = posp[row] + 1;
    if (dense_skip > 0 && n_ctx <= MAXCTX) return;
    if (sel == nullptr && n_ctx > MAXCTX) return;
    const int ns = n_sel(n_ctx), j0 = sp * SPLIT;
    if (j0 >= ns) return;
    const int j1 = min(ns, j0 + SPLIT), nn = j1 - j0;
    __shared__ __align__(16) float e[SPLIT][8];
    __shared__ int ps[SPLIT];
    __shared__ float mz[8][2];
    if (t < nn) ps[t] = sel ? sel[(size_t) row * NSEL + j0 + t] : j0 + t;
    {
        // warp h: head g * 8 + h
        const float* sc = scs + ((size_t) row * NH + g * 8 + warp) * SEL_STRIDE + j0;
        float v[SPLIT / 32], m = -INFINITY;
#pragma unroll
        for (int i = 0; i < SPLIT / 32; ++i) {
            const int jj = lane + 32 * i;
            v[i] = jj < nn ? sc[jj] : -INFINITY;
            m = fmaxf(m, v[i]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float z = 0.f;
#pragma unroll
        for (int i = 0; i < SPLIT / 32; ++i) {
            const int jj = lane + 32 * i;
            const float x = jj < nn ? expf(v[i] - m) : 0.f;
            e[jj][warp] = x;
            z += x;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
        if (lane == 0) {
            mz[warp][0] = m;
            mz[warp][1] = z;
        }
    }
    __syncthreads();
    float acc[8] = {};
    for (int i = 0; i < nn; ++i) {
        const float vv = kvld(vc + ((size_t) ps[i] * NKV + g) * HD + t);
        const float4 a = *(const float4*) &e[i][0], b = *(const float4*) &e[i][4];
        acc[0] += a.x * vv; acc[1] += a.y * vv; acc[2] += a.z * vv; acc[3] += a.w * vv;
        acc[4] += b.x * vv; acc[5] += b.y * vv; acc[6] += b.z * vv; acc[7] += b.w * vv;
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        float* pp = part + (((size_t) row * NH + g * 8 + h) * NSPLIT + sp) * (2 + HD);
        pp[2 + t] = acc[h];
        if (t == 0) {
            pp[0] = mz[h][0];
            pp[1] = mz[h][1];
        }
    }
}
// V14: attn_sel_pv8_k with 128 threads of 2 dims each (half2 / float2 loads: half the load instructions); warp w
// does the softmax of heads w and w + 4. Per output the same products in the same order: bitwise equal.
template <typename VT> __device__ __forceinline__ float2 kvld2(const VT* p);
template <> __device__ __forceinline__ float2 kvld2<float>(const float* p) { return __ldg((const float2*) p); }
template <> __device__ __forceinline__ float2 kvld2<__half>(const __half* p) {
    const uint32_t u = __ldg((const unsigned int*) p);
    return __half22float2(*(const __half2*) &u);
}
template <typename VT = float, int DPT = 2>
__global__ void __launch_bounds__(HD / DPT) attn_sel_pv8h_k(const float* __restrict__ scs, const VT* __restrict__ vc, const int* __restrict__ sel,
                                                       float* __restrict__ part, const int* __restrict__ posp, int NH, int NKV, int dense_skip) {
    const int row = blockIdx.x, sp = blockIdx.y, g = blockIdx.z, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int n_ctx = posp[row] + 1;
    if (dense_skip > 0 && n_ctx <= MAXCTX) return;
    if (sel == nullptr && n_ctx > MAXCTX) return;
    const int ns = n_sel(n_ctx), j0 = sp * SPLIT;
    if (j0 >= ns) return;
    const int j1 = min(ns, j0 + SPLIT), nn = j1 - j0;
    __shared__ __align__(16) float e[SPLIT][8];
    __shared__ int ps[SPLIT];
    __shared__ float mz[8][2];
    constexpr int NT = HD / DPT, NW = NT / 32;
    for (int i = t; i < nn; i += NT) ps[i] = sel ? sel[(size_t) row * NSEL + j0 + i] : j0 + i;
#pragma unroll
    for (int hh = 0; hh < 8 / NW; ++hh) {
        const int h = warp + NW * hh;
        const float* sc = scs + ((size_t) row * NH + g * 8 + h) * SEL_STRIDE + j0;
        float v[SPLIT / 32], m = -INFINITY;
#pragma unroll
        for (int i = 0; i < SPLIT / 32; ++i) {
            const int jj = lane + 32 * i;
            v[i] = jj < nn ? sc[jj] : -INFINITY;
            m = fmaxf(m, v[i]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float z = 0.f;
#pragma unroll
        for (int i = 0; i < SPLIT / 32; ++i) {
            const int jj = lane + 32 * i;
            const float x = jj < nn ? expf(v[i] - m) : 0.f;
            e[jj][h] = x;
            z += x;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
        if (lane == 0) {
            mz[h][0] = m;
            mz[h][1] = z;
        }
    }
    __syncthreads();
    float acc[DPT][8] = {};
#pragma unroll 4
    for (int i = 0; i < nn; ++i) {
        float vv[DPT];
        if constexpr (DPT == 2) {
            const float2 v2 = kvld2(vc + ((size_t) ps[i] * NKV + g) * HD + 2 * t);
            vv[0] = v2.x, vv[1] = v2.y;
        } else {
            const float4 v4 = kvld4(vc + ((size_t) ps[i] * NKV + g) * HD + 4 * t);
            vv[0] = v4.x, vv[1] = v4.y, vv[2] = v4.z, vv[3] = v4.w;
        }
        const float4 a = *(const float4*) &e[i][0], b = *(const float4*) &e[i][4];
#pragma unroll
        for (int c = 0; c < DPT; ++c) {
            acc[c][0] += a.x * vv[c]; acc[c][1] += a.y * vv[c]; acc[c][2] += a.z * vv[c]; acc[c][3] += a.w * vv[c];
            acc[c][4] += b.x * vv[c]; acc[c][5] += b.y * vv[c]; acc[c][6] += b.z * vv[c]; acc[c][7] += b.w * vv[c];
        }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        float* pp = part + (((size_t) row * NH + g * 8 + h) * NSPLIT + sp) * (2 + HD);
#pragma unroll
        for (int c = 0; c < DPT; ++c) pp[2 + DPT * t + c] = acc[c][h];
        if (t == 0) {
            pp[0] = mz[h][0];
            pp[1] = mz[h][1];
        }
    }
}
// grid (nh, t), 256 threads: combine the splits (fixed order), times sigmoid(gate)
__global__ void __launch_bounds__(256) attn_sel_combine_k(const float* __restrict__ part, const float* __restrict__ qg, float* __restrict__ o,
                                                          const int* __restrict__ posp, int NH, int in_stride, int o_stride, int dense_skip) {
    const int h = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
    const int n_ctx = posp[row] + 1;
    if (dense_skip > 0 && n_ctx <= MAXCTX) return;
    if (dense_skip < 0 && n_ctx > MAXCTX) return;  // dense mode
    const int nsp = (n_sel(n_ctx) + SPLIT - 1) / SPLIT;
    const float* pp = part + ((size_t) row * NH + h) * NSPLIT * (2 + HD);
    float M = -INFINITY;
    for (int s = 0; s < nsp; ++s) M = fmaxf(M, pp[s * (2 + HD)]);
    float Z = 0.f, acc = 0.f;
    for (int s = 0; s < nsp; ++s) {
        const float f = expf(pp[s * (2 + HD)] - M);
        Z += pp[s * (2 + HD) + 1] * f;
        acc += pp[s * (2 + HD) + 2 + t] * f;
    }
    const float gate = qg[(size_t) row * in_stride + h * 2 * HD + HD + t];
    o[(size_t) row * o_stride + h * HD + t] = acc / Z / (1.f + expf(-gate));
}
static int kv16() {
    static int on = -1;
    if (on < 0) {
        const char* v = getenv("WM_KV");
        // C3 (owner decision 2026-12-11): f16 storage is the default, scores / softmax / accumulation stay f32.
        // "f32": K and V f32 (exact mode); "v16": V only f16; "k16": K only f16; anything else / unset: f16
        on = 1;
        if (v && v[0] == 'f' && v[1] == '3' && v[2] == '2') on = 0;
        else if (v && v[0] == 'v' && v[1] == '1' && v[2] == '6') on = 2;
        else if (v && v[0] == 'k' && v[1] == '1' && v[2] == '6') on = 3;
    }
    return on;
}
static bool kh() { return kv16() == 1 || kv16() == 3; }
static bool vh() { return kv16() == 1 || kv16() == 2; }
}  // namespace
extern "C" int wm_attn_kv16() { return kv16(); }

// A3: attention over the QSA selection for t rows. prep = 1: run attn_prep_k first (q/k norm, RoPE, K/V written at pos);
// prep = 0: the caller already ran it (wm_attn_decode / _rows in the same stream). dense_skip = 1: rows that see
// <= 2048 tokens are left to the dense kernels (decode, bitwise unchanged); 0: every row from its list.
// sel [t][2051] (-1 padded); scs [t][nh][2052] and part [t][nh][9][258] scratch; requires nh == 8 * nkv.
extern "C" int wm_attn_sel_rows(const float* qg, const float* k, const float* v, const float* q_norm, const float* k_norm, float* q, float* kc,
                                float* vc, const int* sel, float* scs, float* part, float* o, const int* pos, int rope_dims, float base, float eps,
                                int nh, int nkv, int t, int in_stride, int o_stride, int prep, int dense_skip, void* stream, const int* pt, void* const* hk, void* const* hv, int ring) {
    if (nh != 8 * nkv || t < 1) return 1;
    const bool dense = sel == nullptr;  // E095: implicit list 0..pos for rows <= MAXCTX (many-row kernels only)
    if (dense) dense_skip = -1;
    cudaStream_t s = (cudaStream_t) stream;
    if (prep) { if (kv16() == 1) attn_prep_k<__half, __half><<<dim3(nh + nkv, t), 256, 0, s>>>(qg, k, v, q_norm, k_norm, q, (__half*) kc, (__half*) vc, pos, rope_dims, base, eps, nh, nkv, in_stride, pt, hk, hv, ring); else if (kv16() == 2) attn_prep_k<float, __half><<<dim3(nh + nkv, t), 256, 0, s>>>(qg, k, v, q_norm, k_norm, q, kc, (__half*) vc, pos, rope_dims, base, eps, nh, nkv, in_stride, pt, hk, hv, ring); else if (kv16() == 3) attn_prep_k<__half, float><<<dim3(nh + nkv, t), 256, 0, s>>>(qg, k, v, q_norm, k_norm, q, (__half*) kc, vc, pos, rope_dims, base, eps, nh, nkv, in_stride, pt, hk, hv, ring); else attn_prep_k<float, float><<<dim3(nh + nkv, t), 256, 0, s>>>(qg, k, v, q_norm, k_norm, q, kc, vc, pos, rope_dims, base, eps, nh, nkv, in_stride, pt, hk, hv, ring); }
    static int s64 = -1;
    if (s64 < 0) {
        const char* e = getenv("WM_ATTN_PV8");
        s64 = !(e && e[0] == '0');
    }
    static const int rf = [] { const char* e = getenv("WM_ATTN_RF"); return !(e && e[0] == '0'); }();
    // T014: 6 positions per thread (default on, all architectures: S2P-2 measured +2.2% at 32K on sm_61; WM_ATTN_SCMP=0 reverts)
    static const int mp = [] {
        const char* e = getenv("WM_ATTN_SCMP");
        return e ? atoi(e) : 1;
    }();
    constexpr int MT = 128, MU = 6, MB = MT / 4 * MU;
    if ((dense || (s64 && t >= 32)) && rf && mp) { if (kh()) attn_sel_score_mp_k<__half, MT, MU><<<dim3(t, (NSEL + MB - 1) / MB, nkv), MT, 0, s>>>(q, (__half*) kc, sel, scs, pos, nh, nkv, dense_skip); else attn_sel_score_mp_k<float, MT, MU><<<dim3(t, (NSEL + MB - 1) / MB, nkv), MT, 0, s>>>(q, kc, sel, scs, pos, nh, nkv, dense_skip); }
    else if ((dense || (s64 && t >= 32)) && rf) { if (kh()) attn_sel_score64_k<__half, true><<<dim3(t, (NSEL + 63) / 64, nkv), 256, 0, s>>>(q, (__half*) kc, sel, scs, pos, nh, nkv, dense_skip); else attn_sel_score64_k<float, true><<<dim3(t, (NSEL + 63) / 64, nkv), 256, 0, s>>>(q, kc, sel, scs, pos, nh, nkv, dense_skip); }
    else if (dense || (s64 && t >= 32)) { if (kh()) attn_sel_score64_k<__half><<<dim3((NSEL + 63) / 64, t, nkv), 256, 0, s>>>(q, (__half*) kc, sel, scs, pos, nh, nkv, dense_skip); else attn_sel_score64_k<float><<<dim3((NSEL + 63) / 64, t, nkv), 256, 0, s>>>(q, kc, sel, scs, pos, nh, nkv, dense_skip); }
    else if (v3() && kh() && t * nkv >= 2 && nh == 8 * nkv && ((uintptr_t) q & 15) == 0) attn_sel_score3_k<<<dim3((NSEL + 127) / 128, t, nkv), 128, 0, s>>>(q, (const __half*) kc, sel, scs, pos, nh, nkv, dense_skip);
    else if (lat()) { if (kh()) attn_sel_score_l_k<__half><<<dim3((NSEL + 31) / 32, t, nkv), 256, 0, s>>>(q, (__half*) kc, sel, scs, pos, nh, nkv, dense_skip); else attn_sel_score_l_k<float><<<dim3((NSEL + 31) / 32, t, nkv), 256, 0, s>>>(q, kc, sel, scs, pos, nh, nkv, dense_skip); }
    else { if (kh()) attn_sel_score_k<__half><<<dim3((NSEL + 31) / 32, t, nkv), 256, 0, s>>>(q, (__half*) kc, sel, scs, pos, nh, nkv, dense_skip); else attn_sel_score_k<float><<<dim3((NSEL + 31) / 32, t, nkv), 256, 0, s>>>(q, kc, sel, scs, pos, nh, nkv, dense_skip); }
    static int pv8 = -1;
    if (pv8 < 0) {
        const char* e = getenv("WM_ATTN_PV8");
        pv8 = !(e && e[0] == '0');
    }
    static const int pv2 = [] { const char* e = getenv("WM_ATTN_PV2"); return e ? atoi(e) : 2; }();
    if ((dense || (pv8 && t >= 32)) && pv2 == 4) { if (vh()) attn_sel_pv8h_k<__half, 4><<<dim3(t, NSPLIT, nkv), 64, 0, s>>>(scs, (__half*) vc, sel, part, pos, nh, nkv, dense_skip); else attn_sel_pv8h_k<float, 4><<<dim3(t, NSPLIT, nkv), 64, 0, s>>>(scs, vc, sel, part, pos, nh, nkv, dense_skip); }
    else if ((dense || (pv8 && t >= 32)) && pv2) { if (vh()) attn_sel_pv8h_k<__half><<<dim3(t, NSPLIT, nkv), 128, 0, s>>>(scs, (__half*) vc, sel, part, pos, nh, nkv, dense_skip); else attn_sel_pv8h_k<float><<<dim3(t, NSPLIT, nkv), 128, 0, s>>>(scs, vc, sel, part, pos, nh, nkv, dense_skip); }
    else if (dense || (pv8 && t >= 32)) { if (vh()) attn_sel_pv8_k<__half><<<dim3(t, NSPLIT, nkv), 256, 0, s>>>(scs, (__half*) vc, sel, part, pos, nh, nkv, dense_skip); else attn_sel_pv8_k<float><<<dim3(t, NSPLIT, nkv), 256, 0, s>>>(scs, vc, sel, part, pos, nh, nkv, dense_skip); }
    else if (v3() && vh() && nh % 4 == 0) attn_sel_pv3_k<4, 128><<<dim3(nh / 4 * (HD / 128), t, NSPLIT), 128, 0, s>>>(scs, (const __half*) vc, sel, part, pos, nh, nkv, dense_skip);
    else if (hg() && t == 1) { if (vh()) attn_sel_pv_hg_k<__half, 4><<<dim3(nh / 4, t, NSPLIT), 256, 0, s>>>(scs, (__half*) vc, sel, part, pos, nh, nkv, dense_skip); else attn_sel_pv_hg_k<float, 4><<<dim3(nh / 4, t, NSPLIT), 256, 0, s>>>(scs, vc, sel, part, pos, nh, nkv, dense_skip); }
    else if (hg()) { if (vh()) attn_sel_pv_hg_k<__half, 8><<<dim3(nh / 8, t, NSPLIT), 256, 0, s>>>(scs, (__half*) vc, sel, part, pos, nh, nkv, dense_skip); else attn_sel_pv_hg_k<float, 8><<<dim3(nh / 8, t, NSPLIT), 256, 0, s>>>(scs, vc, sel, part, pos, nh, nkv, dense_skip); }
    else if (lat()) { if (vh()) attn_sel_pv_l_k<__half><<<dim3(nh, t, NSPLIT), 256, 0, s>>>(scs, (__half*) vc, sel, part, pos, nh, nkv, dense_skip); else attn_sel_pv_l_k<float><<<dim3(nh, t, NSPLIT), 256, 0, s>>>(scs, vc, sel, part, pos, nh, nkv, dense_skip); }
    else { if (vh()) attn_sel_pv_k<__half><<<dim3(nh, t, NSPLIT), 256, 0, s>>>(scs, (__half*) vc, sel, part, pos, nh, nkv, dense_skip); else attn_sel_pv_k<float><<<dim3(nh, t, NSPLIT), 256, 0, s>>>(scs, vc, sel, part, pos, nh, nkv, dense_skip); }
    attn_sel_combine_k<<<dim3(nh, t), 256, 0, s>>>(part, qg, o, pos, nh, in_stride, o_stride, dense_skip);
    return (int) cudaGetLastError();
}

// E071 score scratch [8 rows][NH <= 16][MAXCTX], one per device (allocated by wm_attn_set_score8, outside capture)
// E087: two slots per device (main stream, side stream), selected by wm_attn_scratch_slot
static float* g_scg[8][2] = {};
static int g_scg_slot = 0;
static float* scg_buf() {
    int d = 0;
    cudaGetDevice(&d);
    float*& p = g_scg[d][g_scg_slot];
    if (!p) cudaMalloc(&p, sizeof(float) * 8 * 16 * MAXCTX);
    return p;
}
extern "C" void wm_attn_scratch_slot(int slot) { g_scg_slot = slot ? 1 : 0; }
static bool g_score8 = false;
// nh q heads, nkv kv heads (q head h uses kv head h / (nh / nkv)).
// qg [nh][512] = W_q x (q | gate per head), k, v [nkv][256]; q_norm, k_norm [256]; q [nh][256] scratch;
// kc, vc [max_ctx][nkv][256] (written at pos); o [nh][256].
extern "C" int wm_attn_decode(const float* qg, const float* k, const float* v, const float* q_norm, const float* k_norm, float* q, float* kc,
                              float* vc, float* o, const int* pos, int rope_dims, float base, float eps, int nh, int nkv, void* stream, const int* pt, void* const* hk, void* const* hv) {
    // pos lives in device memory (graph replay at any position); the caller checks pos < MAXCTX
    if (nh % nkv) return 1;
    cudaStream_t s = (cudaStream_t) stream;
    if (kv16() == 1) attn_prep_k<__half, __half><<<nh + nkv, 256, 0, s>>>(qg, k, v, q_norm, k_norm, q, (__half*) kc, (__half*) vc, pos, rope_dims, base, eps, nh, nkv, 0, pt, hk, hv); else if (kv16() == 2) attn_prep_k<float, __half><<<nh + nkv, 256, 0, s>>>(qg, k, v, q_norm, k_norm, q, kc, (__half*) vc, pos, rope_dims, base, eps, nh, nkv, 0, pt, hk, hv); else if (kv16() == 3) attn_prep_k<__half, float><<<nh + nkv, 256, 0, s>>>(qg, k, v, q_norm, k_norm, q, (__half*) kc, vc, pos, rope_dims, base, eps, nh, nkv, 0, pt, hk, hv); else attn_prep_k<float, float><<<nh + nkv, 256, 0, s>>>(qg, k, v, q_norm, k_norm, q, kc, vc, pos, rope_dims, base, eps, nh, nkv, 0, pt, hk, hv);
    if (g_score8 && nh == 8 * nkv) {
        float* scg = scg_buf();
        if (kh()) attn_score8_k<__half><<<dim3(MAXCTX / 32, 1, nkv), 256, 0, s>>>(q, (__half*) kc, scg, pos, nh, nkv); else attn_score8_k<float><<<dim3(MAXCTX / 32, 1, nkv), 256, 0, s>>>(q, kc, scg, pos, nh, nkv);
        if (kv16() == 1) attn_dec_k<__half, __half><<<nh, 256, 0, s>>>(q, qg, (__half*) kc, (__half*) vc, o, pos, nh, nkv, 0, 0, scg); else if (kv16() == 2) attn_dec_k<float, __half><<<nh, 256, 0, s>>>(q, qg, kc, (__half*) vc, o, pos, nh, nkv, 0, 0, scg); else if (kv16() == 3) attn_dec_k<__half, float><<<nh, 256, 0, s>>>(q, qg, (__half*) kc, vc, o, pos, nh, nkv, 0, 0, scg); else attn_dec_k<float, float><<<nh, 256, 0, s>>>(q, qg, kc, vc, o, pos, nh, nkv, 0, 0, scg);
    } else
    if (kv16() == 1) attn_dec_k<__half, __half><<<nh, 256, 0, s>>>(q, qg, (__half*) kc, (__half*) vc, o, pos, nh, nkv); else if (kv16() == 2) attn_dec_k<float, __half><<<nh, 256, 0, s>>>(q, qg, kc, (__half*) vc, o, pos, nh, nkv); else if (kv16() == 3) attn_dec_k<__half, float><<<nh, 256, 0, s>>>(q, qg, (__half*) kc, vc, o, pos, nh, nkv); else attn_dec_k<float, float><<<nh, 256, 0, s>>>(q, qg, kc, vc, o, pos, nh, nkv);
    return (int) cudaGetLastError();
}

// E070: t window rows in one launch each (prep for every row first: row j reads only positions <= pos[j], all written
// by rows <= j). qg / k / v of row j at + j * in_stride; q scratch [t][nh][256]; o row j at + j * o_stride; pos [t].
extern "C" int wm_attn_decode_rows(const float* qg, const float* k, const float* v, const float* q_norm, const float* k_norm, float* q, float* kc,
                                   float* vc, float* o, const int* pos, int rope_dims, float base, float eps, int nh, int nkv, int t, int in_stride,
                                   int o_stride, void* stream, const int* pt, void* const* hk, void* const* hv, int ring, int dense) {
    if (nh % nkv || t < 1 || t > 8) return 1;
    cudaStream_t s = (cudaStream_t) stream;
    if (kv16() == 1) attn_prep_k<__half, __half><<<dim3(nh + nkv, t), 256, 0, s>>>(qg, k, v, q_norm, k_norm, q, (__half*) kc, (__half*) vc, pos, rope_dims, base, eps, nh, nkv, in_stride, pt, hk, hv, ring); else if (kv16() == 2) attn_prep_k<float, __half><<<dim3(nh + nkv, t), 256, 0, s>>>(qg, k, v, q_norm, k_norm, q, kc, (__half*) vc, pos, rope_dims, base, eps, nh, nkv, in_stride, pt, hk, hv, ring); else if (kv16() == 3) attn_prep_k<__half, float><<<dim3(nh + nkv, t), 256, 0, s>>>(qg, k, v, q_norm, k_norm, q, (__half*) kc, vc, pos, rope_dims, base, eps, nh, nkv, in_stride, pt, hk, hv, ring); else attn_prep_k<float, float><<<dim3(nh + nkv, t), 256, 0, s>>>(qg, k, v, q_norm, k_norm, q, kc, vc, pos, rope_dims, base, eps, nh, nkv, in_stride, pt, hk, hv, ring);
    if (!dense) return (int) cudaGetLastError();   // T125: every row is past the dense range, its kernels would do nothing
    if (g_score8 && nh == 8 * nkv) {
        float* scg = scg_buf();
        if (kh()) attn_score8_k<__half><<<dim3(MAXCTX / 32, t, nkv), 256, 0, s>>>(q, (__half*) kc, scg, pos, nh, nkv); else attn_score8_k<float><<<dim3(MAXCTX / 32, t, nkv), 256, 0, s>>>(q, kc, scg, pos, nh, nkv);
        if (kv16() == 1) attn_dec_k<__half, __half><<<dim3(nh, t), 256, 0, s>>>(q, qg, (__half*) kc, (__half*) vc, o, pos, nh, nkv, in_stride, o_stride, scg); else if (kv16() == 2) attn_dec_k<float, __half><<<dim3(nh, t), 256, 0, s>>>(q, qg, kc, (__half*) vc, o, pos, nh, nkv, in_stride, o_stride, scg); else if (kv16() == 3) attn_dec_k<__half, float><<<dim3(nh, t), 256, 0, s>>>(q, qg, (__half*) kc, vc, o, pos, nh, nkv, in_stride, o_stride, scg); else attn_dec_k<float, float><<<dim3(nh, t), 256, 0, s>>>(q, qg, kc, vc, o, pos, nh, nkv, in_stride, o_stride, scg);
    } else
    if (kv16() == 1) attn_dec_k<__half, __half><<<dim3(nh, t), 256, 0, s>>>(q, qg, (__half*) kc, (__half*) vc, o, pos, nh, nkv, in_stride, o_stride); else if (kv16() == 2) attn_dec_k<float, __half><<<dim3(nh, t), 256, 0, s>>>(q, qg, kc, (__half*) vc, o, pos, nh, nkv, in_stride, o_stride); else if (kv16() == 3) attn_dec_k<__half, float><<<dim3(nh, t), 256, 0, s>>>(q, qg, (__half*) kc, vc, o, pos, nh, nkv, in_stride, o_stride); else attn_dec_k<float, float><<<dim3(nh, t), 256, 0, s>>>(q, qg, kc, vc, o, pos, nh, nkv, in_stride, o_stride);
    return (int) cudaGetLastError();
}

extern "C" int wm_attn_set_score8(int on) {
    g_score8 = on != 0;
    if (on && !scg_buf()) return 2;
    return (int) cudaGetLastError();
}

// C5: the drafter's ring lists: row j (position P = pos[j]) attends the last n_sel(P + 1) positions, at ring slots
// q % ring; rows that see <= MAXCTX positions are left to the dense kernels (lists unused)
__global__ void ring_sel_k(const int* __restrict__ posp, int ring, int* __restrict__ sel) {
    const int row = blockIdx.y, n_ctx = posp[row] + 1, ns = n_sel(n_ctx);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < NSEL; i += gridDim.x * blockDim.x)
        sel[(size_t) row * NSEL + i] = i < ns ? (n_ctx - ns + i) % ring : -1;
}
extern "C" int wm_ring_sel(const int* pos, int t, int ring, int* sel, void* stream) {
    ring_sel_k<<<dim3((NSEL + 255) / 256, t), 256, 0, (cudaStream_t) stream>>>(pos, ring, sel);
    return (int) cudaGetLastError();
}

// V1: this device's M-RoPE table for attn_prep_k (null: identity). Call with the device current.
extern "C" int wm_mrope_set_attn(const int* tab) {
    return (int) cudaMemcpyToSymbol(g_mrope, &tab, sizeof(tab));
}
