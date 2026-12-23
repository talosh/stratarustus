// A3: the QSA indexer of Qwen4's full-attention layers (docs/mvp/CTX_STATUS.md; math: HF transformers
// models/qwen4_moe/modeling_qwen4_moe.py, Qwen4MoeTextQSAIndexer + select_compression_indices; reference: wm-ref
// `indexer_select`). Portable: sm_61 and up, plain f32 FMA (BF16 weights are widened by a shift), no tensor cores.
//   bf16_mv_k       : y = W x for t rows, BF16 weights, f32 accumulation (warp per output row, fixed reduction order)
//   qsa_compress_k  : the compressed key of every group a row completes: mean of 4 raw keys, RMSNorm, RoPE at 4g
//   qsa_qprep_k     : indexer q per head: RMSNorm, RoPE at pos (rows past the dense limit only)
//   qsa_score_k     : sum_h relu(q_h . k_g) / sqrt(128) over the complete groups, 8 rows x 32 groups per tile
//   qsa_topk_k      : radix select of the top 512 groups (ties to the lower group), ordered compaction, + open tail
#include <cstdint>
#include <cuda_fp16.h>
#include <cstdlib>
#include <cmath>
#include "cc.cuh"

namespace {
constexpr int IHD = 128, IH = 4, GRP = 4, BUDGET = 2048, KGR = BUDGET / GRP, NSEL = BUDGET + GRP - 1, RING = 1024;
// V1 (vision): the M-RoPE table (see attn_decode.cu); here the indexer's keys and queries. A compressed key rotates at
// its group's first cell (upstream native_qsa_indexer.cu: rope_pos = 4b through the table).
__device__ const int* g_mrope = nullptr;
__device__ __forceinline__ int mrope_pos(int cell, int pair) {
    const int* t = g_mrope;
    return t ? __ldg(t + (size_t) cell * 3 + pair % 3) : cell;
}

__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

// y[slot(j) * y_stride + r] = sum_k W[r][k] * x[j * x_stride + k], K % 256 == 0, rows j in blocks of 8.
// slot(j) = pos[j] % RING when `ring`, else j. `sparse_only`: skip rows that see <= NSEL tokens.
// W is BF16 [R][K], or f32 when `wf32` (the MTP drafter's indexer, Q8_0 widened at load).
__global__ void __launch_bounds__(256) bf16_mv_k(const void* __restrict__ W, int wf32, const float* __restrict__ x, int x_stride, float* __restrict__ y,
                                                 int y_stride, int R, int K, const int* __restrict__ pos, int t, int ring, int sparse_only) {
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (r >= R) return;
    const uint16_t* w = (const uint16_t*) W + (size_t) r * K;
    const float* wfp = (const float*) W + (size_t) r * K;
    for (int j0 = 0; j0 < t; j0 += 8) {
        const int nj = min(8, t - j0);
        bool live[8];
        float acc[8];
        bool any = false;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            acc[jj] = 0.f;
            live[jj] = jj < nj && !(sparse_only && pos[j0 + jj] + 1 <= NSEL);
            any |= live[jj];
        }
        if (!any) continue;
        for (int k = lane * 8; k < K; k += 256) {
            float wf[8];
            if (wf32) {
                const float4 a = *reinterpret_cast<const float4*>(wfp + k), b = *reinterpret_cast<const float4*>(wfp + k + 4);
                wf[0] = a.x, wf[1] = a.y, wf[2] = a.z, wf[3] = a.w, wf[4] = b.x, wf[5] = b.y, wf[6] = b.z, wf[7] = b.w;
            } else {
                const uint4 u = *reinterpret_cast<const uint4*>(w + k);
                wf[0] = bf_lo(u.x), wf[1] = bf_hi(u.x), wf[2] = bf_lo(u.y), wf[3] = bf_hi(u.y);
                wf[4] = bf_lo(u.z), wf[5] = bf_hi(u.z), wf[6] = bf_lo(u.w), wf[7] = bf_hi(u.w);
            }
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                if (!live[jj]) continue;
                const float4* xp = reinterpret_cast<const float4*>(x + (size_t) (j0 + jj) * x_stride + k);
                const float4 a = xp[0], b = xp[1];
                float s = acc[jj];
                s = fmaf(wf[0], a.x, s);
                s = fmaf(wf[1], a.y, s);
                s = fmaf(wf[2], a.z, s);
                s = fmaf(wf[3], a.w, s);
                s = fmaf(wf[4], b.x, s);
                s = fmaf(wf[5], b.y, s);
                s = fmaf(wf[6], b.z, s);
                s = fmaf(wf[7], b.w, s);
                acc[jj] = s;
            }
        }
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            float s = acc[jj];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (live[jj] && lane == 0) {
                const int j = j0 + jj;
                const int slot = ring ? pos[j] % RING : j;
                y[(size_t) slot * y_stride + r] = s;
            }
        }
    }
}

__device__ float block_sum128(float v, float* sh) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    return sh[0] + sh[1] + sh[2] + sh[3];
}

// RMSNorm (folded gamma) then rotate-half RoPE on the first rope_dims at position p; 128 threads, d = threadIdx.x.
// Same angle arithmetic as attn_prep_k (double angle, float cos / sin).
__device__ float norm_rope128(float x, const float* __restrict__ gamma, int p, int rope_dims, float base, float eps, float* sh, float* buf) {
    const int d = threadIdx.x;
    const float ms = block_sum128(x * x, sh) / (float) IHD;
    buf[d] = x * rsqrtf(ms + eps) * gamma[d];
    __syncthreads();
    float y = buf[d];
    const int half = rope_dims / 2;
    if (d < rope_dims) {
        const int i = d < half ? d : d - half;
        const double ang = (double) mrope_pos(p, i) * pow((double) base, -2.0 * i / rope_dims);
        const float c = (float) cos(ang), s = (float) sin(ang);
        y = d < half ? buf[d] * c - buf[d + half] * s : buf[d] * c + buf[d - half] * s;
    }
    return y;
}

__constant__ int g_comp16;
int h_comp16 = 0;  // host copy (one setting for every device)
inline bool qsa_comp16_host() { return h_comp16 != 0; }
__global__ void __launch_bounds__(128) qsa_compress_k(const float* __restrict__ raw, float* __restrict__ comp, const float* __restrict__ kn,
                                                      const int* __restrict__ pos, int rope_dims, float base, float eps) {
    const int p = pos[blockIdx.x];
    if ((p + 1) % GRP) return;
    const int g0 = p + 1 - GRP, d = threadIdx.x;
    __shared__ float sh[4], buf[IHD];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < GRP; ++i) s += raw[(size_t) ((g0 + i) % RING) * IHD + d];
    const float y = norm_rope128(s * (1.f / GRP), kn, g0, rope_dims, base, eps, sh, buf);
    // V10: f16 storage (`wm_qsa_set_comp16`): the keys as halves in the same buffer (half the length)
    if (g_comp16) ((__half*) comp)[(size_t) (g0 / GRP) * IHD + d] = __float2half_rn(y);
    else comp[(size_t) (g0 / GRP) * IHD + d] = y;
}

// grid (IH, t): in place on q [t][IH * IHD]
__global__ void __launch_bounds__(128) qsa_qprep_k(float* __restrict__ q, const float* __restrict__ qn, const int* __restrict__ pos, int rope_dims,
                                                   float base, float eps) {
    const int h = blockIdx.x, j = blockIdx.y, p = pos[j];
    if (p + 1 <= NSEL) return;
    __shared__ float sh[4], buf[IHD];
    float* qh = q + (size_t) j * IH * IHD + h * IHD;
    const float x = qh[threadIdx.x];
    const float y = norm_rope128(x, qn, p, rope_dims, base, eps, sh, buf);
    qh[threadIdx.x] = y;
}

// grid (gx, ceil(t / 8)), 256 threads; tiles of 8 rows x 32 groups, grid-stride over the groups.
__global__ void __launch_bounds__(256) qsa_score_k(const float* __restrict__ q, const float* __restrict__ comp, float* __restrict__ gs, int gs_stride,
                                                   const int* __restrict__ pos, int t) {
    __shared__ float qs[8][IH * IHD];
    __shared__ float kt[32][IHD + 1];
    const int r0 = blockIdx.y * 8, nr = min(8, t - r0), tid = threadIdx.x;
    int gmax = 0;
    for (int r = 0; r < nr; ++r) {
        const int n = pos[r0 + r] + 1;
        if (n > NSEL) gmax = max(gmax, n / GRP);
    }
    if (gmax == 0) return;
    for (int i = tid; i < nr * IH * IHD; i += 256) qs[i / (IH * IHD)][i % (IH * IHD)] = q[(size_t) (r0 + i / (IH * IHD)) * IH * IHD + i % (IH * IHD)];
    const int rr = tid >> 5, gl = tid & 31;
    const int n_r = rr < nr ? pos[r0 + rr] + 1 : 0;
    const int g_r = n_r > NSEL ? n_r / GRP : 0;
    const float scale = 0.08838834764831845f;  // 1 / sqrt(128)
    for (int g0 = blockIdx.x * 32; g0 < gmax; g0 += gridDim.x * 32) {
        __syncthreads();
        for (int i = tid; i < 32 * IHD; i += 256) {
            const int g = g0 + i / IHD;
            kt[i / IHD][i % IHD] = g >= gmax ? 0.f : g_comp16 ? __half2float(((const __half*) comp)[(size_t) g * IHD + i % IHD]) : comp[(size_t) g * IHD + i % IHD];
        }
        __syncthreads();
        const int g = g0 + gl;
        if (g < g_r) {
            float s = 0.f;
#pragma unroll
            for (int h = 0; h < IH; ++h) {
                float dot = 0.f;
#pragma unroll 8
                for (int d = 0; d < IHD; ++d) dot = fmaf(qs[rr][h * IHD + d], kt[gl][d], dot);
                s += fmaxf(dot, 0.f);
            }
            gs[(size_t) (r0 + rr) * gs_stride + g] = s * scale;
        }
    }
}

__device__ __forceinline__ uint32_t fkey(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// exclusive block scan over 1024 threads; `total` = sum over the block
__device__ int scan1024(int v, int* ws, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) ws[w] = x;
    __syncthreads();
    if (w == 0) {
        int s = ws[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += y;
        }
        ws[lane] = s;
    }
    __syncthreads();
    const int pre = w ? ws[w - 1] : 0;
    total = ws[31];
    __syncthreads();
    return pre + x - v;
}

// one CTA (1024 threads) per row: sel[j][0..NSEL) = token positions, ascending, -1 padded
__global__ void __launch_bounds__(1024) qsa_topk_k(const float* __restrict__ gs, int gs_stride, int* __restrict__ sel, const int* __restrict__ pos) {
    const int j = blockIdx.x, tid = threadIdx.x, n_ctx = pos[j] + 1;
    int* out = sel + (size_t) j * NSEL;
    if (n_ctx <= NSEL) {
        for (int i = tid; i < NSEL; i += 1024) out[i] = i < n_ctx ? i : -1;
        return;
    }
    const int G = n_ctx / GRP;
    const float* s = gs + (size_t) j * gs_stride;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_sh;
    __shared__ int krem_sh;
    __shared__ int ws[32];
    uint32_t prefix = 0;
    int krem = KGR;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int i = tid; i < 256; i += 1024) hist[i] = 0;
        __syncthreads();
        for (int g = tid; g < G; g += 1024) {
            const uint32_t key = fkey(s[g]);
            if (pass == 0 || (key >> (shift + 8)) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = 0, b = 255;
            for (; b > 0; --b) {
                if (cum + (int) hist[b] >= krem) break;
                cum += hist[b];
            }
            krem_sh = krem - cum;
            prefix_sh = (prefix << 8) | (uint32_t) b;
        }
        __syncthreads();
        prefix = prefix_sh;
        krem = krem_sh;
    }
    // threshold key = prefix: every key above it is selected, plus the first `krem` keys equal to it
    int run_sel = 0, run_tie = 0;
    for (int b0 = 0; b0 < G; b0 += 1024) {
        const int g = b0 + tid;
        const uint32_t key = g < G ? fkey(s[g]) : 0u;
        const int tie = g < G && key == prefix;
        int tot;
        const int tie_rank = run_tie + scan1024(tie, ws, tot);
        run_tie += tot;
        const int take = g < G && (key > prefix || (tie && tie_rank < krem));
        const int at = run_sel + scan1024(take, ws, tot);
        run_sel += tot;
        if (take) {
#pragma unroll
            for (int o = 0; o < GRP; ++o) out[at * GRP + o] = g * GRP + o;
        }
    }
    if (tid < GRP - 1) {
        const int p = G * GRP + tid;
        out[BUDGET + tid] = p < n_ctx ? p : -1;
    }
}

// V13: qsa_score_k with register blocking: a thread owns 2 groups and all RT rows x 4 heads of a tile; keys are read
// straight from global memory (16 dims at a time), q rows broadcast from shared. Per output the same fmaf chain
// (d ascending) and head sum as qsa_score_k: bitwise equal. grid (gx, ceil(t / RT)), 256 threads, 512 groups per tile.
template <typename KT> __device__ __forceinline__ void ld16(const KT* p, float* k);
template <> __device__ __forceinline__ void ld16<float>(const float* p, float* k) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = __ldg((const float4*) p + i);
        k[4 * i] = v.x, k[4 * i + 1] = v.y, k[4 * i + 2] = v.z, k[4 * i + 3] = v.w;
    }
}
template <> __device__ __forceinline__ void ld16<__half>(const __half* p, float* k) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint4 u = __ldg((const uint4*) p + i);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(*(const __half2*) &w[j]);
            k[8 * i + 2 * j] = f.x, k[8 * i + 2 * j + 1] = f.y;
        }
    }
}
template <int RT, typename KT>
__global__ void __launch_bounds__(256) qsa_score2_k(const float* __restrict__ q, const KT* __restrict__ comp, float* __restrict__ gs, int gs_stride,
                                                    const int* __restrict__ pos, int t) {
    __shared__ __align__(16) float qs[RT][IH * IHD];
    const int r0 = blockIdx.y * RT, nr = min(RT, t - r0), tid = threadIdx.x;
    int gr[RT], gmax = 0;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        const int n = r < nr ? pos[r0 + r] + 1 : 0;
        gr[r] = n > NSEL ? n / GRP : 0;
        gmax = max(gmax, gr[r]);
    }
    if (gmax == 0) return;
    for (int i = tid; i < RT * IH * IHD; i += 256) {
        const int r = i / (IH * IHD);
        qs[r][i % (IH * IHD)] = r < nr ? q[(size_t) (r0 + r) * IH * IHD + i % (IH * IHD)] : 0.f;
    }
    __syncthreads();
    const float scale = 0.08838834764831845f;  // 1 / sqrt(128)
    for (int g0 = blockIdx.x * 512; g0 < gmax; g0 += gridDim.x * 512) {
        const int ga[2] = {g0 + tid, g0 + 256 + tid};
        float acc[2][RT][IH];
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
            for (int r = 0; r < RT; ++r)
#pragma unroll
                for (int h = 0; h < IH; ++h) acc[u][r][h] = 0.f;
#pragma unroll 1
        for (int c = 0; c < IHD; c += 16) {
            float k[2][16];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                if (ga[u] < gmax) ld16<KT>(comp + (size_t) ga[u] * IHD + c, k[u]);
                else
#pragma unroll
                    for (int d = 0; d < 16; ++d) k[u][d] = 0.f;
            }
#pragma unroll
            for (int r = 0; r < RT; ++r)
#pragma unroll
                for (int h = 0; h < IH; ++h)
#pragma unroll
                    for (int d = 0; d < 16; d += 4) {
                        const float4 qv = *(const float4*) &qs[r][h * IHD + c + d];
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            acc[u][r][h] = fmaf(qv.x, k[u][d], acc[u][r][h]);
                            acc[u][r][h] = fmaf(qv.y, k[u][d + 1], acc[u][r][h]);
                            acc[u][r][h] = fmaf(qv.z, k[u][d + 2], acc[u][r][h]);
                            acc[u][r][h] = fmaf(qv.w, k[u][d + 3], acc[u][r][h]);
                        }
                    }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
            for (int r = 0; r < RT; ++r)
                if (ga[u] < gr[r]) {
                    float sc = 0.f;
#pragma unroll
                    for (int h = 0; h < IH; ++h) sc += fmaxf(acc[u][r][h], 0.f);
                    gs[(size_t) (r0 + r) * gs_stride + ga[u]] = sc * scale;
                }
    }
}

// V13: qsa_topk_k with the same selection (threshold = the 512th largest key, ties to the lower group, ascending
// output): a 12-bit histogram pass, the boundary bin's keys gathered into shared memory (global fallback past CAP)
// and refined there, then ordered compaction by warp ballots over contiguous per-warp ranges.
constexpr int TCAP = 4096;
__global__ void __launch_bounds__(1024) qsa_topk2_k(const float* __restrict__ gs, int gs_stride, int* __restrict__ sel, const int* __restrict__ pos) {
    const int j = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, n_ctx = pos[j] + 1;
    int* out = sel + (size_t) j * NSEL;
    if (n_ctx <= NSEL) {
        for (int i = tid; i < NSEL; i += 1024) out[i] = i < n_ctx ? i : -1;
        return;
    }
    const int G = n_ctx / GRP;
    const float* s = gs + (size_t) j * gs_stride;
    __shared__ uint32_t hist[4096];
    __shared__ uint32_t cand[TCAP];
    __shared__ int ws[32], ws2[32];
    __shared__ int ncand, krem_sh;
    __shared__ uint32_t prefix_sh;
    for (int i = tid; i < 4096; i += 1024) hist[i] = 0;
    if (tid == 0) ncand = 0;
    __syncthreads();
    for (int g0 = 0; g0 < G; g0 += 1024) {
        const int g = g0 + tid;
        const bool ok = g < G;
        const uint32_t b = ok ? fkey(__ldg(s + g)) >> 20 : 0xffffffffu;
        const uint32_t b0 = __shfl_sync(0xffffffffu, b, 0);
        if (__all_sync(0xffffffffu, b == b0)) {
            if (lane == 0 && ok) atomicAdd(&hist[b], 32u);
        } else if (ok) {
            atomicAdd(&hist[b], 1u);
        }
    }
    __syncthreads();
    // boundary bin: thread tid owns bins 4095 - 4 tid - {0..3} (descending); exclusive scan of the counts
    {
        uint32_t c[4], sum = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) sum += (c[i] = hist[4095 - 4 * tid - i]);
        int tot;
        int cum = scan1024((int) sum, ws, tot);
        if (cum < KGR && cum + (int) sum >= KGR) {
            int b = 4095 - 4 * tid;
#pragma unroll
            for (int i = 0; i < 4; ++i, --b) {
                if (cum + (int) c[i] >= KGR || b == 0) break;
                cum += c[i];
            }
            prefix_sh = (uint32_t) b;
            krem_sh = KGR - cum;
        }
    }
    __syncthreads();
    uint32_t prefix = prefix_sh;
    int krem = krem_sh;
    for (int g = tid; g < G; g += 1024) {
        const uint32_t key = fkey(__ldg(s + g));
        if ((key >> 20) == prefix) {
            const int at = atomicAdd(&ncand, 1);
            if (at < TCAP) cand[at] = key;
        }
    }
    __syncthreads();
    const int nc = ncand;
    const bool shared_src = nc <= TCAP;
    const int shifts[3] = {12, 4, 0}, widths[3] = {8, 8, 4};
#pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = shifts[pass], wd = widths[pass];
        const uint32_t mask = (1u << wd) - 1u;
        for (int i = tid; i < 256; i += 1024) hist[i] = 0;
        __syncthreads();
        const int n = shared_src ? nc : G;
        for (int i = tid; i < n; i += 1024) {
            const uint32_t key = shared_src ? cand[i] : fkey(__ldg(s + i));
            if ((key >> (shift + wd)) == prefix) atomicAdd(&hist[(key >> shift) & mask], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = 0, b = (int) mask;
            for (; b > 0; --b) {
                if (cum + (int) hist[b] >= krem) break;
                cum += hist[b];
            }
            krem_sh = krem - cum;
            prefix_sh = (prefix << wd) | (uint32_t) b;
        }
        __syncthreads();
        prefix = prefix_sh;
        krem = krem_sh;
    }
    // ordered compaction: warp w covers [w * cw, (w + 1) * cw), cw a multiple of 32
    const int cw = ((G + 31) / 32 + 31) / 32 * 32, lo = w * cw, hi = min(G, lo + cw);
    int n_gt = 0, n_tie = 0;
    for (int g0 = lo; g0 < hi; g0 += 32) {
        const int g = g0 + lane;
        const uint32_t key = g < hi ? fkey(__ldg(s + g)) : 0u;
        n_gt += __popc(__ballot_sync(0xffffffffu, g < hi && key > prefix));
        n_tie += __popc(__ballot_sync(0xffffffffu, g < hi && key == prefix));
    }
    if (lane == 0) ws[w] = n_tie, ws2[w] = n_gt;
    __syncthreads();
    if (w == 0) {
        // exclusive scans over the 32 warps: tie base, then take base
        const int tie = ws[lane], gt = ws2[lane];
        int x = tie;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        const int tie_base = x - tie;
        const int take = gt + min(max(krem - tie_base, 0), tie);
        int z = take;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        __syncwarp();
        ws[lane] = tie_base;
        ws2[lane] = z - take;
    }
    __syncthreads();
    int run_tie = ws[w], run_sel = ws2[w];
    const uint32_t lt = (1u << lane) - 1u;
    for (int g0 = lo; g0 < hi; g0 += 32) {
        const int g = g0 + lane;
        const uint32_t key = g < hi ? fkey(__ldg(s + g)) : 0u;
        const bool tie = g < hi && key == prefix;
        const uint32_t tb = __ballot_sync(0xffffffffu, tie);
        const bool take = g < hi && (key > prefix || (tie && run_tie + __popc(tb & lt) < krem));
        const uint32_t kb = __ballot_sync(0xffffffffu, take);
        if (take) {
            const int at = run_sel + __popc(kb & lt);
#pragma unroll
            for (int o = 0; o < GRP; ++o) out[at * GRP + o] = g * GRP + o;
        }
        run_tie += __popc(tb);
        run_sel += __popc(kb);
    }
    if (tid < GRP - 1) {
        const int p = G * GRP + tid;
        out[BUDGET + tid] = p < n_ctx ? p : -1;
    }
}

// V13 launcher (`WM_QSA_V2=0`: the original kernels)
void score_topk(const float* q, const float* comp, float* gs, int gs_stride, int* sel, const int* pos, int t, int sms, cudaStream_t s) {
    static const int v2 = [] { const char* e = std::getenv("WM_QSA_V2"); return !(e && e[0] == '0'); }();
    if (!v2) {
        int gx = (gs_stride + 31) / 32;
        if (gx > 2 * sms) gx = 2 * sms;
        if (gx < 1) gx = 1;
        qsa_score_k<<<dim3(gx, (t + 7) / 8), 256, 0, s>>>(q, comp, gs, gs_stride, pos, t);
        qsa_topk_k<<<t, 1024, 0, s>>>(gs, gs_stride, sel, pos);
        return;
    }
    int gx = (gs_stride + 511) / 512;
    if (gx > 8 * sms) gx = 8 * sms;
    if (gx < 1) gx = 1;
#define QS2(RT, KT) qsa_score2_k<RT, KT><<<dim3(gx, (t + RT - 1) / RT), 256, 0, s>>>(q, (const KT*) comp, gs, gs_stride, pos, t)
#define QS2T(KT) do { if (t >= 8) QS2(8, KT); else if (t >= 3) QS2(4, KT); else if (t == 2) QS2(2, KT); else QS2(1, KT); } while (0)
    if (qsa_comp16_host()) QS2T(__half); else QS2T(float);
#undef QS2T
#undef QS2
    qsa_topk2_k<<<t, 1024, 0, s>>>(gs, gs_stride, sel, pos);
}
// E105: the same products as bf16_mv_k as a tiled GEMM for prefill batches (t >= 16): CTA 64 rows x 64 outputs,
// K step 32 through shared memory (weights widened from BF16 on load), 4 x 4 outputs per thread. Same output mapping
// (ring slots / sparse_only rows skipped); f32 accumulation in k order per 32-wide step (not bitwise bf16_mv_k).
__global__ void __launch_bounds__(256) bf16_gemm_k(const void* __restrict__ W, int wf32, const float* __restrict__ x, int x_stride, float* __restrict__ y,
                                                   int y_stride, int R, int K, const int* __restrict__ pos, int t, int ring, int sparse_only) {
    __shared__ float xs[32][64 + 4], ws[32][64 + 4];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int j0 = blockIdx.y * 64, r0 = blockIdx.x * 64;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 32) {
        // 64 x 32 of x and of W: 2048 values each, 8 per thread (transposed into [k][row])
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + 256 * u, row = i >> 5, kk = i & 31;
            xs[kk][row] = j0 + row < t ? x[(size_t) (j0 + row) * x_stride + k0 + kk] : 0.f;
            float wv = 0.f;
            if (r0 + row < R) {
                const size_t o = (size_t) (r0 + row) * K + k0 + kk;
                wv = wf32 ? ((const float*) W)[o] : __uint_as_float((uint32_t) ((const uint16_t*) W)[o] << 16);
            }
            ws[kk][row] = wv;
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < 32; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = xs[kk][ty + 16 * i], b[i] = ws[kk][tx + 16 * i];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int jx = 0; jx < 4; ++jx) acc[i][jx] = fmaf(a[i], b[jx], acc[i][jx]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int j = j0 + ty + 16 * i;
        if (j >= t || (sparse_only && pos[j] + 1 <= NSEL)) continue;
        const int slot = ring ? pos[j] % RING : j;
#pragma unroll
        for (int jx = 0; jx < 4; ++jx) {
            const int r = r0 + tx + 16 * jx;
            if (r < R) y[(size_t) slot * y_stride + r] = acc[i][jx];
        }
    }
}
#include "fgemm.cuh"
static bool gemm_on(int t) {
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("WM_QSA_GEMM");
        on = !(e && e[0] == '0');
    }
    return on && t >= 16;
}
}  // namespace

namespace {
// E106: copy t precomputed raw key rows [t][128] into the ring slots pos % RING
__global__ void qsa_ring_put_k(const float* __restrict__ src, float* __restrict__ raw, const int* __restrict__ pos) {
    const int j = blockIdx.x, d = threadIdx.x;
    raw[(size_t) (pos[j] % RING) * IHD + d] = src[(size_t) j * IHD + d];
}
}  // namespace

// E106: both indexer projections of t prefill rows at once (no ring, no skipped rows): raw_all [t][128], q_all [t][512]
extern "C" int wm_qsa_proj(const void* wk, const void* wq, int wf32, const float* x, int x_stride, float* raw_all, float* q_all, int t, void* stream) {
    if (t < 1 || x_stride % 4) return 1;
    cudaStream_t s = (cudaStream_t) stream;
    if (t >= 64 && qsa_fill()) {  // T100: bitwise bf16_gemm_k
        if (wf32) {
            fgemm<float, true, false>((const float*) wk, x, x_stride, raw_all, IHD, IHD, 2048, t, s);
            fgemm<float, true, false>((const float*) wq, x, x_stride, q_all, IH * IHD, IH * IHD, 2048, t, s);
        } else {
            fgemm<uint16_t, true, false>((const uint16_t*) wk, x, x_stride, raw_all, IHD, IHD, 2048, t, s);
            fgemm<uint16_t, true, false>((const uint16_t*) wq, x, x_stride, q_all, IH * IHD, IH * IHD, 2048, t, s);
        }
        return (int) cudaGetLastError();
    }
    bf16_gemm_k<<<dim3(IHD / 64, (t + 63) / 64), 256, 0, s>>>(wk, wf32, x, x_stride, raw_all, IHD, IHD, 2048, nullptr, t, 0, 0);
    bf16_gemm_k<<<dim3(IH * IHD / 64, (t + 63) / 64), 256, 0, s>>>(wq, wf32, x, x_stride, q_all, IH * IHD, IH * IHD, 2048, nullptr, t, 0, 0);
    return (int) cudaGetLastError();
}
// E106: wm_qsa_keys with the raw keys precomputed (raw_rows [t][128])
extern "C" int wm_qsa_keys_pre(const float* raw_rows, const float* kn, float* raw, float* comp, const int* pos, int t, int rope_dims, float base, float eps, void* stream) {
    if (t < 1 || t + GRP - 1 > RING) return 1;
    cudaStream_t s = (cudaStream_t) stream;
    qsa_ring_put_k<<<t, IHD, 0, s>>>(raw_rows, raw, pos);
    qsa_compress_k<<<t, IHD, 0, s>>>(raw, comp, kn, pos, rope_dims, base, eps);
    return (int) cudaGetLastError();
}
// E106: wm_qsa_select with the indexer q rows precomputed (q_rows [t][512], normalised and roped in place)
extern "C" int wm_qsa_select_pre(float* q_rows, const float* qn, const float* comp, float* gs, int gs_stride, int* sel, const int* pos, int t, int rope_dims,
                                 float base, float eps, int sms, void* stream) {
    if (t < 1) return 1;
    cudaStream_t s = (cudaStream_t) stream;
    qsa_qprep_k<<<dim3(IH, t), IHD, 0, s>>>(q_rows, qn, pos, rope_dims, base, eps);
    score_topk(q_rows, comp, gs, gs_stride, sel, pos, t, sms, s);
    return (int) cudaGetLastError();
}

// Raw indexer keys of t rows into the ring (slot pos % 1024), then compressed keys of completed groups.
// wk [128][2048] bf16; x rows at x + j * x_stride; raw [1024][128]; comp [max_ctx / 4][128].
extern "C" int wm_qsa_keys(const void* wk, int wf32, const float* kn, const float* x, int x_stride, float* raw, float* comp, const int* pos, int t,
                           int rope_dims, float base, float eps, void* stream) {
    if (t < 1 || t + GRP - 1 > RING || x_stride % 4) return 1;
    cudaStream_t s = (cudaStream_t) stream;
    if (gemm_on(t))
        bf16_gemm_k<<<dim3(IHD / 64, (t + 63) / 64), 256, 0, s>>>(wk, wf32, x, x_stride, raw, IHD, IHD, 2048, pos, t, 1, 0);
    else
        bf16_mv_k<<<IHD * 32 / 256, 256, 0, s>>>(wk, wf32, x, x_stride, raw, IHD, IHD, 2048, pos, t, 1, 0);
    qsa_compress_k<<<t, IHD, 0, s>>>(raw, comp, kn, pos, rope_dims, base, eps);
    return (int) cudaGetLastError();
}

// Selection for t rows (after wm_qsa_keys of the same rows). wq [512][2048] bf16; qbuf [t][512] scratch;
// gs [t][gs_stride >= max_ctx / 4] scratch; sel [t][2051] out. Rows that see <= 2051 tokens get 0..pos.
extern "C" int wm_qsa_select(const void* wq, int wf32, const float* qn, const float* x, int x_stride, const float* comp, float* qbuf, float* gs,
                             int gs_stride, int* sel, const int* pos, int t, int rope_dims, float base, float eps, int sms, void* stream) {
    if (t < 1 || x_stride % 4) return 1;
    cudaStream_t s = (cudaStream_t) stream;
    if (gemm_on(t))
        bf16_gemm_k<<<dim3(IH * IHD / 64, (t + 63) / 64), 256, 0, s>>>(wq, wf32, x, x_stride, qbuf, IH * IHD, IH * IHD, 2048, pos, t, 0, 1);
    else
        bf16_mv_k<<<IH * IHD * 32 / 256, 256, 0, s>>>(wq, wf32, x, x_stride, qbuf, IH * IHD, IH * IHD, 2048, pos, t, 0, 1);
    qsa_qprep_k<<<dim3(IH, t), IHD, 0, s>>>(qbuf, qn, pos, rope_dims, base, eps);
    score_topk(qbuf, comp, gs, gs_stride, sel, pos, t, sms, s);
    return (int) cudaGetLastError();
}

// V10: compressed keys stored as f16 (1) or f32 (0) on the current device; scores stay f32
extern "C" int wm_qsa_set_comp16(int on) {
    h_comp16 = on;
    return (int) cudaMemcpyToSymbol(g_comp16, &on, sizeof(int));
}

// V1: this device's M-RoPE table for the QSA indexer (null: identity). Call with the device current.
extern "C" int wm_mrope_set_qsa(const int* tab) {
    return (int) cudaMemcpyToSymbol(g_mrope, &tab, sizeof(tab));
}
