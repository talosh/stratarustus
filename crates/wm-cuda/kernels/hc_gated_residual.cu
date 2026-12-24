// Hyper-connection GatedResidual for a verify window of T = 1..4 tokens (docs/QWEN4_MATH.md), Qwen4 shapes only:
// D = 2048, HC = 4 (H = 8192), rank R = 256. Weights are the GGUF's Q8_0 tensors as they are on disk.
//
//   A: per token, grouped RMS (4 x 2048) -> n = h * rstd * gamma (GGUF gamma = 1 + w_HF, folded by the converter) -> int8 per 32-block in shared memory;
//      then DP4A GEMVs: pre = W_down . n (256 rows, 8 per CTA) and, in one extra CTA, inj = 2 sigmoid(W_inj . n / 4).
//   B: t = silu(pre / 4) -> int8 in shared memory; per output column d the 4 rows s*D + d of W_up:
//      g = sigmoid(W_up . t); x[d] = mean_s g_s * n_s[d] (n recomputed from h and A's rstd).
//
// Replaces norm, quantise, down, act, up, mix and inject (7 dependent steps) with 2 kernels.
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "cc.cuh"
#include "xspin.cuh"

extern "C" int wm_act_np(const void* w);
extern "C" int wm_act_np_at(const void* w, const char* fn);
extern "C" int wm_act_fixed();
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

// E048: planes layout (E035): all 32-byte quant payloads first, then all fp16 scales. blk = absolute block index,
// nblk = blocks in the whole matrix. One aligned 8-byte load instead of four 2-byte loads; same bytes, same lanes.
__device__ __forceinline__ void load_w8p(const uint8_t* w, size_t blk, size_t nblk, int sub, int& w0, int& w1, float& dw) {
    dw = __half2float(__ushort_as_half(__ldg((const unsigned short*) (w + nblk * QK) + blk)));
    const int2 q = __ldg((const int2*) (w + blk * QK) + sub);
    w0 = q.x;
    w1 = q.y;
}
// E089: int8 weights times f32 activations (8 per lane, fixed order)
__device__ __forceinline__ float dot8f(int w0, int w1, const float* xp) {
    const float4 a = *(const float4*) xp, c = *(const float4*) (xp + 4);
    float p = (float) (int8_t) (w0) * a.x;
    p = fmaf((float) (int8_t) (w0 >> 8), a.y, p);
    p = fmaf((float) (int8_t) (w0 >> 16), a.z, p);
    p = fmaf((float) (int8_t) (w0 >> 24), a.w, p);
    p = fmaf((float) (int8_t) (w1), c.x, p);
    p = fmaf((float) (int8_t) (w1 >> 8), c.y, p);
    p = fmaf((float) (int8_t) (w1 >> 16), c.z, p);
    return fmaf((float) (int8_t) (w1 >> 24), c.w, p);
}
// Split-K by RMS group: CTA (rg, g) handles K-slice g (= group g, 2048 wide) of row group rg (8 W_down rows; rg == R / 8 is
// the 4 W_inj rows). A slice is exactly one RMS group, so each CTA normalises only its own 2048 inputs. Partial sums go
// to pre_p [HC][T][R] / inj_p [HC][T][HC]; gr_b adds the 4 partials (fixed order, deterministic).
// PP-5 (FIX, x2f): plane 2 staged in shared memory beside plane 1 (it was read from global / L2 per block), one integer
// chain per (row, block): I = 256 dot(w, q1) + dot(w, q2), one scale xd / 256 (staged pre-scaled: exact).
template <int T, bool P = false, bool PRE = false, bool F = false, int NP = 1, bool FIX = false>
__global__ void __launch_bounds__(256) gr_a(const float* __restrict__ h, const float* __restrict__ nw, const uint8_t* __restrict__ wd,
                                            const uint8_t* __restrict__ wi, float* __restrict__ pre_p, float* __restrict__ inj_p,
                                            float* __restrict__ rstd, float eps, const int8_t* __restrict__ xqg = nullptr,
                                            const float* __restrict__ xdg = nullptr, const float* __restrict__ xfg = nullptr,
                                            const int8_t* __restrict__ xq2 = nullptr, const float* __restrict__ xd2 = nullptr,
                                            const int8_t* __restrict__ xq3 = nullptr, const float* __restrict__ xd3 = nullptr) {
    constexpr int NB_G = D / QK;   // 64 blocks per slice
    __shared__ __align__(16) int8_t xq[T][D];
    __shared__ __align__(16) int8_t xqf[FIX ? T : 1][FIX ? D : 16];
    __shared__ float xd[T][NB_G];
    __shared__ float ssw[T][8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rg = blockIdx.x, g = blockIdx.y;
    const bool is_inj = rg == R / 8;
    // Issue the first weight load before the norm so its latency overlaps the norm.
    const int row = is_inj ? warp : rg * 8 + warp;
    const bool active = !is_inj || warp < HC;
    const uint8_t* wr = (is_inj ? wi : wd) + (size_t) row * NB_H * BB + (size_t) g * NB_G * BB;
    const int sub = lane & 3;
    int w0 = 0, w1 = 0;
    float dw = 0.f;
    // planar W_down (P): absolute block of (row, slice g, b) is row * NB_H + g * NB_G + b; W_inj stays native
    const bool planar = P && !is_inj;
    const size_t pblk = (size_t) row * NB_H + (size_t) g * NB_G, pn = (size_t) R * NB_H;
    if (active) {
        if (planar) load_w8p(wd, pblk + (lane >> 2), pn, sub, w0, w1, dw);
        else load_w8(wr + (size_t) (lane >> 2) * BB, sub, w0, w1, dw);
    }
    if constexpr (F) {
        // E089: f32 normalised rows straight from gr_norm_k<F> (global / L2), no shared staging
    } else if constexpr (PRE) {
        // E086: the slice's normalised, quantised rows come from gr_norm_k (computed once, not by each of 33 CTAs)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            *(int2*) &xq[t][tid * 8] = __ldg((const int2*) (xqg + (size_t) t * H + g * D + tid * 8));
            if constexpr (FIX) *(int2*) &xqf[t][tid * 8] = __ldg((const int2*) (xq2 + (size_t) t * H + g * D + tid * 8));
            if ((tid & 3) == 0) xd[t][tid >> 2] = FIX ? __ldg(xdg + t * NB_H + g * NB_G + (tid >> 2)) * (1.f / 256.f) : __ldg(xdg + t * NB_H + g * NB_G + (tid >> 2));
        }
        __syncthreads();
    } else {
    // norm: thread owns 8 inputs: block tid / 4, part tid % 4
    const int off = g * D + tid * 8;
    const float4 nw0 = __ldg((const float4*) (nw + off)), nw1 = __ldg((const float4*) (nw + off + 4));
    float n[T][8];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4 a = __ldg((const float4*) (h + (size_t) t * H + off)), b = __ldg((const float4*) (h + (size_t) t * H + off + 4));
        n[t][0] = a.x; n[t][1] = a.y; n[t][2] = a.z; n[t][3] = a.w;
        n[t][4] = b.x; n[t][5] = b.y; n[t][6] = b.z; n[t][7] = b.w;
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) ss += n[t][j] * n[t][j];
        ss = warp_sum(ss);
        if (lane == 0) ssw[t][warp] = ss;
    }
    __syncthreads();
    const float w8[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float ss = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) ss += ssw[t][w];
        const float r = rsqrtf(ss / (float) D + eps);
        if (rg == 0 && tid == 0) rstd[t * HC + g] = r;
        float amax = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            n[t][j] *= r * w8[j];
            amax = fmaxf(amax, fabsf(n[t][j]));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        int q[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int b0 = __float2int_rn(n[t][4 * k] * id) & 0xff, b1 = __float2int_rn(n[t][4 * k + 1] * id) & 0xff;
            const int b2 = __float2int_rn(n[t][4 * k + 2] * id) & 0xff, b3 = __float2int_rn(n[t][4 * k + 3] * id) & 0xff;
            q[k] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        *(int2*) &xq[t][tid * 8] = make_int2(q[0], q[1]);
        if constexpr (FIX) {
            // PP-8: plane 2 at d / 256 in the CTA (T = 1: no gr_norm_k launch); gr_norm_k<FIX>'s expressions (bitwise)
            const float ip = id * 256.f;
            int qq[2];
#pragma unroll
            for (int k2 = 0; k2 < 2; ++k2) {
                int word = 0;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float r = n[t][4 * k2 + e] - (float) __float2int_rn(n[t][4 * k2 + e] * id) * d;
                    word |= (max(-128, min(127, __float2int_rn(r * ip))) & 0xff) << (8 * e);
                }
                qq[k2] = word;
            }
            *(int2*) &xqf[t][tid * 8] = make_int2(qq[0], qq[1]);
            if ((tid & 3) == 0) xd[t][tid >> 2] = d * (1.f / 256.f);
        } else {
            if ((tid & 3) == 0) xd[t][tid >> 2] = d;
        }
    }
    __syncthreads();
    }
    if (!active) return;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma unroll 2
    for (int b = lane >> 2; b < NB_G; b += 8) {
        int nw0_ = 0, nw1_ = 0;
        float ndw = 0.f;
        if (b + 8 < NB_G) {
            if (planar) load_w8p(wd, pblk + b + 8, pn, sub, nw0_, nw1_, ndw);
            else load_w8(wr + (size_t) (b + 8) * BB, sub, nw0_, nw1_, ndw);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if constexpr (F) {
                acc[t] += dw * dot8f(w0, w1, xfg + (size_t) t * H + g * D + b * QK + 8 * sub);
            } else {
                const int2 xv = *(const int2*) &xq[t][b * QK + 8 * sub];
                if constexpr (FIX) {
                    const int2 x2 = *(const int2*) &xqf[t][b * QK + 8 * sub];
                    const int s1 = __dp4a(w1, xv.y, __dp4a(w0, xv.x, 0));
                    acc[t] += dw * xd[t][b] * (float) __dp4a(w1, x2.y, __dp4a(w0, x2.x, s1 << 8));
                } else if constexpr (NP == 1) {
                    acc[t] += dw * xd[t][b] * (float) __dp4a(w1, xv.y, __dp4a(w0, xv.x, 0));
                } else {
                    // E091: residual passes from the prepass planes (global / L2)
                    const size_t qo = (size_t) t * H + g * D + b * QK + 8 * sub, dofs = (size_t) t * NB_H + g * NB_G + b;
                    float part = xd[t][b] * (float) __dp4a(w1, xv.y, __dp4a(w0, xv.x, 0));
                    const int2 x2 = __ldg((const int2*) (xq2 + qo));
                    part += __ldg(xd2 + dofs) * (float) __dp4a(w1, x2.y, __dp4a(w0, x2.x, 0));
                    if constexpr (NP == 3) {
                        const int2 x3 = __ldg((const int2*) (xq3 + qo));
                        part += __ldg(xd3 + dofs) * (float) __dp4a(w1, x3.y, __dp4a(w0, x3.x, 0));
                    }
                    acc[t] += dw * part;
                }
            }
        }
        w0 = nw0_; w1 = nw1_; dw = ndw;
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) {
            if (is_inj) inj_p[(g * T + t) * HC + row] = v;
            else pre_p[(g * T + t) * R + row] = v;
        }
    }
}

template <int T, bool P = false, bool PRE = false, bool F = false, int NP = 1, bool FIX = false>
__global__ void __launch_bounds__(256) gr_b(const float* __restrict__ h, const float* __restrict__ nw, const float* __restrict__ rstd,
                                            const float* __restrict__ pre_p, const float* __restrict__ inj_p, float* __restrict__ inj,
                                            const uint8_t* __restrict__ wu, float* __restrict__ x, const int8_t* __restrict__ tqg = nullptr,
                                            const float* __restrict__ tdg = nullptr, const float* __restrict__ tfg = nullptr) {
    // E091: NP passes: tqg / tdg hold NP planes of [8][R] / [8][NB_R]
    __shared__ __align__(16) int8_t tqp[NP][T][R];
    __shared__ float tdp[NP][T][NB_R];
    auto& tq = tqp[0];
    auto& td = tdp[0];
    __shared__ __align__(16) float tf[F ? T : 1][F ? R : 4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if constexpr (F) {
#pragma unroll
        for (int t = 0; t < T; ++t) tf[t][tid] = tfg[t * R + tid];
    } else if constexpr (PRE) {
        // E086: silu(pre / 4) quantised once by gr_mid_k (which also wrote inj), not by each of 256 CTAs
#pragma unroll
        for (int p = 0; p < NP; ++p)
#pragma unroll
            for (int t = 0; t < T; ++t) {
                tqp[p][t][tid] = tqg[p * 8 * R + t * R + tid];
                if (lane == 0) tdp[p][t][warp] = tdg[p * 8 * NB_R + t * NB_R + warp];
            }
    } else {
    if (inj_p != nullptr && blockIdx.x == 0 && tid < T * HC) {
        const float v = inj_p[tid] + inj_p[T * HC + tid] + inj_p[2 * T * HC + tid] + inj_p[3 * T * HC + tid];
        inj[tid] = 2.f * sigmoidf_(v / (float) HC);
    }
    // t = silu(pre / 4), int8 per 32-block: warp w quantizes block w of every token
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float* p = pre_p + t * R + tid;
        const float a = (__ldg(p) + __ldg(p + T * R) + __ldg(p + 2 * T * R) + __ldg(p + 3 * T * R)) / (float) HC;
        const float v = a * sigmoidf_(a);
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        tq[t][tid] = (int8_t) __float2int_rn(v * id);
        if (lane == 0) td[t][warp] = d;
        if constexpr (NP > 1) {
            // PP-8: the residual planes in the CTA (T = 1: no gr_mid_k launch); gr_mid_k's expressions (bitwise)
            float r = v - (float) __float2int_rn(v * id) * d;
#pragma unroll
            for (int p = 1; p < NP; ++p) {
                const float am = FIX ? 0.f : warp_max(fabsf(r));
                const float dp = FIX ? d * (1.f / 256.f) : am / 127.f, ip = FIX ? id * 256.f : dp != 0.f ? 1.f / dp : 0.f;
                const int qv = FIX ? max(-128, min(127, __float2int_rn(r * ip))) : __float2int_rn(r * ip);
                tqp[p][t][tid] = (int8_t) qv;
                if (lane == 0) tdp[p][t][warp] = dp;
                r -= (float) qv * dp;
            }
        }
    }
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
        if constexpr (P) load_w8p(wu, (size_t) row * NB_R + b, (size_t) H * NB_R, sub, w0, w1, dw);
        else load_w8(wu + (size_t) row * NB_R * BB + (size_t) b * BB, sub, w0, w1, dw);
        const float nwr = __ldg(nw + row);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float gsum;
            if constexpr (F) {
                gsum = warp_sum(dw * dot8f(w0, w1, &tf[t][b * QK + 8 * sub]));
            } else {
                const int2 xv = *(const int2*) &tq[t][b * QK + 8 * sub];
                if constexpr (NP == 1) {
                    gsum = warp_sum(dw * td[t][b] * (float) __dp4a(w1, xv.y, __dp4a(w0, xv.x, 0)));
                } else {
                    float part = td[t][b] * (float) __dp4a(w1, xv.y, __dp4a(w0, xv.x, 0));
#pragma unroll
                    for (int p = 1; p < NP; ++p) {
                        const int2 xp = *(const int2*) &tqp[p][t][b * QK + 8 * sub];
                        part += tdp[p][t][b] * (float) __dp4a(w1, xp.y, __dp4a(w0, xp.x, 0));
                    }
                    gsum = warp_sum(dw * part);
                }
            }
            const float n = __ldg(h + (size_t) t * H + row) * __ldg(rstd + t * HC + s) * nwr;
            acc[t] += sigmoidf_(gsum) * n;
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) x[(size_t) t * D + col] = acc[t] / (float) HC;
    }
}
// E086 prepasses (T >= 2): the per-row preparation gr_a / gr_b repeat in every CTA, done once. Same expressions in
// the same order as the in-kernel code above (bit-identical results).
// PP-3 (FIX, `WM_ACT=x2f`): plane 2 at the fixed scale d1 / 256, levels clamped to [-128, 127]
template <int T, bool F = false, int NP = 1, bool FIX = false>
__global__ void __launch_bounds__(256) gr_norm_k(const float* __restrict__ h, const float* __restrict__ nw, float* __restrict__ rstd, float eps,
                                                 int8_t* __restrict__ xqg, float* __restrict__ xdg, float* __restrict__ xfg = nullptr) {
    // E091: NP > 1 writes pass p's planes at xqg + p * 8 * H / xdg + p * 8 * NB_H
    constexpr int NB_G = D / QK;
    __shared__ float ssw[T][8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = blockIdx.x;
    const int off = g * D + tid * 8;
    const float4 nw0 = __ldg((const float4*) (nw + off)), nw1 = __ldg((const float4*) (nw + off + 4));
    float n[T][8];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4 a = __ldg((const float4*) (h + (size_t) t * H + off)), b = __ldg((const float4*) (h + (size_t) t * H + off + 4));
        n[t][0] = a.x; n[t][1] = a.y; n[t][2] = a.z; n[t][3] = a.w;
        n[t][4] = b.x; n[t][5] = b.y; n[t][6] = b.z; n[t][7] = b.w;
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) ss += n[t][j] * n[t][j];
        ss = warp_sum(ss);
        if (lane == 0) ssw[t][warp] = ss;
    }
    __syncthreads();
    const float w8[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float ss = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) ss += ssw[t][w];
        const float r = rsqrtf(ss / (float) D + eps);
        if (tid == 0) rstd[t * HC + g] = r;
        float amax = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            n[t][j] *= r * w8[j];
            amax = fmaxf(amax, fabsf(n[t][j]));
        }
        if constexpr (F) {
            float* o = xfg + (size_t) t * H + off;
            *(float4*) o = make_float4(n[t][0], n[t][1], n[t][2], n[t][3]);
            *(float4*) (o + 4) = make_float4(n[t][4], n[t][5], n[t][6], n[t][7]);
            continue;
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        int q[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int b0 = __float2int_rn(n[t][4 * k] * id) & 0xff, b1 = __float2int_rn(n[t][4 * k + 1] * id) & 0xff;
            const int b2 = __float2int_rn(n[t][4 * k + 2] * id) & 0xff, b3 = __float2int_rn(n[t][4 * k + 3] * id) & 0xff;
            q[k] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        *(int2*) (xqg + (size_t) t * H + off) = make_int2(q[0], q[1]);
        if ((tid & 3) == 0) xdg[t * NB_H + g * NB_G + (tid >> 2)] = d;
        if constexpr (NP > 1) {
            float r[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) r[j] = n[t][j] - (float) __float2int_rn(n[t][j] * id) * d;
#pragma unroll
            for (int p = 1; p < NP; ++p) {
                float dp, ip;
                if (FIX) {
                    dp = d * (1.f / 256.f), ip = id * 256.f;
                } else {
                    float am = 0.f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(r[j]));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    dp = am / 127.f, ip = dp != 0.f ? 1.f / dp : 0.f;
                }
                int qq[2];
#pragma unroll
                for (int k2 = 0; k2 < 2; ++k2) {
                    int word = 0;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int qv = FIX ? max(-128, min(127, __float2int_rn(r[4 * k2 + e] * ip))) : __float2int_rn(r[4 * k2 + e] * ip);
                        r[4 * k2 + e] -= (float) qv * dp;
                        word |= (qv & 0xff) << (8 * e);
                    }
                    qq[k2] = word;
                }
                *(int2*) (xqg + (size_t) p * 8 * H + (size_t) t * H + off) = make_int2(qq[0], qq[1]);
                if ((tid & 3) == 0) xdg[(size_t) p * 8 * NB_H + t * NB_H + g * NB_G + (tid >> 2)] = dp;
            }
        }
    }
}

template <int T, bool F = false, int NP = 1, bool FIX = false>
__global__ void __launch_bounds__(256) gr_mid_k(const float* __restrict__ pre_p, const float* __restrict__ inj_p, float* __restrict__ inj,
                                                int8_t* __restrict__ tqg, float* __restrict__ tdg, float* __restrict__ tfg = nullptr) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (inj_p != nullptr && tid < T * HC) {
        const float v = inj_p[tid] + inj_p[T * HC + tid] + inj_p[2 * T * HC + tid] + inj_p[3 * T * HC + tid];
        inj[tid] = 2.f * sigmoidf_(v / (float) HC);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float* p = pre_p + t * R + tid;
        const float a = (__ldg(p) + __ldg(p + T * R) + __ldg(p + 2 * T * R) + __ldg(p + 3 * T * R)) / (float) HC;
        const float v = a * sigmoidf_(a);
        if constexpr (F) {
            tfg[t * R + tid] = v;
            continue;
        }
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        tqg[t * R + tid] = (int8_t) __float2int_rn(v * id);
        if (lane == 0) tdg[t * NB_R + warp] = d;
        if constexpr (NP > 1) {
            float r = v - (float) __float2int_rn(v * id) * d;
#pragma unroll
            for (int p = 1; p < NP; ++p) {
                const float am = FIX ? 0.f : warp_max(fabsf(r));
                const float dp = FIX ? d * (1.f / 256.f) : am / 127.f, ip = FIX ? id * 256.f : dp != 0.f ? 1.f / dp : 0.f;
                const int qv = FIX ? max(-128, min(127, __float2int_rn(r * ip))) : __float2int_rn(r * ip);
                tqg[p * 8 * R + t * R + tid] = (int8_t) qv;
                if (lane == 0) tdg[p * 8 * NB_R + t * NB_R + warp] = dp;
                r -= (float) qv * dp;
            }
        }
    }
}

// ---- T032 (sm_70+, `WM_GR_FUSE=0` reverts): two launches instead of four for T = 2..4, and a faster down kernel for T = 1.
// Same expressions in the same order: bitwise. Past 4 rows they run out of registers; the prepass kernels stay.
// the normalised, quantised slice g of every token into shared memory (gr_norm_k's expressions); writes rstd when `out`
template <int T>
__device__ __forceinline__ void norm_slice(const float* h, const float* nw, float eps, int g, int tid, int8_t (*xq)[D], float (*xd)[D / QK], float (*ssw)[8], float* rstd, bool out) {
    const int warp = tid >> 5, lane = tid & 31, off = g * D + tid * 8;
    const float4 nw0 = __ldg((const float4*) (nw + off)), nw1 = __ldg((const float4*) (nw + off + 4));
    float n[T][8];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4 a = __ldg((const float4*) (h + (size_t) t * H + off)), b = __ldg((const float4*) (h + (size_t) t * H + off + 4));
        n[t][0] = a.x; n[t][1] = a.y; n[t][2] = a.z; n[t][3] = a.w; n[t][4] = b.x; n[t][5] = b.y; n[t][6] = b.z; n[t][7] = b.w;
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) ss += n[t][j] * n[t][j];
        ss = warp_sum(ss);
        if (lane == 0) ssw[t][warp] = ss;
    }
    __syncthreads();
    const float w8[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float ss = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) ss += ssw[t][w];
        const float r = rsqrtf(ss / (float) D + eps);
        if (out && tid == 0) rstd[t * HC + g] = r;
        float amax = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) { n[t][j] *= r * w8[j]; amax = fmaxf(amax, fabsf(n[t][j])); }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        int q[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int b0 = __float2int_rn(n[t][4 * k] * id) & 0xff, b1 = __float2int_rn(n[t][4 * k + 1] * id) & 0xff;
            const int b2 = __float2int_rn(n[t][4 * k + 2] * id) & 0xff, b3 = __float2int_rn(n[t][4 * k + 3] * id) & 0xff;
            q[k] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        *(int2*) &xq[t][tid * 8] = make_int2(q[0], q[1]);
        if ((tid & 3) == 0) xd[t][tid >> 2] = d;
    }
}
// T119: both cards need the whole GatedResidual of the same residual; over NVLink each computes one half of the rows of W_down and of the columns of x, and
// stores it, value by value with the exchange's tag (xspin.cuh), in the other card's memory too. The up kernel waits for the other card's partial sums while
// its weights load; what computes a column of x then waits for the partner's and stores both. The same numbers: bitwise.
struct GrX {
    int c;                          // rows [128 c, 128 c + 128), columns [1024 c, 1024 c + 1024) are this card's
    const int* ctl;                 // ctl[3]: the window's tag
    int e;                          // the exchange's number in the window
    long long *pre_put, *x_put;     // [4][T][128], [T][1024] in the other card's memory
    const long long *pre_rx, *x_rx; // and in this one's
    int* late;
    __device__ int tag() const { return __ldg(ctl + 3) << 8 | e; }
};
// gr_a (planar W_down) with the norm in it and AH weight groups requested ahead
template <int T, int AH, bool X = false>
__global__ void __launch_bounds__(256) gr_a2(const float* __restrict__ h, const float* __restrict__ nw, const uint8_t* __restrict__ wd,
                                             const uint8_t* __restrict__ wi, float* __restrict__ pre_p, float* __restrict__ inj_p, float* __restrict__ rstd, float eps, GrX ex) {
    constexpr int NB_G = D / QK;
    const int tag = X ? ex.tag() : 0;
    __shared__ __align__(16) int8_t xq[T][D];
    __shared__ float xd[T][NB_G];
    __shared__ float ssw[T][8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rg = blockIdx.x, g = blockIdx.y, sub = lane & 3;
    const bool is_inj = rg == (X ? R / 16 : R / 8);
    const int row = is_inj ? warp : (X ? ex.c * R / 2 : 0) + rg * 8 + warp;
    const bool active = !is_inj || warp < HC;
    const uint8_t* wr = wi + (size_t) row * NB_H * BB + (size_t) g * NB_G * BB;
    const size_t pblk = (size_t) row * NB_H + (size_t) g * NB_G, pn = (size_t) R * NB_H;
    int w0[8], w1[8];
    float dw[8];
    auto req = [&](int i) {
        const int b = (lane >> 2) + 8 * i;
        if (!is_inj) load_w8p(wd, pblk + b, pn, sub, w0[i], w1[i], dw[i]);
        else load_w8(wr + (size_t) b * BB, sub, w0[i], w1[i], dw[i]);
    };
    if (active) {
#pragma unroll
        for (int i = 0; i < AH; ++i) req(i);
    }
    norm_slice<T>(h, nw, eps, g, tid, xq, xd, ssw, rstd, rg == 0);
    __syncthreads();
    if (!active) return;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b = (lane >> 2) + 8 * i;
        if (AH < 8 && i + AH < 8) req(i + AH);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int2 xv = *(const int2*) &xq[t][b * QK + 8 * sub];
            acc[t] += dw[i] * xd[t][b] * (float) __dp4a(w1[i], xv.y, __dp4a(w0[i], xv.x, 0));
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) {
            if (is_inj) inj_p[(g * T + t) * HC + row] = v;
            else {
                pre_p[(g * T + t) * R + row] = v;
                if (X) xput(ex.pre_put + (g * T + t) * (R / 2) + row % (R / 2), v, tag);
            }
        }
    }
}
// M values per lane summed over the warp at once: each step halves the values a lane carries (the lane's bit picks the half it
// keeps), so M sums cost M - 1 + (5 - log2 M) shuffles instead of 5 M. Every sum is warp_sum's tree (o = 16, 8, 4, 2, 1; only the
// order inside a single addition differs): bitwise. Lane l ends with value index = its top log2(M) bits.
template <int M>
__device__ __forceinline__ float pack_sum(float* v, int lane) {
    int o = 16;
#pragma unroll
    for (int m = M / 2; m > 0; m >>= 1, o >>= 1) {
        const bool hi = lane & o;
#pragma unroll
        for (int i = 0; i < m; ++i) {
            const float keep = hi ? v[i + m] : v[i], send = hi ? v[i] : v[i + m];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    float r = v[0];
#pragma unroll
    for (int q = 16 / M; q > 0; q >>= 1) r += __shfl_xor_sync(0xffffffffu, r, q);
    return r;
}
// gr_b (planar W_up) that quantises its own t (CTA 0 writes inj) and sums its 4 T products packed
template <int T, bool X = false>
__global__ void __launch_bounds__(256) gr_b3(const float* __restrict__ h, const float* __restrict__ nw, const float* __restrict__ rstd,
                                             const float* __restrict__ pre_p, const float* __restrict__ inj_p, float* __restrict__ inj, const uint8_t* __restrict__ wu,
                                             float* __restrict__ x, GrX ex) {
    constexpr int TT = T > 4 ? 8 : T > 2 ? 4 : T, M = 4 * TT, SO = 32 / M;   // SO: lanes between the values of s and s + 1
    const int tag = X ? ex.tag() : 0;
    __shared__ __align__(16) int8_t tq[T][R];
    __shared__ float td[T][NB_R];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = (X ? ex.c * D / 2 : 0) + blockIdx.x * 8 + warp, b = lane >> 2, sub = lane & 3;
    int w0[HC], w1[HC];
    float dw[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) load_w8p(wu, (size_t) (s * D + col) * NB_R + b, (size_t) H * NB_R, sub, w0[s], w1[s], dw[s]);
    if (inj_p != nullptr && blockIdx.x == 0 && tid < T * HC) {
        const float v = inj_p[tid] + inj_p[T * HC + tid] + inj_p[2 * T * HC + tid] + inj_p[3 * T * HC + tid];
        inj[tid] = 2.f * sigmoidf_(v / (float) HC);
    }
    float px[X ? 4 * T : 1];   // X: the other card's rows, [slice][T] (warps 0-3 or 4-7)
    const bool other = X && tid / (R / 2) != ex.c;
    if (other) xwait<X ? 4 * T : 1>(ex.pre_rx + tid % (R / 2), R / 2, tag, px, ex.late);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float* p = pre_p + t * R + tid;
        float a;
        if (other) a = (px[X ? t : 0] + px[X ? T + t : 0] + px[X ? 2 * T + t : 0] + px[X ? 3 * T + t : 0]) / (float) HC;
        else a = (__ldg(p) + __ldg(p + T * R) + __ldg(p + 2 * T * R) + __ldg(p + 3 * T * R)) / (float) HC;
        const float v = a * sigmoidf_(a);
        const float amax = warp_max(fabsf(v)), d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        tq[t][tid] = (int8_t) __float2int_rn(v * id);
        if (lane == 0) td[t][warp] = d;
    }
    __syncthreads();
    float v[M];
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            if (t >= T) { v[t * HC + s] = 0.f; continue; }
            const int2 xv = *(const int2*) &tq[t][b * QK + 8 * sub];
            v[t * HC + s] = dw[s] * td[t][b] * (float) __dp4a(w1[s], xv.y, __dp4a(w0[s], xv.x, 0));
        }
    const float sg = sigmoidf_(pack_sum<M>(v, lane));
    float sv[HC];
    sv[0] = sg;
#pragma unroll
    for (int s = 1; s < HC; ++s) sv[s] = __shfl_xor_sync(0xffffffffu, sg, s * SO);
    const int t = lane / (4 * SO);
    if (lane % (4 * SO) || t >= T) return;
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const int row = s * D + col;
        const float n = __ldg(h + (size_t) t * H + row) * __ldg(rstd + t * HC + s) * __ldg(nw + row);
        acc += sv[s] * n;
    }
    const float r = acc / (float) HC;
    x[(size_t) t * D + col] = r;
    if constexpr (X) {
        const int at = t * (D / 2) + col % (D / 2);
        float o;
        xput(ex.x_put + at, r, tag);
        xwait<1>(ex.x_rx + at, 0, tag, &o, ex.late);
        x[(size_t) t * D + (col ^ (D / 2))] = o;
    }
}

bool gr_fuse() {
    static const bool on = wm_turing("WM_GR_FUSE");
    return on;
}
bool gr_f32() {
    static int on = -1;
    if (on < 0) {
        const char* v = getenv("WM_ACT");
        on = v && v[0] == 'f' && v[1] == '3' && v[2] == '2' && v[3] == 0;
    }
    return on;
}
int gr_passes() {
    static int n = -1;
    if (n < 0) {
        const char* v = getenv("WM_ACT");
        n = v && (strcmp(v, "x2") == 0 || strcmp(v, "x2f") == 0) ? 2 : v && strcmp(v, "x3") == 0 ? 3 : 1;
    }
    return n;
}
// PP-3: `WM_ACT=x2f` (fixed plane-2 scale); PP-15: the phase-aware answer of the activation module
bool gr_fix() { return wm_act_fixed() != 0; }
// X2P-4: the per-weight pass count (WM_X2_ONLY filter, q8_0_matvec_dp4a.cu)
int gr_np(const void* w) { return gr_passes() == 1 ? 1 : wm_act_np_at(w, __func__); }
bool gr_t1() {
    static int on = -1;
    if (on < 0) {
        const char* v = getenv("WM_GR_T1");
        on = !(v && v[0] == '0');
    }
    return on;
}
bool gr_pre_on(int t) {
    static int on = -1;
    if (on < 0) {
        const char* v = getenv("WM_GR_PRE");
        on = !(v && v[0] == '0');
    }
    return on && t >= 2;
}
// per-device prepass scratch (up to 8 rows): xq [8][H], xd [8][NB_H], tq [8][R], td [8][NB_R]
struct GrPre {
    int8_t* xq;
    float* xd;
    int8_t* tq;
    float* td;
    float* xf;   // E089: [8][H] normalised f32 rows
    float* tf;   // E089: [8][R] silu(pre / 4) f32
};
int g_gr_slot = 0;   // E087: main / side stream slot
GrPre* gr_pre_scratch() {
    static GrPre gs[8][2] = {};
    int d = 0;
    cudaGetDevice(&d);
    GrPre* g = &gs[d][g_gr_slot];
    if (!g->xq) {
        cudaMalloc(&g->xq, 3 * 8 * H);   // E091: up to 3 passes, plane p at + p * 8 * H
        cudaMalloc(&g->xd, sizeof(float) * 3 * 8 * NB_H);
        cudaMalloc(&g->tq, 3 * 8 * R);
        cudaMalloc(&g->td, sizeof(float) * 3 * 8 * NB_R);
        cudaMalloc(&g->xf, sizeof(float) * 8 * H);
        cudaMalloc(&g->tf, sizeof(float) * 8 * R);
    }
    return g;
}
}  // namespace

// T119: the GatedResidual with the work split between the cards (GrX): both launches. t <= 8, planar weights, over a link only. Each card's slots hold
// wm_hc_gr_slot() 64-bit values; two in turn. Returns 100 where it does not apply (nothing launched).
extern "C" int wm_hc_gr_slot() { return 8 * (HC * R / 2 + D / 2); }
extern "C" int wm_hc_gr_split(const float* h, const float* norm_w, const void* w_down, const void* w_inj, const void* w_up, float* pre_p, float* inj_p, float* rstd, float* inj, float* x, int t, float eps,
                              int planes, int card, const int* ctl, int e, long long* put, const long long* rx, int* late, void* stream) {
    if (!gr_fuse() || gr_f32() || gr_passes() != 1 || !planes || t < 1 || t > 8 || e < 0 || e > 255) return 100;
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t *wd = (const uint8_t*) w_down, *wi = (const uint8_t*) w_inj, *wu = (const uint8_t*) w_up;
    const int xo = 8 * HC * R / 2;
    const GrX ex{card, ctl, e, put, put + xo, rx, rx + xo, late};
#define GRX(TT)                                                                                                                              \
    case TT:                                                                                                                                 \
        gr_a2<TT, 4, true><<<dim3(R / 16 + (wi != nullptr ? 1 : 0), HC), 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps, ex);       \
        gr_b3<TT, true><<<D / 16, 256, 0, s>>>(h, norm_w, rstd, pre_p, wi != nullptr ? inj_p : nullptr, inj, wu, x, ex);                     \
        break;
    switch (t) { GRX(1) GRX(2) GRX(3) GRX(4) GRX(5) GRX(6) GRX(7) GRX(8) }
#undef GRX
    return (int) cudaGetLastError();
}
// pre_p [4][T][256] and inj_p [4][T][4] are partial sums (scratch); inj [T][4] (skipped if w_inj == null), rstd [T][4],
// x [T][2048]; all device pointers.
extern "C" int wm_hc_gr_a(const float* h, const float* norm_w, const void* w_down, const void* w_inj, float* pre_p, float* inj_p,
                          float* rstd, int t, float eps, int planes, void* stream) {
    const dim3 grid(R / 8 + (w_inj != nullptr ? 1 : 0), HC);
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t *wd = (const uint8_t*) w_down, *wi = (const uint8_t*) w_inj;
    if (gr_np(wd) > 1) {
        GrPre* g = gr_pre_scratch();
        const int8_t *q2 = g->xq + 8 * H, *q3 = g->xq + 16 * H;
        const float *d2 = g->xd + 8 * NB_H, *d3 = g->xd + 16 * NB_H;
        // PP-8 (`WM_GR_T1=0` reverts): x2f at T = 1 normalises and quantises both planes in gr_a's CTAs, as int8 does
        if (t == 1 && gr_np(wd) == 2 && gr_fix() && gr_t1()) {
            if (planes) gr_a<1, true, false, false, 2, true><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps);
            else gr_a<1, false, false, false, 2, true><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps);
            return (int) cudaGetLastError();
        }
#define GRAM(TT, NP)                                                                                                                  \
    if (NP == 2 && gr_fix()) gr_norm_k<TT, false, NP, true><<<HC, 256, 0, s>>>(h, norm_w, rstd, eps, g->xq, g->xd);                    \
    else gr_norm_k<TT, false, NP><<<HC, 256, 0, s>>>(h, norm_w, rstd, eps, g->xq, g->xd);                                              \
    if (NP == 2 && gr_fix() && planes) gr_a<TT, true, true, false, NP, true><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps, g->xq, g->xd, nullptr, q2, d2, q3, d3); \
    else if (NP == 2 && gr_fix()) gr_a<TT, false, true, false, NP, true><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps, g->xq, g->xd, nullptr, q2, d2, q3, d3); \
    else if (planes) gr_a<TT, true, true, false, NP><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps, g->xq, g->xd, nullptr, q2, d2, q3, d3); \
    else gr_a<TT, false, true, false, NP><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps, g->xq, g->xd, nullptr, q2, d2, q3, d3);
#define GRAP(TT) if (gr_np(wd) == 2) { GRAM(TT, 2) } else { GRAM(TT, 3) } break;
        switch (t) {
            case 1: GRAP(1)
            case 2: GRAP(2)
            case 3: GRAP(3)
            case 4: GRAP(4)
            case 5: GRAP(5)
            case 6: GRAP(6)
            case 7: GRAP(7)
            case 8: GRAP(8)
            default: return 1;
        }
#undef GRAP
#undef GRAM
        return (int) cudaGetLastError();
    }
    if (gr_f32()) {
        GrPre* g = gr_pre_scratch();
#define GRAF(TT)                                                                                                                      \
    gr_norm_k<TT, true><<<HC, 256, 0, s>>>(h, norm_w, rstd, eps, g->xq, g->xd, g->xf);                                                   \
    planes ? gr_a<TT, true, true, true><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps, g->xq, g->xd, g->xf)           \
           : gr_a<TT, false, true, true><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps, g->xq, g->xd, g->xf);         \
    break;
        switch (t) {
            case 1: GRAF(1)
            case 2: GRAF(2)
            case 3: GRAF(3)
            case 4: GRAF(4)
            case 5: GRAF(5)
            case 6: GRAF(6)
            case 7: GRAF(7)
            case 8: GRAF(8)
            default: return 1;
        }
#undef GRAF
        return (int) cudaGetLastError();
    }
    if (gr_fuse() && planes && t <= 4) {
#define GRA2(TT) case TT: gr_a2<TT, 4><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps, GrX{}); break;
        switch (t) { GRA2(1) GRA2(2) GRA2(3) GRA2(4) }
#undef GRA2
        return (int) cudaGetLastError();
    }
    if (gr_pre_on(t)) {
        GrPre* g = gr_pre_scratch();
#define GRA(TT)                                                                                                                       \
    gr_norm_k<TT><<<HC, 256, 0, s>>>(h, norm_w, rstd, eps, g->xq, g->xd);                                                               \
    planes ? gr_a<TT, true, true><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps, g->xq, g->xd)                        \
           : gr_a<TT, false, true><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps, g->xq, g->xd);                      \
    break;
        switch (t) {
            case 2: GRA(2)
            case 3: GRA(3)
            case 4: GRA(4)
            case 5: GRA(5)
            case 6: GRA(6)
            case 7: GRA(7)
            case 8: GRA(8)
            default: return 1;
        }
#undef GRA
        return (int) cudaGetLastError();
    }
    switch (t) {
        case 1: planes ? gr_a<1, true><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps) : gr_a<1><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps); break;
        case 2: planes ? gr_a<2, true><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps) : gr_a<2><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps); break;
        case 3: planes ? gr_a<3, true><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps) : gr_a<3><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps); break;
        case 4: planes ? gr_a<4, true><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps) : gr_a<4><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps); break;
        case 5: planes ? gr_a<5, true><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps) : gr_a<5><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps); break;
        case 6: planes ? gr_a<6, true><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps) : gr_a<6><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps); break;
        case 7: planes ? gr_a<7, true><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps) : gr_a<7><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps); break;
        case 8: planes ? gr_a<8, true><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps) : gr_a<8><<<grid, 256, 0, s>>>(h, norm_w, wd, wi, pre_p, inj_p, rstd, eps); break;
        default: return 1;
    }
    return (int) cudaGetLastError();
}

extern "C" int wm_hc_gr_b(const float* h, const float* norm_w, const float* rstd, const float* pre_p, const float* inj_p, float* inj,
                          const void* w_up, float* x, int t, int planes, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* wu = (const uint8_t*) w_up;
    if (gr_np(wu) > 1) {
        // PP-8: two planes at T = 1: silu(pre / 4) and its planes in gr_b's CTAs (no gr_mid_k), fixed or adaptive
        if (t == 1 && gr_np(wu) == 2 && gr_t1()) {
            if (gr_fix()) planes ? gr_b<1, true, false, false, 2, true><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x)
                                 : gr_b<1, false, false, false, 2, true><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x);
            else planes ? gr_b<1, true, false, false, 2><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x)
                        : gr_b<1, false, false, false, 2><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x);
            return (int) cudaGetLastError();
        }
        GrPre* g = gr_pre_scratch();
#define GRBM(TT, NP)                                                                                                                  \
    if (NP == 2 && gr_fix()) gr_mid_k<TT, false, NP, true><<<1, 256, 0, s>>>(pre_p, inj_p, inj, g->tq, g->td);                          \
    else gr_mid_k<TT, false, NP><<<1, 256, 0, s>>>(pre_p, inj_p, inj, g->tq, g->td);                                                    \
    planes ? gr_b<TT, true, true, false, NP><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x, g->tq, g->td)             \
           : gr_b<TT, false, true, false, NP><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x, g->tq, g->td);
#define GRBP(TT) if (gr_np(wu) == 2) { GRBM(TT, 2) } else { GRBM(TT, 3) } break;
        switch (t) {
            case 1: GRBP(1)
            case 2: GRBP(2)
            case 3: GRBP(3)
            case 4: GRBP(4)
            case 5: GRBP(5)
            case 6: GRBP(6)
            case 7: GRBP(7)
            case 8: GRBP(8)
            default: return 1;
        }
#undef GRBP
#undef GRBM
        return (int) cudaGetLastError();
    }
    if (gr_f32()) {
        GrPre* g = gr_pre_scratch();
#define GRBF(TT)                                                                                                                      \
    gr_mid_k<TT, true><<<1, 256, 0, s>>>(pre_p, inj_p, inj, g->tq, g->td, g->tf);                                                       \
    planes ? gr_b<TT, true, true, true><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x, g->tq, g->td, g->tf)           \
           : gr_b<TT, false, true, true><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x, g->tq, g->td, g->tf);         \
    break;
        switch (t) {
            case 1: GRBF(1)
            case 2: GRBF(2)
            case 3: GRBF(3)
            case 4: GRBF(4)
            case 5: GRBF(5)
            case 6: GRBF(6)
            case 7: GRBF(7)
            case 8: GRBF(8)
            default: return 1;
        }
#undef GRBF
        return (int) cudaGetLastError();
    }
    if (gr_fuse() && planes && t >= 2 && t <= 4) {
#define GRB3(TT) case TT: gr_b3<TT><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x, GrX{}); break;
        switch (t) { GRB3(2) GRB3(3) GRB3(4) }
#undef GRB3
        return (int) cudaGetLastError();
    }
    if (gr_pre_on(t)) {
        GrPre* g = gr_pre_scratch();
#define GRB(TT)                                                                                                                       \
    gr_mid_k<TT><<<1, 256, 0, s>>>(pre_p, inj_p, inj, g->tq, g->td);                                                                   \
    planes ? gr_b<TT, true, true><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x, g->tq, g->td)                        \
           : gr_b<TT, false, true><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x, g->tq, g->td);                      \
    break;
        switch (t) {
            case 2: GRB(2)
            case 3: GRB(3)
            case 4: GRB(4)
            case 5: GRB(5)
            case 6: GRB(6)
            case 7: GRB(7)
            case 8: GRB(8)
            default: return 1;
        }
#undef GRB
        return (int) cudaGetLastError();
    }
    switch (t) {
        case 1: planes ? gr_b<1, true><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x) : gr_b<1><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x); break;
        case 2: planes ? gr_b<2, true><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x) : gr_b<2><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x); break;
        case 3: planes ? gr_b<3, true><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x) : gr_b<3><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x); break;
        case 4: planes ? gr_b<4, true><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x) : gr_b<4><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x); break;
        case 5: planes ? gr_b<5, true><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x) : gr_b<5><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x); break;
        case 6: planes ? gr_b<6, true><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x) : gr_b<6><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x); break;
        case 7: planes ? gr_b<7, true><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x) : gr_b<7><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x); break;
        case 8: planes ? gr_b<8, true><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x) : gr_b<8><<<D / 8, 256, 0, s>>>(h, norm_w, rstd, pre_p, inj_p, inj, wu, x); break;
        default: return 1;
    }
    return (int) cudaGetLastError();
}

extern "C" void wm_gr_scratch_slot(int slot) { g_gr_slot = slot ? 1 : 0; }
