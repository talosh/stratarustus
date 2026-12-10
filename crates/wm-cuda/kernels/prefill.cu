// A4 chunked prefill: GEMM-shaped kernels over a chunk of T prompt rows (T up to a few hundred), each weight tile read
// once per chunk instead of once per row.
//
//   mmq_q8p     : y[t][r] = sum_b dw[r][b] dx[t][b] idot(wq[r][b], xq[t][b])   Q8 planes x int8 activations (DP4A),
//                 the same quantised operands as the decode kernels (integer block dots are exact; only the f32
//                 summation order differs). SwiGLU form: a = silu(gate . x) * (up . x).
//   moe_sort    : (token, slot) pairs grouped by expert, ascending pair index inside an expert (deterministic).
//   moe_gemm_g  : per expert, Q6_K weights (padded 212-byte blocks) x f32 activation rows. Dequantised weights are
//                 exact in f32 (d * sc * q has at most 24 significant bits), so only the summation order differs.
//                 GATE: a[p][r] = silu(gate_e[r] . x[p / 8]) * (up_e[r] . x[p / 8]);  DOWN: yp[p][d] = down_e[d] . a[p]
//   moe_combine : y[t][d] = sum_slot w[t][slot] yp[t * 8 + slot][d], slots in order (no atomics: deterministic)
//   sgemm_f32   : y[t][r] = W[r] . x[t] for f32 weights (the PLE projections)
//   rows helpers: hc_inject / gated_add over T rows in one launch (elementwise: bitwise the per-row kernels)
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>

namespace {
constexpr int D = 2048, HC = 4;

__device__ __forceinline__ float silu(float v) { return v / (1.f + __expf(-v)); }
__device__ __forceinline__ float sigm(float v) { return 1.f / (1.f + __expf(-v)); }

// ---- mmq_q8p: CTA tile 64 rows x 64 tokens, K step 64 (two Q8_0 blocks); 256 threads, 4 x 4 outputs each
constexpr int MB = 64, NBT = 64, KS = 64;
template <bool SWIGLU>
__global__ void __launch_bounds__(256) mmq_q8p_k(const uint8_t* __restrict__ w, const uint8_t* __restrict__ u, const int8_t* __restrict__ xq,
                                                 const float* __restrict__ xd, float* __restrict__ y, int rows, int k, int t) {
    __shared__ int ws[MB][KS / 4 + 1];
    __shared__ int us[SWIGLU ? MB : 1][KS / 4 + 1];
    __shared__ int xs[NBT][KS / 4 + 1];
    __shared__ float wds[MB][2], uds[SWIGLU ? MB : 1][2], xds[NBT][2];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r0 = blockIdx.x * MB, t0 = blockIdx.y * NBT;
    const int nb = k / 32;
    const __half* wd = (const __half*) (w + (size_t) rows * k);
    const __half* ud = SWIGLU ? (const __half*) (u + (size_t) rows * k) : nullptr;
    float acc[4][4] = {}, accu[SWIGLU ? 4 : 1][4] = {};
    for (int k0 = 0; k0 < k; k0 += KS) {
        // weights / activations: 64 rows x 64 bytes = 256 int4 loads each
        {
            const int r = tid >> 2, c = tid & 3;
            int4 v = make_int4(0, 0, 0, 0), vu = v, vx = v;
            if (r0 + r < rows) {
                v = __ldg((const int4*) (w + (size_t) (r0 + r) * k + k0) + c);
                if constexpr (SWIGLU) vu = __ldg((const int4*) (u + (size_t) (r0 + r) * k + k0) + c);
            }
            if (t0 + r < t) vx = __ldg((const int4*) (xq + (size_t) (t0 + r) * k + k0) + c);
            ws[r][4 * c] = v.x, ws[r][4 * c + 1] = v.y, ws[r][4 * c + 2] = v.z, ws[r][4 * c + 3] = v.w;
            if constexpr (SWIGLU) us[r][4 * c] = vu.x, us[r][4 * c + 1] = vu.y, us[r][4 * c + 2] = vu.z, us[r][4 * c + 3] = vu.w;
            xs[r][4 * c] = vx.x, xs[r][4 * c + 1] = vx.y, xs[r][4 * c + 2] = vx.z, xs[r][4 * c + 3] = vx.w;
        }
        if (tid < 128) {
            const int r = tid >> 1, b = tid & 1, blk = k0 / 32 + b;
            wds[r][b] = r0 + r < rows ? __half2float(wd[(size_t) (r0 + r) * nb + blk]) : 0.f;
            if constexpr (SWIGLU) uds[r][b] = r0 + r < rows ? __half2float(ud[(size_t) (r0 + r) * nb + blk]) : 0.f;
        } else {
            const int i = tid - 128, r = i >> 1, b = i & 1;
            xds[r][b] = t0 + r < t ? xd[(size_t) (t0 + r) * nb + k0 / 32 + b] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            int sw[4][4] = {}, su[SWIGLU ? 4 : 1][4] = {};
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                int xv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) xv[j] = xs[tx + 16 * j][8 * b + q];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int wv = ws[ty + 16 * i][8 * b + q];
#pragma unroll
                    for (int j = 0; j < 4; ++j) sw[i][j] = __dp4a(wv, xv[j], sw[i][j]);
                    if constexpr (SWIGLU) {
                        const int uv = us[ty + 16 * i][8 * b + q];
#pragma unroll
                        for (int j = 0; j < 4; ++j) su[i][j] = __dp4a(uv, xv[j], su[i][j]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float dx = xds[tx + 16 * j][b];
                    acc[i][j] += wds[ty + 16 * i][b] * dx * (float) sw[i][j];
                    if constexpr (SWIGLU) accu[i][j] += uds[ty + 16 * i][b] * dx * (float) su[i][j];
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = r0 + ty + 16 * i, tt = t0 + tx + 16 * j;
            if (r < rows && tt < t) {
                if constexpr (SWIGLU) y[(size_t) tt * rows + r] = silu(acc[i][j]) * accu[i][j];
                else y[(size_t) tt * rows + r] = acc[i][j];
            }
        }
}

// ---- MoE grouping. One CTA of 256 threads = experts; pairs <= 8192.
__global__ void __launch_bounds__(256) moe_sort_k(const int* __restrict__ ids, int np, int* __restrict__ offs, int* __restrict__ perm) {
    extern __shared__ int sids[];
    __shared__ int cnt[257];
    const int e = threadIdx.x;
    for (int i = e; i < np; i += 256) sids[i] = ids[i];
    __syncthreads();
    int c = 0;
    for (int i = 0; i < np; ++i) c += sids[i] == e;
    cnt[e + 1] = c;
    if (e == 0) cnt[0] = 0;
    __syncthreads();
    if (e == 0)
        for (int i = 1; i <= 256; ++i) cnt[i] += cnt[i - 1];
    __syncthreads();
    offs[e] = cnt[e];
    if (e == 255) offs[256] = cnt[256];
    int o = cnt[e];
    for (int i = 0; i < np; ++i)
        if (sids[i] == e) perm[o++] = i;
}

// ---- grouped Q6_K x f32 GEMM. CTA: one expert, GM weight rows x GN pairs, K step GK; 256 threads.
// Weights are decoded 16 values per thread (one quad run: 4 x 32-bit loads of ql and of qh, one scale, one d).
constexpr int BBP = 212, QKK = 256;
__device__ __forceinline__ void q6k_decode16(const uint8_t* __restrict__ blk, int i0, float* __restrict__ o) {
    // values i0 .. i0 + 15 of the block (i0 % 16 == 0): one half n, one quad, l = l0 .. l0 + 15
    const int n = i0 >> 7, r = i0 & 127, quad = r >> 5, l0 = r & 31;
    const uint32_t* qlp = (const uint32_t*) (blk + 64 * n + (quad & 1) * 32 + l0);
    const uint32_t* qhp = (const uint32_t*) (blk + 128 + 32 * n + l0);
    const int sc = (int) (int8_t) __ldg(blk + 192 + 8 * n + (l0 >> 4) + 2 * quad);
    const float ds = __half2float(__ushort_as_half(__ldg((const uint16_t*) (blk + 208)))) * (float) sc;   // exact
    const int lsh = quad >= 2 ? 4 : 0, hsh = 2 * quad;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t ql = __ldg(qlp + w), qh = __ldg(qhp + w);
        float4 v;
        float* vp = &v.x;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int lo = (ql >> (8 * b + lsh)) & 0xf, hi = (qh >> (8 * b + hsh)) & 3;
            vp[b] = ds * (float) ((lo | (hi << 4)) - 32);   // exact: |d sc q| has <= 24 significant bits
        }
        *(float4*) (o + 4 * w) = v;
    }
}
// RPT rows per thread, PPT pairs per thread; GM = RPT * (256 / (GN / PPT)), threads: tx = pair group, ty = row group
template <bool GATE, int GM, int GN, int GK, int RPT, int PPT>
__global__ void __launch_bounds__(256) moe_gemm_g_k(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const int* __restrict__ offs,
                                                    const int* __restrict__ perm, const float* __restrict__ x, float* __restrict__ out, int m, int k) {
    // GATE: m = ff rows per expert, k = D, x = token rows [t][D], out = a [pairs][m]
    // DOWN: m = D rows per expert, k = ff, x = a [pairs][ff], out = yp [pairs][m]
    constexpr int TX = GN / PPT, TY = 256 / TX;
    static_assert(GM == RPT * TY, "tile");
    static_assert(GM * GK / 16 <= 256 || (GM * GK / 16) % 256 == 0, "decode split");
    __shared__ __align__(16) float ws[GM][GK + 4];
    __shared__ __align__(16) float us[GATE ? GM : 1][GK + 4];
    __shared__ __align__(16) float xs[GN][GK + 4];
    __shared__ int pr[GN];
    const int e = blockIdx.z, r0 = blockIdx.x * GM;
    const int base = offs[e] + blockIdx.y * GN, n = min(GN, offs[e + 1] - base);
    if (n <= 0) return;
    const int tid = threadIdx.x, tx = tid % TX, ty = tid / TX;
    if (tid < GN) pr[tid] = tid < n ? perm[base + tid] : -1;
    const size_t rowb = (size_t) (k / QKK) * BBP;
    const uint8_t* we = w1 + (size_t) e * m * rowb;
    const uint8_t* ue = GATE ? w2 + (size_t) e * m * rowb : nullptr;
    float acc[RPT][PPT] = {}, accu[GATE ? RPT : 1][PPT] = {};
    __syncthreads();
    for (int k0 = 0; k0 < k; k0 += GK) {
        for (int i = tid; i < GM * GK / 16; i += 256) {
            const int r = i / (GK / 16), c = (i % (GK / 16)) * 16, kk = k0 + c;
            if (r0 + r < m) {
                q6k_decode16(we + (size_t) (r0 + r) * rowb + (kk / QKK) * BBP, kk % QKK, &ws[r][c]);
                if constexpr (GATE) q6k_decode16(ue + (size_t) (r0 + r) * rowb + (kk / QKK) * BBP, kk % QKK, &us[r][c]);
            } else {
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    ws[r][c + q] = 0.f;
                    if constexpr (GATE) us[r][c + q] = 0.f;
                }
            }
        }
        for (int i = tid; i < GN * GK / 4; i += 256) {
            const int j = i / (GK / 4), c = (i % (GK / 4)) * 4, p = pr[j];
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (p >= 0) v = *(const float4*) (GATE ? x + (size_t) (p >> 3) * k + k0 + c : x + (size_t) p * k + k0 + c);
            *(float4*) &xs[j][c] = v;
        }
        __syncthreads();
#pragma unroll 4
        for (int c = 0; c < GK; c += 4) {
            float4 xv[PPT];
#pragma unroll
            for (int j = 0; j < PPT; ++j) xv[j] = *(const float4*) &xs[tx + TX * j][c];
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
                const float4 wv = *(const float4*) &ws[ty + TY * i][c];
#pragma unroll
                for (int j = 0; j < PPT; ++j) acc[i][j] += wv.x * xv[j].x + wv.y * xv[j].y + wv.z * xv[j].z + wv.w * xv[j].w;
                if constexpr (GATE) {
                    const float4 uv = *(const float4*) &us[ty + TY * i][c];
#pragma unroll
                    for (int j = 0; j < PPT; ++j) accu[i][j] += uv.x * xv[j].x + uv.y * xv[j].y + uv.z * xv[j].z + uv.w * xv[j].w;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RPT; ++i)
#pragma unroll
        for (int j = 0; j < PPT; ++j) {
            const int r = r0 + ty + TY * i, p = pr[tx + TX * j];
            if (r < m && p >= 0) out[(size_t) p * m + r] = GATE ? silu(acc[i][j]) * accu[i][j] : acc[i][j];
        }
}

__global__ void moe_combine_k(const float* __restrict__ yp, const float* __restrict__ w, float* __restrict__ y, int t, int dim, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t * dim) return;
    const int tt = i / dim, d = i % dim;
    float s = 0.f;
    for (int j = 0; j < k; ++j) s += w[tt * 8 + j] * yp[((size_t) tt * 8 + j) * dim + d];
    y[i] = s;
}

// ---- f32 GEMM (PLE projections): tile 64 rows x 32 tokens, K step 32
template <int BM, int BN>
__global__ void __launch_bounds__(256) sgemm_k(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int k, int t) {
    __shared__ __align__(16) float ws[BM][36], xs[BN][36];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    float acc[BM / 16][BN / 16] = {};
    for (int k0 = 0; k0 < k; k0 += 32) {
        for (int i = tid; i < BM * 32; i += 256) {
            const int r = i / 32, c = i % 32;
            ws[r][c] = (r0 + r < rows && k0 + c < k) ? w[(size_t) (r0 + r) * k + k0 + c] : 0.f;
        }
        for (int i = tid; i < BN * 32; i += 256) {
            const int r = i / 32, c = i % 32;
            xs[r][c] = (t0 + r < t && k0 + c < k) ? x[(size_t) (t0 + r) * k + k0 + c] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 32; c += 4) {
            float4 xv[BN / 16];
#pragma unroll
            for (int j = 0; j < BN / 16; ++j) xv[j] = *(const float4*) &xs[tx + 16 * j][c];
#pragma unroll
            for (int i = 0; i < BM / 16; ++i) {
                const float4 wv = *(const float4*) &ws[ty + 16 * i][c];
#pragma unroll
                for (int j = 0; j < BN / 16; ++j) acc[i][j] += wv.x * xv[j].x + wv.y * xv[j].y + wv.z * xv[j].z + wv.w * xv[j].w;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < BM / 16; ++i)
#pragma unroll
        for (int j = 0; j < BN / 16; ++j) {
            const int r = r0 + ty + 16 * i, tt = t0 + tx + 16 * j;
            if (r < rows && tt < t) y[(size_t) tt * rows + r] = acc[i][j];
        }
}

// ---- rows helpers (elementwise: bitwise the per-row kernels)
__global__ void hc_inject_rows_k(float* __restrict__ h, const float* __restrict__ o, const float* __restrict__ inj, int t) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t * HC * D) return;
    const int tt = i / (HC * D), j = i % (HC * D);
    h[i] += o[(size_t) tt * D + j % D] * inj[tt * 4 + j / D];
}
// y[t] += sigmoid(lg[t][ne]) * x[t]   (the merged router's shared-expert gate row)
__global__ void gated_add_rows_k(float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ lg, int rr, int ne, int t) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t * D) return;
    y[i] += sigm(lg[(size_t) (i / D) * rr + ne]) * x[i];
}

// ---- GatedResidual over a chunk (A4). Same per-row math as hc_gated_residual.cu (norm / quantise identical to
// gr_norm_k with T = 1; down and up as DP4A GEMMs over the full K instead of per-group split-K partials).
constexpr int R = 256, H = HC * D, NB_H = H / 32, NB_R = R / 32;
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// grid (HC groups, t rows): n = h * rstd * gamma per 2048-group -> int8 per 32 (xq [t][H], xd [t][NB_H]), rstd [t][HC]
__global__ void __launch_bounds__(256) gr_norm_rows_k(const float* __restrict__ h, const float* __restrict__ nw, float* __restrict__ rstd, float eps,
                                                      int8_t* __restrict__ xqg, float* __restrict__ xdg) {
    constexpr int NB_G = D / 32;
    __shared__ float ssw[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = blockIdx.x, t = blockIdx.y;
    const int off = g * D + tid * 8;
    const float4 nw0 = __ldg((const float4*) (nw + off)), nw1 = __ldg((const float4*) (nw + off + 4));
    float n[8];
    const float4 a = __ldg((const float4*) (h + (size_t) t * H + off)), b = __ldg((const float4*) (h + (size_t) t * H + off + 4));
    n[0] = a.x; n[1] = a.y; n[2] = a.z; n[3] = a.w; n[4] = b.x; n[5] = b.y; n[6] = b.z; n[7] = b.w;
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ss += n[j] * n[j];
    ss = wsum(ss);
    if (lane == 0) ssw[warp] = ss;
    __syncthreads();
    const float w8[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
    ss = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) ss += ssw[w];
    const float r = rsqrtf(ss / (float) D + eps);
    if (tid == 0) rstd[t * HC + g] = r;
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        n[j] *= r * w8[j];
        amax = fmaxf(amax, fabsf(n[j]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
    int q[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int b0 = __float2int_rn(n[4 * k] * id) & 0xff, b1 = __float2int_rn(n[4 * k + 1] * id) & 0xff;
        const int b2 = __float2int_rn(n[4 * k + 2] * id) & 0xff, b3 = __float2int_rn(n[4 * k + 3] * id) & 0xff;
        q[k] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    *(int2*) (xqg + (size_t) t * H + off) = make_int2(q[0], q[1]);
    if ((tid & 3) == 0) xdg[t * NB_H + g * NB_G + (tid >> 2)] = d;
}
// grid t, 128 threads: inj [t][4] = 2 sigmoid(W_inj . n / 4), W_inj native Q8_0 [4][H]
__global__ void __launch_bounds__(128) gr_inj_rows_k(const uint8_t* __restrict__ wi, const int8_t* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ inj) {
    const int t = blockIdx.x, row = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc = 0.f;
    for (int b = lane; b < NB_H; b += 32) {
        const uint8_t* blk = wi + ((size_t) row * NB_H + b) * 34;
        const float dw = __half2float(__ushort_as_half(*(const unsigned short*) blk));
        const unsigned short* q16 = (const unsigned short*) (blk + 2);
        const int4 xa = __ldg((const int4*) (xq + (size_t) t * H + b * 32)), xb = __ldg((const int4*) (xq + (size_t) t * H + b * 32 + 16));
        const int xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        int s = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) s = __dp4a((int) __ldg(q16 + 2 * i) | ((int) __ldg(q16 + 2 * i + 1) << 16), xv[i], s);
        acc += dw * xd[(size_t) t * NB_H + b] * (float) s;
    }
    acc = wsum(acc);
    if (lane == 0) inj[t * HC + row] = 2.f * sigm(acc / (float) HC);
}
// grid t, 256 threads: v = silu(pre / 4) -> int8 per 32 (tq [t][R], td [t][NB_R])
__global__ void __launch_bounds__(256) gr_mid_rows_k(const float* __restrict__ pre, int8_t* __restrict__ tq, float* __restrict__ td) {
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float a = pre[(size_t) t * R + tid] / (float) HC;
    const float v = a * sigm(a);
    const float amax = wmax(fabsf(v));
    const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
    tq[(size_t) t * R + tid] = (int8_t) __float2int_rn(v * id);
    if (lane == 0) td[t * NB_R + warp] = d;
}
// grid (D / 256, t): x[t][d] = mean_s sigmoid(gl[t][s D + d]) * h[t][s D + d] * rstd[t][s] * gamma[s D + d]
__global__ void __launch_bounds__(256) gr_comb_rows_k(const float* __restrict__ gl, const float* __restrict__ h, const float* __restrict__ rstd,
                                                      const float* __restrict__ nw, float* __restrict__ x) {
    const int t = blockIdx.y, col = blockIdx.x * 256 + threadIdx.x;
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const int row = s * D + col;
        const float n = h[(size_t) t * H + row] * rstd[t * HC + s] * nw[row];
        acc += sigm(gl[(size_t) t * H + row]) * n;
    }
    x[(size_t) t * D + col] = acc / (float) HC;
}
}  // namespace

extern "C" {
int wm_mmq_q8p(const uint8_t* w, const int8_t* xq, const float* xd, float* y, int rows, int k, int t, void* s) {
    if (k % KS) return 1;
    mmq_q8p_k<false><<<dim3((rows + MB - 1) / MB, (t + NBT - 1) / NBT), 256, 0, (cudaStream_t) s>>>(w, nullptr, xq, xd, y, rows, k, t);
    return (int) cudaGetLastError();
}
int wm_mmq_q8p_swiglu(const uint8_t* gate, const uint8_t* up, const int8_t* xq, const float* xd, float* a, int rows, int k, int t, void* s) {
    if (k % KS) return 1;
    mmq_q8p_k<true><<<dim3((rows + MB - 1) / MB, (t + NBT - 1) / NBT), 256, 0, (cudaStream_t) s>>>(gate, up, xq, xd, a, rows, k, t);
    return (int) cudaGetLastError();
}
// ids [t][8] -> offs [257], perm [t * k] (pairs p = row * 8 + slot; k must be 8)
int wm_moe_sort(const int* ids, int t, int* offs, int* perm, void* s) {
    const int np = t * 8;
    if (np > 8192) return 1;
    moe_sort_k<<<1, 256, np * sizeof(int), (cudaStream_t) s>>>(ids, np, offs, perm);
    return (int) cudaGetLastError();
}
// a [t * 8][ff] = silu(gate . x) * (up . x) per pair; max_pairs bounds the pairs of one expert (<= t)
// Tiles: narrow (8 pairs x 128 rows, K step 32) while experts average < 16 pairs, else wide (32 x 64, K step 64).
static bool moe_wide(int max_pairs) {
    static int force = -1;
    if (force < 0) {
        const char* v = getenv("WM_MOE_TILE");
        force = v ? (v[0] == 'w' ? 1 : v[0] == 'n' ? 0 : 2) : 2;
    }
    return force != 0;   // the wide tile measured faster at T = 256 .. 1024 (narrow: WM_MOE_TILE=n)
}
int wm_moe_gate_up_g(const void* gate, const void* up, const int* offs, const int* perm, const float* x, float* a, int ff, int dim, int max_pairs, void* s) {
    if (dim % 64 || dim % QKK) return 1;
    if (moe_wide(max_pairs))
        moe_gemm_g_k<true, 64, 32, 64, 4, 2><<<dim3((ff + 63) / 64, (max_pairs + 31) / 32, 256), 256, 0, (cudaStream_t) s>>>((const uint8_t*) gate, (const uint8_t*) up, offs, perm, x, a, ff, dim);
    else
        moe_gemm_g_k<true, 128, 8, 32, 4, 1><<<dim3((ff + 127) / 128, (max_pairs + 7) / 8, 256), 256, 0, (cudaStream_t) s>>>((const uint8_t*) gate, (const uint8_t*) up, offs, perm, x, a, ff, dim);
    return (int) cudaGetLastError();
}
// yp [t * 8][dim] = down_e . a[p]
int wm_moe_down_g(const void* down, const int* offs, const int* perm, const float* a, float* yp, int ff, int dim, int max_pairs, void* s) {
    if (ff % 64 || ff % QKK) return 1;
    if (moe_wide(max_pairs))
        moe_gemm_g_k<false, 64, 32, 64, 4, 2><<<dim3((dim + 63) / 64, (max_pairs + 31) / 32, 256), 256, 0, (cudaStream_t) s>>>((const uint8_t*) down, nullptr, offs, perm, a, yp, dim, ff);
    else
        moe_gemm_g_k<false, 128, 8, 32, 4, 1><<<dim3((dim + 127) / 128, (max_pairs + 7) / 8, 256), 256, 0, (cudaStream_t) s>>>((const uint8_t*) down, nullptr, offs, perm, a, yp, dim, ff);
    return (int) cudaGetLastError();
}
int wm_moe_combine(const float* yp, const float* w, float* y, int t, int dim, int k, void* s) {
    moe_combine_k<<<(t * dim + 255) / 256, 256, 0, (cudaStream_t) s>>>(yp, w, y, t, dim, k);
    return (int) cudaGetLastError();
}
int wm_sgemm_f32(const float* w, const float* x, float* y, int rows, int k, int t, void* s) {
    sgemm_k<64, 32><<<dim3((rows + 63) / 64, (t + 31) / 32), 256, 0, (cudaStream_t) s>>>(w, x, y, rows, k, t);
    return (int) cudaGetLastError();
}
int wm_hc_inject_rows(float* h, const float* o, const float* inj, int t, void* s) {
    hc_inject_rows_k<<<(t * HC * D + 255) / 256, 256, 0, (cudaStream_t) s>>>(h, o, inj, t);
    return (int) cudaGetLastError();
}
int wm_gated_add_rows(float* y, const float* x, const float* lg, int rr, int ne, int t, void* s) {
    gated_add_rows_k<<<(t * D + 255) / 256, 256, 0, (cudaStream_t) s>>>(y, x, lg, rr, ne, t);
    return (int) cudaGetLastError();
}
// A4 GatedResidual over t rows. Scratch: xq [t][H] int8, xd [t][NB_H], rstd [t][4], pre [t][256], tq [t][256],
// td [t][8], gl [t][H]. Outputs x [t][D] and inj [t][4]. wd / wu in the planes layout, wi native Q8_0.
int wm_gr_chunk(const float* h, const float* nw, const uint8_t* wd, const uint8_t* wu, const uint8_t* wi, int8_t* xq, float* xd, float* rstd,
                float* pre, int8_t* tq, float* td, float* gl, float* x, float* inj, int t, float eps, void* s) {
    cudaStream_t st = (cudaStream_t) s;
    gr_norm_rows_k<<<dim3(HC, t), 256, 0, st>>>(h, nw, rstd, eps, xq, xd);
    mmq_q8p_k<false><<<dim3(R / MB, (t + NBT - 1) / NBT), 256, 0, st>>>(wd, nullptr, xq, xd, pre, R, H, t);
    if (wi != nullptr) gr_inj_rows_k<<<t, 128, 0, st>>>(wi, xq, xd, inj);
    gr_mid_rows_k<<<t, 256, 0, st>>>(pre, tq, td);
    mmq_q8p_k<false><<<dim3(H / MB, (t + NBT - 1) / NBT), 256, 0, st>>>(wu, nullptr, tq, td, gl, H, R, t);
    gr_comb_rows_k<<<dim3(D / 256, t), 256, 0, st>>>(gl, h, rstd, nw, x);
    return (int) cudaGetLastError();
}
}
