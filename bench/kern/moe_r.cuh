// Q6R: shared-memory / operand-delivery research candidates for the routed-expert GEMM (moe_dp4a_k, FUSED two-plane
// path, Q6_K weights). Included by moe_bench.cu after the production kernels. Every candidate must be bitwise equal
// to production (same per-(row, pair) float sequence), checked against the production kernel on the same inputs.
#pragma once
#include <vector>
#include <cstdio>
#include <functional>

template <typename T> static std::vector<T> down(const T* d, size_t n);
static double maxrel(const std::vector<float>& a, const std::vector<float>& b, size_t* nbit);

// ---- R2: activation tile layouts (XL). 0 = production [j][w]; 1 = transposed (q-groups of one r contiguous:
// word 32h + 8r + 4lq + e stored at 16r + 8h + 4lq + e); 2 = production plus 8 padding words between the halves.
template <int XL> struct XLay {
    static constexpr int XS = XL == 2 ? 72 : 64;  // words per staged pair row
    __device__ static __forceinline__ int st(int w) {
        if (XL == 1) return ((w & 24) << 1) | ((w & 32) >> 2) | (w & 7);
        if (XL == 2) return w + ((w & 32) >> 2);
        return w;
    }
    __device__ static __forceinline__ int ld(int h, int r, int l0) {
        if (XL == 1) return 16 * r + 8 * h + (l0 >> 2);
        if (XL == 2) return 40 * h + 8 * r + (l0 >> 2);
        return 32 * h + 8 * r + (l0 >> 2);
    }
};

template <bool GATE, int NT, int XL, int ABL = 0>
__global__ void __launch_bounds__(256) moe_xl_k(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const int* __restrict__ offs,
                                                const int* __restrict__ perm, const int2* __restrict__ tiles, const int* __restrict__ ntiles,
                                                const int8_t* __restrict__ xq1, const int8_t* __restrict__ xq2, const float* __restrict__ xd2,
                                                float* __restrict__ out, int m, int k) {
    using L = XLay<XL>;
    constexpr int NW = 2, XS = L::XS;
    if ((int) blockIdx.y >= *ntiles) return;
    const int2 tl = tiles[blockIdx.y];
    const int e = tl.x, base = tl.y, n = min(NT, offs[e + 1] - base);
    __shared__ __align__(16) int x1s[NT][XS], x2s[NT][XS];
    __shared__ float d2s[NT][8];
    __shared__ int xr[NT], pr[NT];
    const int tid = threadIdx.x, slot = tid >> 2, q = tid & 3, h = q >> 1, l0 = (q & 1) * 16;
    if (tid < NT) {
        const int p = tid < n ? perm[base + tid] : -1;
        pr[tid] = p;
        xr[tid] = p < 0 ? -1 : (GATE ? p >> 3 : p);
    }
    const int nb = k / QKK;
    const int row0 = blockIdx.x * (GATE ? 64 : 128) + slot;
    const uint8_t* wb[NW];
    size_t gw[NW];
    bool ok[NW];
    if constexpr (GATE) {
        wb[0] = w1, wb[1] = w2;
        gw[0] = gw[1] = ((size_t) e * m + row0) * nb;
        ok[0] = ok[1] = row0 < m;
    } else {
        wb[0] = wb[1] = w1;
        gw[0] = ((size_t) e * m + row0) * nb;
        gw[1] = ((size_t) e * m + row0 + 64) * nb;
        ok[0] = row0 < m;
        ok[1] = row0 + 64 < m;
    }
    float acc[NW][NT];
#pragma unroll
    for (int a = 0; a < NW; ++a)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[a][j] = 0.f;
    for (int kb = 0; kb < nb; ++kb) {
        __syncthreads();
        for (int i = tid; i < NT * 64; i += 256) {
            const int j = i >> 6, w = i & 63, r = xr[j];
            int v1 = 0, v2 = 0;
            if (ABL & 2) {  // ablation: no staging global loads
                v1 = r * 7 + w + kb;
                v2 = v1 ^ 0x5a5a;
            } else if (r >= 0) {
                v1 = __ldg((const int*) (xq1 + (size_t) r * k + kb * QKK) + w);
                v2 = __ldg((const int*) (xq2 + (size_t) r * k + kb * QKK) + w);
            }
            x1s[j][L::st(w)] = v1;
            x2s[j][L::st(w)] = v2;
        }
        if (tid < NT * 8) {
            const int j = tid >> 3, b = tid & 7, r = xr[j];
            d2s[j][b] = r >= 0 ? xd2[(size_t) r * (k / 32) + kb * 8 + b] : 0.f;
        }
        int W[NW][4][4];
        float ws[NW][4];
#pragma unroll
        for (int a = 0; a < NW; ++a) {
            if (!ok[a] || (ABL & 1)) {  // ablation 1: no weight loads (register constants)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    ws[a][r] = (ABL & 1) ? 1.f + kb : 0.f;
#pragma unroll
                    for (int c = 0; c < 4; ++c) W[a][r][c] = (ABL & 1) ? (tid * 0x01010101 + kb + 5 * r + c) : 0;
                }
                continue;
            }
            const uint8_t* blk = q6s_blk(wb[a], gw[a] + kb);
            const float d = q6s_d(wb[a], gw[a] + kb);
            if (ABL & 64) {  // V1: one LDG.128 each for ql (A, B) and qh (H) of this thread's run, one LDG.64 for the scales
                const int4 A4 = __ldg((const int4*) (blk + 64 * h + l0)), B4 = __ldg((const int4*) (blk + 64 * h + 32 + l0));
                const int4 H4 = __ldg((const int4*) (blk + 128 + 32 * h + l0));
                const uint2 S8 = __ldg((const uint2*) (blk + 192 + 8 * h));
                const int lq = l0 >> 4;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint32_t sw = r < 2 ? S8.x : S8.y;
                    ws[a][r] = d * (float) (int8_t) (sw >> (8 * (lq + 2 * (r & 1))));
                    if (ABL & 128) ws[a][r] *= 0.25f;  // V2: exact (power of two)
                }
                const uint32_t Av[4] = {(uint32_t) A4.x, (uint32_t) A4.y, (uint32_t) A4.z, (uint32_t) A4.w};
                const uint32_t Bv[4] = {(uint32_t) B4.x, (uint32_t) B4.y, (uint32_t) B4.z, (uint32_t) B4.w};
                const uint32_t Hv[4] = {(uint32_t) H4.x, (uint32_t) H4.y, (uint32_t) H4.z, (uint32_t) H4.w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t A = Av[c], B = Bv[c], H = Hv[c];
                    if (ABL & 128) {
                        // V2: 4 (q - 32) per byte = ((q ^ 32) << 2) as int8 (bits 6, 7 of q ^ 32 are zero: no carry
                        // between bytes); the x4 is taken back exactly by ws / 4 (float(4 ii) = 4 float(ii))
                        W[a][0][c] = (int) ((((A & 0x0F0F0F0Fu) | ((H << 4) & 0x30303030u)) ^ 0x20202020u) << 2);
                        W[a][1][c] = (int) ((((B & 0x0F0F0F0Fu) | ((H << 2) & 0x30303030u)) ^ 0x20202020u) << 2);
                        W[a][2][c] = (int) (((((A >> 4) & 0x0F0F0F0Fu) | (H & 0x30303030u)) ^ 0x20202020u) << 2);
                        W[a][3][c] = (int) (((((B >> 4) & 0x0F0F0F0Fu) | ((H >> 2) & 0x30303030u)) ^ 0x20202020u) << 2);
                    } else {
                        W[a][0][c] = (int) __vsub4((A & 0x0F0F0F0Fu) | ((H << 4) & 0x30303030u), 0x20202020u);
                        W[a][1][c] = (int) __vsub4((B & 0x0F0F0F0Fu) | ((H << 2) & 0x30303030u), 0x20202020u);
                        W[a][2][c] = (int) __vsub4(((A >> 4) & 0x0F0F0F0Fu) | (H & 0x30303030u), 0x20202020u);
                        W[a][3][c] = (int) __vsub4(((B >> 4) & 0x0F0F0F0Fu) | ((H >> 2) & 0x30303030u), 0x20202020u);
                    }
                }
                continue;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) ws[a][r] = d * (float) (int8_t) __ldg(blk + 192 + 8 * h + (l0 >> 4) + 2 * r);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t A = ld32u(blk + 64 * h + l0 + 4 * c), B = ld32u(blk + 64 * h + 32 + l0 + 4 * c);
                const uint32_t H = ld32u(blk + 128 + 32 * h + l0 + 4 * c);
                W[a][0][c] = (int) __vsub4((A & 0x0F0F0F0Fu) | ((H << 4) & 0x30303030u), 0x20202020u);
                W[a][1][c] = (int) __vsub4((B & 0x0F0F0F0Fu) | ((H << 2) & 0x30303030u), 0x20202020u);
                W[a][2][c] = (int) __vsub4(((A >> 4) & 0x0F0F0F0Fu) | (H & 0x30303030u), 0x20202020u);
                W[a][3][c] = (int) __vsub4(((B >> 4) & 0x0F0F0F0Fu) | ((H >> 2) & 0x30303030u), 0x20202020u);
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (j >= n) break;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int xo = L::ld(h, r, l0);
                int4 x1, x2;
                float s2;
                if (ABL & 4) {  // ablation 4: no inner shared loads
                    x1 = make_int4(j + kb, r, xo, j ^ r);
                    x2 = make_int4(j, r + kb, xo + 1, j);
                    s2 = 0.5f + j;
                } else {
                    x1 = *(const int4*) &x1s[j][xo], x2 = *(const int4*) &x2s[j][xo];
                    s2 = d2s[j][4 * h + r];
                }
#pragma unroll
                for (int a = 0; a < NW; ++a) {
                    int ii;
                    if (ABL & 16) {  // ablation 16: no DP4A (one IADD3-class op per plane instead of four DP4A)
                        ii = (W[a][r][0] ^ x1.x) + ((W[a][r][1] ^ x2.y) << 8);
                    } else {
                        const int i1 = __dp4a(W[a][r][3], x1.w, __dp4a(W[a][r][2], x1.z, __dp4a(W[a][r][1], x1.y, __dp4a(W[a][r][0], x1.x, 0))));
                        ii = __dp4a(W[a][r][3], x2.w, __dp4a(W[a][r][2], x2.z, __dp4a(W[a][r][1], x2.y, __dp4a(W[a][r][0], x2.x, i1 << 8))));
                    }
                    const float fi = (ABL & 8) ? __int_as_float(ii) : (float) ii;  // ablation 8: no I2F
                    acc[a][j] = fmaf(ws[a][r] * s2, fi, acc[a][j]);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        float v[NW];
#pragma unroll
        for (int a = 0; a < NW; ++a) {
            v[a] = acc[a][j];
            v[a] += __shfl_xor_sync(0xffffffffu, v[a], 1);
            v[a] += __shfl_xor_sync(0xffffffffu, v[a], 2);
        }
        if (q == 0 && j < n) {
            if constexpr (GATE) {
                if (ok[0]) out[(size_t) pr[j] * m + row0] = silu(v[0]) * v[1];
            } else {
                if (ok[0]) out[(size_t) pr[j] * m + row0] = v[0];
                if (ok[1]) out[(size_t) pr[j] * m + row0 + 64] = v[1];
            }
        }
    }
}

// ---- harness: production reference, then each candidate checked bitwise and timed (gate_up and down separately)
struct MoeCtx {
    int t, ff, dim, nt;
    size_t mt;
    const uint8_t *g, *u, *dn;
    const int *offs, *perm;
    const float* x;
    float *act, *yp;
    std::vector<float> ref_act, ref_yp;
    float t_g = 0, t_d = 0;
    int ne = 256;
};
using Launch = std::function<void(const MoeCtx&, bool gate)>;
template <typename TM> static void moe_r_ref(MoeCtx& c, TM& tm) {
    DpScratch& d = g_dp[0];
    c.nt = c.t * 8 / 256 >= 12 ? 16 : 8;
    c.mt = (size_t) c.t * 8 / c.nt + 256;
    const int n32x = c.t * c.dim / 32, n32a = c.t * 8 * c.ff / 32;
    moe_tiles_k<<<1, 256>>>(c.offs, c.nt, d.tiles, d.nt);
    auto kg = [&] {
        quant2_k<<<(n32x + 7) / 8, 256>>>(c.x, n32x, d.q1, d.q2, d.d1, d.d2, 1);
        if (c.nt == 8) moe_dp4a_k<true, 8, false, true><<<dim3(c.ff / 64, c.mt), 256>>>(c.g, c.u, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, c.act, c.ff, c.dim);
        else moe_dp4a_k<true, 16, false, true><<<dim3(c.ff / 64, c.mt), 256>>>(c.g, c.u, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, c.act, c.ff, c.dim);
    };
    auto kd = [&] {
        quant2_k<<<(n32a + 7) / 8, 256>>>(c.act, n32a, d.q1, d.q2, d.d1, d.d2, 1);
        if (c.nt == 8) moe_dp4a_k<false, 8, false, true><<<dim3(c.dim / 128, c.mt), 256>>>(c.dn, nullptr, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, c.yp, c.dim, c.ff);
        else moe_dp4a_k<false, 16, false, true><<<dim3(c.dim / 128, c.mt), 256>>>(c.dn, nullptr, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, c.yp, c.dim, c.ff);
    };
    kg();
    c.ref_act = down(c.act, (size_t) c.t * 8 * c.ff);
    kd();
    c.ref_yp = down(c.yp, (size_t) c.t * 8 * c.dim);
    // kernel-only timings (the quantisation of the operands is not part of the kernel)
    quant2_k<<<(n32x + 7) / 8, 256>>>(c.x, n32x, d.q1, d.q2, d.d1, d.d2, 1);
    c.t_g = tm.ms([&] {
        if (c.nt == 8) moe_dp4a_k<true, 8, false, true><<<dim3(c.ff / 64, c.mt), 256>>>(c.g, c.u, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, c.act, c.ff, c.dim);
        else moe_dp4a_k<true, 16, false, true><<<dim3(c.ff / 64, c.mt), 256>>>(c.g, c.u, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, c.act, c.ff, c.dim);
    });
    quant2_k<<<(n32a + 7) / 8, 256>>>(c.act, n32a, d.q1, d.q2, d.d1, d.d2, 1);
    c.t_d = tm.ms([&] {
        if (c.nt == 8) moe_dp4a_k<false, 8, false, true><<<dim3(c.dim / 128, c.mt), 256>>>(c.dn, nullptr, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, c.yp, c.dim, c.ff);
        else moe_dp4a_k<false, 16, false, true><<<dim3(c.dim / 128, c.mt), 256>>>(c.dn, nullptr, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, c.yp, c.dim, c.ff);
    });
    printf("    prod (NT %d): gate_up %.3f ms  down %.3f ms\n", c.nt, c.t_g, c.t_d);
}
// a candidate launch `f(c, gate)` (operands already quantised in g_dp[0] for that stage); bitwise check + timing
template <typename TM> static void moe_r_cand(MoeCtx& c, TM& tm, const char* name, Launch f) {
    DpScratch& d = g_dp[0];
    const int n32x = c.t * c.dim / 32, n32a = c.t * 8 * c.ff / 32;
    // gate_up
    cudaMemcpy(c.act, c.ref_act.data(), c.ref_act.size() * 4, cudaMemcpyHostToDevice);  // restore act for the down quantiser
    quant2_k<<<(n32x + 7) / 8, 256>>>(c.x, n32x, d.q1, d.q2, d.d1, d.d2, 1);
    cudaMemset(c.act, 0xff, c.ref_act.size() * 4);
    f(c, true);
    size_t nb1;
    const double e1 = maxrel(down(c.act, c.ref_act.size()), c.ref_act, &nb1);
    const float tg = tm.ms([&] { f(c, true); });
    // down, from the reference activations
    cudaMemcpy(c.act, c.ref_act.data(), c.ref_act.size() * 4, cudaMemcpyHostToDevice);
    quant2_k<<<(n32a + 7) / 8, 256>>>(c.act, n32a, d.q1, d.q2, d.d1, d.d2, 1);
    cudaMemset(c.yp, 0xff, c.ref_yp.size() * 4);
    f(c, false);
    size_t nb2;
    const double e2 = maxrel(down(c.yp, c.ref_yp.size()), c.ref_yp, &nb2);
    const float td = tm.ms([&] { f(c, false); });
    cudaError_t err = cudaGetLastError();
    printf("    %-34s gate_up %.3f ms (%+5.1f%%, %s)  down %.3f ms (%+5.1f%%, %s)%s\n", name, tg, 100 * (tg / c.t_g - 1),
           nb1 ? "DIFFERS" : "bitwise", td, 100 * (td / c.t_d - 1), nb2 ? "DIFFERS" : "bitwise", err ? cudaGetErrorString(err) : "");
    if (nb1 || nb2) printf("      differing: gate_up %zu (rel %.2g), down %zu (rel %.2g)\n", nb1, e1, nb2, e2);
}

template <int XL, int ABL = 0> static void launch_xl(const MoeCtx& c, bool gate) {
    DpScratch& d = g_dp[0];
    if (gate) {
        if (c.nt == 8) moe_xl_k<true, 8, XL, ABL><<<dim3(c.ff / 64, c.mt), 256>>>(c.g, c.u, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d2, c.act, c.ff, c.dim);
        else moe_xl_k<true, 16, XL, ABL><<<dim3(c.ff / 64, c.mt), 256>>>(c.g, c.u, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d2, c.act, c.ff, c.dim);
    } else {
        if (c.nt == 8) moe_xl_k<false, 8, XL, ABL><<<dim3(c.dim / 128, c.mt), 256>>>(c.dn, nullptr, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d2, c.yp, c.dim, c.ff);
        else moe_xl_k<false, 16, XL, ABL><<<dim3(c.dim / 128, c.mt), 256>>>(c.dn, nullptr, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d2, c.yp, c.dim, c.ff);
    }
}


// ---- R3 (BC): broadcast lane mapping. A warp is 32 rows with the same k-slice q (production: 8 rows x 4 q), so
// every activation LDS.128 is a single-address broadcast (2.4 vs 4.8 SM cycles, hwpeak2). Each thread computes the
// same partial sums as production's (slot, q) thread; the four q partials live in four warps and are combined
// through shared memory in production's shuffle order ((q0 + q1) + (q2 + q3)), so the output is bitwise production's.
template <bool GATE, int NT>
__global__ void __launch_bounds__(256) moe_bc_k(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const int* __restrict__ offs,
                                                const int* __restrict__ perm, const int2* __restrict__ tiles, const int* __restrict__ ntiles,
                                                const int8_t* __restrict__ xq1, const int8_t* __restrict__ xq2, const float* __restrict__ xd2,
                                                float* __restrict__ out, int m, int k) {
    constexpr int NW = 2;
    if ((int) blockIdx.y >= *ntiles) return;
    const int2 tl = tiles[blockIdx.y];
    const int e = tl.x, base = tl.y, n = min(NT, offs[e + 1] - base);
    __shared__ __align__(16) int x1s[NT][64], x2s[NT][64];
    __shared__ __align__(16) float d2s[NT][8];
    __shared__ int xr[NT], pr[NT];
    __shared__ float red[2][NW][NT][64];  // q-partials of warps q = 1 and q = 3, then q = 2's (q2 + q3)
    const int tid = threadIdx.x, lane = tid & 31, wq = tid >> 5;
    const int q = wq & 3, slot = (wq >> 2) * 32 + lane, h = q >> 1, l0 = (q & 1) * 16;
    if (tid < NT) {
        const int p = tid < n ? perm[base + tid] : -1;
        pr[tid] = p;
        xr[tid] = p < 0 ? -1 : (GATE ? p >> 3 : p);
    }
    const int nb = k / QKK;
    const int row0 = blockIdx.x * (GATE ? 64 : 128) + slot;
    const uint8_t* wb[NW];
    size_t gw[NW];
    bool ok[NW];
    if constexpr (GATE) {
        wb[0] = w1, wb[1] = w2;
        gw[0] = gw[1] = ((size_t) e * m + row0) * nb;
        ok[0] = ok[1] = row0 < m;
    } else {
        wb[0] = wb[1] = w1;
        gw[0] = ((size_t) e * m + row0) * nb;
        gw[1] = ((size_t) e * m + row0 + 64) * nb;
        ok[0] = row0 < m;
        ok[1] = row0 + 64 < m;
    }
    float acc[NW][NT];
#pragma unroll
    for (int a = 0; a < NW; ++a)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[a][j] = 0.f;
    for (int kb = 0; kb < nb; ++kb) {
        __syncthreads();
        for (int i = tid; i < NT * 64; i += 256) {
            const int j = i >> 6, w = i & 63, r = xr[j];
            int v1 = 0, v2 = 0;
            if (r >= 0) {
                v1 = __ldg((const int*) (xq1 + (size_t) r * k + kb * QKK) + w);
                v2 = __ldg((const int*) (xq2 + (size_t) r * k + kb * QKK) + w);
            }
            x1s[j][w] = v1;
            x2s[j][w] = v2;
        }
        if (tid < NT * 8) {
            const int j = tid >> 3, b = tid & 7, r = xr[j];
            d2s[j][b] = r >= 0 ? xd2[(size_t) r * (k / 32) + kb * 8 + b] : 0.f;
        }
        int W[NW][4][4];
        float ws[NW][4];
#pragma unroll
        for (int a = 0; a < NW; ++a) {
            if (!ok[a]) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    ws[a][r] = 0.f;
#pragma unroll
                    for (int c = 0; c < 4; ++c) W[a][r][c] = 0;
                }
                continue;
            }
            const uint8_t* blk = q6s_blk(wb[a], gw[a] + kb);
            const float d = q6s_d(wb[a], gw[a] + kb);
#pragma unroll
            for (int r = 0; r < 4; ++r) ws[a][r] = d * (float) (int8_t) __ldg(blk + 192 + 8 * h + (l0 >> 4) + 2 * r);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t A = ld32u(blk + 64 * h + l0 + 4 * c), B = ld32u(blk + 64 * h + 32 + l0 + 4 * c);
                const uint32_t H = ld32u(blk + 128 + 32 * h + l0 + 4 * c);
                W[a][0][c] = (int) __vsub4((A & 0x0F0F0F0Fu) | ((H << 4) & 0x30303030u), 0x20202020u);
                W[a][1][c] = (int) __vsub4((B & 0x0F0F0F0Fu) | ((H << 2) & 0x30303030u), 0x20202020u);
                W[a][2][c] = (int) __vsub4(((A >> 4) & 0x0F0F0F0Fu) | (H & 0x30303030u), 0x20202020u);
                W[a][3][c] = (int) __vsub4(((B >> 4) & 0x0F0F0F0Fu) | ((H >> 2) & 0x30303030u), 0x20202020u);
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (j >= n) break;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int xo = 32 * h + 8 * r + (l0 >> 2);  // warp-uniform: broadcast
                const int4 x1 = *(const int4*) &x1s[j][xo], x2 = *(const int4*) &x2s[j][xo];
                const float s2 = d2s[j][4 * h + r];
#pragma unroll
                for (int a = 0; a < NW; ++a) {
                    const int i1 = __dp4a(W[a][r][3], x1.w, __dp4a(W[a][r][2], x1.z, __dp4a(W[a][r][1], x1.y, __dp4a(W[a][r][0], x1.x, 0))));
                    const int ii = __dp4a(W[a][r][3], x2.w, __dp4a(W[a][r][2], x2.z, __dp4a(W[a][r][1], x2.y, __dp4a(W[a][r][0], x2.x, i1 << 8))));
                    acc[a][j] = fmaf(ws[a][r] * s2, (float) ii, acc[a][j]);
                }
            }
        }
    }
    // production order: lane q0 gets (a0 + a1) + (a2 + a3) from the xor-1 then xor-2 shuffles
    if (q & 1) {
#pragma unroll
        for (int a = 0; a < NW; ++a)
#pragma unroll
            for (int j = 0; j < NT; ++j) red[q >> 1][a][j][slot] = acc[a][j];
    }
    __syncthreads();
    if (!(q & 1)) {
#pragma unroll
        for (int a = 0; a < NW; ++a)
#pragma unroll
            for (int j = 0; j < NT; ++j) acc[a][j] += red[q >> 1][a][j][slot];
    }
    __syncthreads();
    if (q == 2) {
#pragma unroll
        for (int a = 0; a < NW; ++a)
#pragma unroll
            for (int j = 0; j < NT; ++j) red[0][a][j][slot] = acc[a][j];
    }
    __syncthreads();
    if (q == 0) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (j >= n) break;
            float v[NW];
#pragma unroll
            for (int a = 0; a < NW; ++a) v[a] = acc[a][j] + red[0][a][j][slot];
            if constexpr (GATE) {
                if (ok[0]) out[(size_t) pr[j] * m + row0] = silu(v[0]) * v[1];
            } else {
                if (ok[0]) out[(size_t) pr[j] * m + row0] = v[0];
                if (ok[1]) out[(size_t) pr[j] * m + row0 + 64] = v[1];
            }
        }
    }
}
static void launch_bc(const MoeCtx& c, bool gate) {
    DpScratch& d = g_dp[0];
    if (gate) {
        if (c.nt == 8) moe_bc_k<true, 8><<<dim3(c.ff / 64, c.mt), 256>>>(c.g, c.u, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d2, c.act, c.ff, c.dim);
        else moe_bc_k<true, 16><<<dim3(c.ff / 64, c.mt), 256>>>(c.g, c.u, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d2, c.act, c.ff, c.dim);
    } else {
        if (c.nt == 8) moe_bc_k<false, 8><<<dim3(c.dim / 128, c.mt), 256>>>(c.dn, nullptr, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d2, c.yp, c.dim, c.ff);
        else moe_bc_k<false, 16><<<dim3(c.dim / 128, c.mt), 256>>>(c.dn, nullptr, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d2, c.yp, c.dim, c.ff);
    }
}


// ---- R4 (PF): register prefetch. The weight words of K block kb + 1 (and with PX the activation words too) are
// loaded while block kb is computed; XL1 tile, V1 vector weight loads, V2 shifted decode when DEC2. Bitwise.
template <bool GATE, int NT, int MINB, bool PX, bool DEC2, bool PW = true>
__global__ void __launch_bounds__(256, MINB) moe_pf_k(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const int* __restrict__ offs,
                                                      const int* __restrict__ perm, const int2* __restrict__ tiles, const int* __restrict__ ntiles,
                                                      const int8_t* __restrict__ xq1, const int8_t* __restrict__ xq2, const float* __restrict__ xd2,
                                                      float* __restrict__ out, int m, int k) {
    using L = XLay<1>;
    constexpr int NW = 2, XS = L::XS, NI = NT * 64 / 256;
    if ((int) blockIdx.y >= *ntiles) return;
    const int2 tl = tiles[blockIdx.y];
    const int e = tl.x, base = tl.y, n = min(NT, offs[e + 1] - base);
    __shared__ __align__(16) int x1s[NT][XS], x2s[NT][XS];
    __shared__ __align__(16) float d2s[NT][8];
    __shared__ int xr[NT], pr[NT];
    const int tid = threadIdx.x, slot = tid >> 2, q = tid & 3, h = q >> 1, l0 = (q & 1) * 16;
    if (tid < NT) {
        const int p = tid < n ? perm[base + tid] : -1;
        pr[tid] = p;
        xr[tid] = p < 0 ? -1 : (GATE ? p >> 3 : p);
    }
    const int nb = k / QKK;
    const int row0 = blockIdx.x * (GATE ? 64 : 128) + slot;
    const uint8_t* wb[NW];
    size_t gw[NW];
    bool ok[NW];
    if constexpr (GATE) {
        wb[0] = w1, wb[1] = w2;
        gw[0] = gw[1] = ((size_t) e * m + row0) * nb;
        ok[0] = ok[1] = row0 < m;
    } else {
        wb[0] = wb[1] = w1;
        gw[0] = ((size_t) e * m + row0) * nb;
        gw[1] = ((size_t) e * m + row0 + 64) * nb;
        ok[0] = row0 < m;
        ok[1] = row0 + 64 < m;
    }
    int4 RA[NW], RB[NW], RH[NW];
    uint2 RS[NW];
    unsigned short RD[NW];
    auto fetchw = [&](int kb) {
#pragma unroll
        for (int a = 0; a < NW; ++a) {
            if (!ok[a]) continue;
            const uint8_t* blk = q6s_blk(wb[a], gw[a] + kb);
            RA[a] = __ldg((const int4*) (blk + 64 * h + l0));
            RB[a] = __ldg((const int4*) (blk + 64 * h + 32 + l0));
            RH[a] = __ldg((const int4*) (blk + 128 + 32 * h + l0));
            RS[a] = __ldg((const uint2*) (blk + 192 + 8 * h));
            RD[a] = __ldg((const unsigned short*) (wb[a] + ((gw[a] + kb) >> 3) * GB8 + 1664) + ((gw[a] + kb) & 7));
        }
    };
    int PV1[PX ? NI : 1], PV2[PX ? NI : 1];
    float PD = 0.f;
    __syncthreads();  // xr
    auto fetchx = [&](int kb) {
#pragma unroll
        for (int u = 0; u < NI; ++u) {
            const int i = tid + 256 * u, j = i >> 6, w = i & 63, r = xr[j];
            PV1[u] = r >= 0 ? __ldg((const int*) (xq1 + (size_t) r * k + kb * QKK) + w) : 0;
            PV2[u] = r >= 0 ? __ldg((const int*) (xq2 + (size_t) r * k + kb * QKK) + w) : 0;
        }
        if (tid < NT * 8) {
            const int j = tid >> 3, b = tid & 7, r = xr[j];
            PD = r >= 0 ? xd2[(size_t) r * (k / 32) + kb * 8 + b] : 0.f;
        }
    };
#pragma unroll
    for (int a = 0; a < NW; ++a) RA[a] = RB[a] = RH[a] = make_int4(0, 0, 0, 0), RS[a] = make_uint2(0, 0), RD[a] = 0;
    if constexpr (PW) fetchw(0);
    if constexpr (PX) fetchx(0);
    float acc[NW][NT];
#pragma unroll
    for (int a = 0; a < NW; ++a)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[a][j] = 0.f;
    for (int kb = 0; kb < nb; ++kb) {
        __syncthreads();
        if constexpr (PX) {
#pragma unroll
            for (int u = 0; u < NI; ++u) {
                const int i = tid + 256 * u, j = i >> 6, w = i & 63;
                x1s[j][L::st(w)] = PV1[u];
                x2s[j][L::st(w)] = PV2[u];
            }
            if (tid < NT * 8) d2s[tid >> 3][tid & 7] = PD;
        } else {
            for (int i = tid; i < NT * 64; i += 256) {
                const int j = i >> 6, w = i & 63, r = xr[j];
                int v1 = 0, v2 = 0;
                if (r >= 0) {
                    v1 = __ldg((const int*) (xq1 + (size_t) r * k + kb * QKK) + w);
                    v2 = __ldg((const int*) (xq2 + (size_t) r * k + kb * QKK) + w);
                }
                x1s[j][L::st(w)] = v1;
                x2s[j][L::st(w)] = v2;
            }
            if (tid < NT * 8) {
                const int j = tid >> 3, b = tid & 7, r = xr[j];
                d2s[j][b] = r >= 0 ? xd2[(size_t) r * (k / 32) + kb * 8 + b] : 0.f;
            }
        }
        int W[NW][4][4];
        float ws[NW][4];
        if constexpr (!PW) fetchw(kb);
#pragma unroll
        for (int a = 0; a < NW; ++a) {
            const float d = __half2float(__ushort_as_half(RD[a]));
            const int lq = l0 >> 4;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t sw = r < 2 ? RS[a].x : RS[a].y;
                ws[a][r] = d * (float) (int8_t) (sw >> (8 * (lq + 2 * (r & 1))));
                if (DEC2) ws[a][r] *= 0.25f;
            }
            const uint32_t Av[4] = {(uint32_t) RA[a].x, (uint32_t) RA[a].y, (uint32_t) RA[a].z, (uint32_t) RA[a].w};
            const uint32_t Bv[4] = {(uint32_t) RB[a].x, (uint32_t) RB[a].y, (uint32_t) RB[a].z, (uint32_t) RB[a].w};
            const uint32_t Hv[4] = {(uint32_t) RH[a].x, (uint32_t) RH[a].y, (uint32_t) RH[a].z, (uint32_t) RH[a].w};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t A = Av[c], B = Bv[c], H = Hv[c];
                if (DEC2) {
                    W[a][0][c] = (int) ((((A & 0x0F0F0F0Fu) | ((H << 4) & 0x30303030u)) ^ 0x20202020u) << 2);
                    W[a][1][c] = (int) ((((B & 0x0F0F0F0Fu) | ((H << 2) & 0x30303030u)) ^ 0x20202020u) << 2);
                    W[a][2][c] = (int) (((((A >> 4) & 0x0F0F0F0Fu) | (H & 0x30303030u)) ^ 0x20202020u) << 2);
                    W[a][3][c] = (int) (((((B >> 4) & 0x0F0F0F0Fu) | ((H >> 2) & 0x30303030u)) ^ 0x20202020u) << 2);
                } else {
                    W[a][0][c] = (int) __vsub4((A & 0x0F0F0F0Fu) | ((H << 4) & 0x30303030u), 0x20202020u);
                    W[a][1][c] = (int) __vsub4((B & 0x0F0F0F0Fu) | ((H << 2) & 0x30303030u), 0x20202020u);
                    W[a][2][c] = (int) __vsub4(((A >> 4) & 0x0F0F0F0Fu) | (H & 0x30303030u), 0x20202020u);
                    W[a][3][c] = (int) __vsub4(((B >> 4) & 0x0F0F0F0Fu) | ((H >> 2) & 0x30303030u), 0x20202020u);
                }
            }
        }
        if (kb + 1 < nb) {
            if constexpr (PW) fetchw(kb + 1);
            if constexpr (PX) fetchx(kb + 1);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (j >= n) break;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int xo = L::ld(h, r, l0);
                const int4 x1 = *(const int4*) &x1s[j][xo], x2 = *(const int4*) &x2s[j][xo];
                const float s2 = d2s[j][4 * h + r];
#pragma unroll
                for (int a = 0; a < NW; ++a) {
                    const int i1 = __dp4a(W[a][r][3], x1.w, __dp4a(W[a][r][2], x1.z, __dp4a(W[a][r][1], x1.y, __dp4a(W[a][r][0], x1.x, 0))));
                    const int ii = __dp4a(W[a][r][3], x2.w, __dp4a(W[a][r][2], x2.z, __dp4a(W[a][r][1], x2.y, __dp4a(W[a][r][0], x2.x, i1 << 8))));
                    acc[a][j] = fmaf(ws[a][r] * s2, (float) ii, acc[a][j]);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        float v[NW];
#pragma unroll
        for (int a = 0; a < NW; ++a) {
            v[a] = acc[a][j];
            v[a] += __shfl_xor_sync(0xffffffffu, v[a], 1);
            v[a] += __shfl_xor_sync(0xffffffffu, v[a], 2);
        }
        if (q == 0 && j < n) {
            if constexpr (GATE) {
                if (ok[0]) out[(size_t) pr[j] * m + row0] = silu(v[0]) * v[1];
            } else {
                if (ok[0]) out[(size_t) pr[j] * m + row0] = v[0];
                if (ok[1]) out[(size_t) pr[j] * m + row0 + 64] = v[1];
            }
        }
    }
}
// Q6R-4b: CTA size sweep of the pipelined kernel (128 / 256 / 512 threads; 128-register cap each)
static int2* g_rt2 = nullptr;
static int* g_rn2 = nullptr;
template <bool GATE, int NT, int TPB, bool PX = true, bool DEC2 = true, bool PW = true>
__global__ void __launch_bounds__(TPB, 512 / TPB) moe_pft_k(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const int* __restrict__ offs,
                                                      const int* __restrict__ perm, const int2* __restrict__ tiles, const int* __restrict__ ntiles,
                                                      const int8_t* __restrict__ xq1, const int8_t* __restrict__ xq2, const float* __restrict__ xd2,
                                                      float* __restrict__ out, int m, int k) {
    using L = XLay<1>;
    constexpr int NW = 2, XS = L::XS, NI = NT * 64 / TPB, CR = TPB / 4;  // CR: weight rows (slots) per CTA
    if ((int) blockIdx.y >= *ntiles) return;
    const int2 tl = tiles[blockIdx.y];
    const int e = tl.x, base = tl.y, n = min(NT, offs[e + 1] - base);
    __shared__ __align__(16) int x1s[NT][XS], x2s[NT][XS];
    __shared__ __align__(16) float d2s[NT][8];
    __shared__ int xr[NT], pr[NT];
    const int tid = threadIdx.x, slot = tid >> 2, q = tid & 3, h = q >> 1, l0 = (q & 1) * 16;
    if (tid < NT) {
        const int p = tid < n ? perm[base + tid] : -1;
        pr[tid] = p;
        xr[tid] = p < 0 ? -1 : (GATE ? p >> 3 : p);
    }
    const int nb = k / QKK;
    const int row0 = blockIdx.x * (GATE ? CR : 2 * CR) + slot;
    const uint8_t* wb[NW];
    size_t gw[NW];
    bool ok[NW];
    if constexpr (GATE) {
        wb[0] = w1, wb[1] = w2;
        gw[0] = gw[1] = ((size_t) e * m + row0) * nb;
        ok[0] = ok[1] = row0 < m;
    } else {
        wb[0] = wb[1] = w1;
        gw[0] = ((size_t) e * m + row0) * nb;
        gw[1] = ((size_t) e * m + row0 + CR) * nb;
        ok[0] = row0 < m;
        ok[1] = row0 + CR < m;
    }
    int4 RA[NW], RB[NW], RH[NW];
    uint2 RS[NW];
    unsigned short RD[NW];
    auto fetchw = [&](int kb) {
#pragma unroll
        for (int a = 0; a < NW; ++a) {
            if (!ok[a]) continue;
            const uint8_t* blk = q6s_blk(wb[a], gw[a] + kb);
            RA[a] = __ldg((const int4*) (blk + 64 * h + l0));
            RB[a] = __ldg((const int4*) (blk + 64 * h + 32 + l0));
            RH[a] = __ldg((const int4*) (blk + 128 + 32 * h + l0));
            RS[a] = __ldg((const uint2*) (blk + 192 + 8 * h));
            RD[a] = __ldg((const unsigned short*) (wb[a] + ((gw[a] + kb) >> 3) * GB8 + 1664) + ((gw[a] + kb) & 7));
        }
    };
    int PV1[PX ? NI : 1], PV2[PX ? NI : 1];
    float PD = 0.f;
    __syncthreads();  // xr
    auto fetchx = [&](int kb) {
#pragma unroll
        for (int u = 0; u < NI; ++u) {
            const int i = tid + TPB * u, j = i >> 6, w = i & 63, r = xr[j];
            PV1[u] = r >= 0 ? __ldg((const int*) (xq1 + (size_t) r * k + kb * QKK) + w) : 0;
            PV2[u] = r >= 0 ? __ldg((const int*) (xq2 + (size_t) r * k + kb * QKK) + w) : 0;
        }
        if (tid < NT * 8) {
            const int j = tid >> 3, b = tid & 7, r = xr[j];
            PD = r >= 0 ? xd2[(size_t) r * (k / 32) + kb * 8 + b] : 0.f;
        }
    };
#pragma unroll
    for (int a = 0; a < NW; ++a) RA[a] = RB[a] = RH[a] = make_int4(0, 0, 0, 0), RS[a] = make_uint2(0, 0), RD[a] = 0;
    if constexpr (PW) fetchw(0);
    if constexpr (PX) fetchx(0);
    float acc[NW][NT];
#pragma unroll
    for (int a = 0; a < NW; ++a)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[a][j] = 0.f;
    for (int kb = 0; kb < nb; ++kb) {
        __syncthreads();
        if constexpr (PX) {
#pragma unroll
            for (int u = 0; u < NI; ++u) {
                const int i = tid + TPB * u, j = i >> 6, w = i & 63;
                x1s[j][L::st(w)] = PV1[u];
                x2s[j][L::st(w)] = PV2[u];
            }
            if (tid < NT * 8) d2s[tid >> 3][tid & 7] = PD;
        } else {
            for (int i = tid; i < NT * 64; i += TPB) {
                const int j = i >> 6, w = i & 63, r = xr[j];
                int v1 = 0, v2 = 0;
                if (r >= 0) {
                    v1 = __ldg((const int*) (xq1 + (size_t) r * k + kb * QKK) + w);
                    v2 = __ldg((const int*) (xq2 + (size_t) r * k + kb * QKK) + w);
                }
                x1s[j][L::st(w)] = v1;
                x2s[j][L::st(w)] = v2;
            }
            if (tid < NT * 8) {
                const int j = tid >> 3, b = tid & 7, r = xr[j];
                d2s[j][b] = r >= 0 ? xd2[(size_t) r * (k / 32) + kb * 8 + b] : 0.f;
            }
        }
        int W[NW][4][4];
        float ws[NW][4];
        if constexpr (!PW) fetchw(kb);
#pragma unroll
        for (int a = 0; a < NW; ++a) {
            const float d = __half2float(__ushort_as_half(RD[a]));
            const int lq = l0 >> 4;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t sw = r < 2 ? RS[a].x : RS[a].y;
                ws[a][r] = d * (float) (int8_t) (sw >> (8 * (lq + 2 * (r & 1))));
                if (DEC2) ws[a][r] *= 0.25f;
            }
            const uint32_t Av[4] = {(uint32_t) RA[a].x, (uint32_t) RA[a].y, (uint32_t) RA[a].z, (uint32_t) RA[a].w};
            const uint32_t Bv[4] = {(uint32_t) RB[a].x, (uint32_t) RB[a].y, (uint32_t) RB[a].z, (uint32_t) RB[a].w};
            const uint32_t Hv[4] = {(uint32_t) RH[a].x, (uint32_t) RH[a].y, (uint32_t) RH[a].z, (uint32_t) RH[a].w};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t A = Av[c], B = Bv[c], H = Hv[c];
                if (DEC2) {
                    W[a][0][c] = (int) ((((A & 0x0F0F0F0Fu) | ((H << 4) & 0x30303030u)) ^ 0x20202020u) << 2);
                    W[a][1][c] = (int) ((((B & 0x0F0F0F0Fu) | ((H << 2) & 0x30303030u)) ^ 0x20202020u) << 2);
                    W[a][2][c] = (int) (((((A >> 4) & 0x0F0F0F0Fu) | (H & 0x30303030u)) ^ 0x20202020u) << 2);
                    W[a][3][c] = (int) (((((B >> 4) & 0x0F0F0F0Fu) | ((H >> 2) & 0x30303030u)) ^ 0x20202020u) << 2);
                } else {
                    W[a][0][c] = (int) __vsub4((A & 0x0F0F0F0Fu) | ((H << 4) & 0x30303030u), 0x20202020u);
                    W[a][1][c] = (int) __vsub4((B & 0x0F0F0F0Fu) | ((H << 2) & 0x30303030u), 0x20202020u);
                    W[a][2][c] = (int) __vsub4(((A >> 4) & 0x0F0F0F0Fu) | (H & 0x30303030u), 0x20202020u);
                    W[a][3][c] = (int) __vsub4(((B >> 4) & 0x0F0F0F0Fu) | ((H >> 2) & 0x30303030u), 0x20202020u);
                }
            }
        }
        if (kb + 1 < nb) {
            if constexpr (PW) fetchw(kb + 1);
            if constexpr (PX) fetchx(kb + 1);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (j >= n) break;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int xo = L::ld(h, r, l0);
                const int4 x1 = *(const int4*) &x1s[j][xo], x2 = *(const int4*) &x2s[j][xo];
                const float s2 = d2s[j][4 * h + r];
#pragma unroll
                for (int a = 0; a < NW; ++a) {
                    const int i1 = __dp4a(W[a][r][3], x1.w, __dp4a(W[a][r][2], x1.z, __dp4a(W[a][r][1], x1.y, __dp4a(W[a][r][0], x1.x, 0))));
                    const int ii = __dp4a(W[a][r][3], x2.w, __dp4a(W[a][r][2], x2.z, __dp4a(W[a][r][1], x2.y, __dp4a(W[a][r][0], x2.x, i1 << 8))));
                    acc[a][j] = fmaf(ws[a][r] * s2, (float) ii, acc[a][j]);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        float v[NW];
#pragma unroll
        for (int a = 0; a < NW; ++a) {
            v[a] = acc[a][j];
            v[a] += __shfl_xor_sync(0xffffffffu, v[a], 1);
            v[a] += __shfl_xor_sync(0xffffffffu, v[a], 2);
        }
        if (q == 0 && j < n) {
            if constexpr (GATE) {
                if (ok[0]) out[(size_t) pr[j] * m + row0] = silu(v[0]) * v[1];
            } else {
                if (ok[0]) out[(size_t) pr[j] * m + row0] = v[0];
                if (ok[1]) out[(size_t) pr[j] * m + row0 + CR] = v[1];
            }
        }
    }
}
template <int TPB> static void launch_pft(const MoeCtx& c, bool gate) {
    DpScratch& d = g_dp[0];
    const size_t mt = (size_t) c.t + 256;  // tiles of 8
    moe_tiles_k<<<1, 256>>>(c.offs, 8, g_rt2, g_rn2);
    if (gate) moe_pft_k<true, 8, TPB><<<dim3(c.ff / (TPB / 4), mt), TPB>>>(c.g, c.u, c.offs, c.perm, g_rt2, g_rn2, d.q1, d.q2, d.d2, c.act, c.ff, c.dim);
    else moe_pft_k<false, 8, TPB><<<dim3(c.dim / (TPB / 2), mt), TPB>>>(c.dn, nullptr, c.offs, c.perm, g_rt2, g_rn2, d.q1, d.q2, d.d2, c.yp, c.dim, c.ff);
}
// forced tile size: own tile list (the harness's g_dp tiles follow the production NT)
static int2* g_rt = nullptr;
static int* g_rn = nullptr;
template <int NT, bool PX, bool PW> static void launch_pfn(const MoeCtx& c, bool gate) {
    DpScratch& d = g_dp[0];
    const size_t mt = (size_t) c.t * 8 / NT + 256;
    static size_t cap = 0;
    if (mt > cap) {
        cudaFree(g_rt), cudaFree(g_rn);
        cudaMalloc(&g_rt, mt * sizeof(int2)), cudaMalloc(&g_rn, sizeof(int));
        cap = mt;
    }
    moe_tiles_k<<<1, 256>>>(c.offs, NT, g_rt, g_rn);
    if (gate) moe_pf_k<true, NT, 2, PX, true, PW><<<dim3(c.ff / 64, mt), 256>>>(c.g, c.u, c.offs, c.perm, g_rt, g_rn, d.q1, d.q2, d.d2, c.act, c.ff, c.dim);
    else moe_pf_k<false, NT, 2, PX, true, PW><<<dim3(c.dim / 128, mt), 256>>>(c.dn, nullptr, c.offs, c.perm, g_rt, g_rn, d.q1, d.q2, d.d2, c.yp, c.dim, c.ff);
}
template <int MINB, bool PX, bool DEC2> static void launch_pf(const MoeCtx& c, bool gate) {
    DpScratch& d = g_dp[0];
    if (gate) {
        if (c.nt == 8) moe_pf_k<true, 8, MINB, PX, DEC2><<<dim3(c.ff / 64, c.mt), 256>>>(c.g, c.u, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d2, c.act, c.ff, c.dim);
        else moe_pf_k<true, 16, MINB, PX, DEC2><<<dim3(c.ff / 64, c.mt), 256>>>(c.g, c.u, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d2, c.act, c.ff, c.dim);
    } else {
        if (c.nt == 8) moe_pf_k<false, 8, MINB, PX, DEC2><<<dim3(c.dim / 128, c.mt), 256>>>(c.dn, nullptr, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d2, c.yp, c.dim, c.ff);
        else moe_pf_k<false, 16, MINB, PX, DEC2><<<dim3(c.dim / 128, c.mt), 256>>>(c.dn, nullptr, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d2, c.yp, c.dim, c.ff);
    }
}


// ---- R5 (EM): expert-major down projection (K = one Q6_K block per row: ff <= 256 per card). One CTA per (128-row
// block, expert) loads its weights once (V1 loads, V2 decode) and loops over all the expert's pairs in chunks of NT,
// with the next chunk's activations prefetched into registers when PX. Per (row, pair) the same float sequence.
template <int NT, bool PX>
__global__ void __launch_bounds__(256, 2) moe_em_down_k(const uint8_t* __restrict__ w1, const int* __restrict__ offs, const int* __restrict__ perm,
                                                        const int8_t* __restrict__ xq1, const int8_t* __restrict__ xq2, const float* __restrict__ xd2,
                                                        float* __restrict__ out, int m, int k, const int2* __restrict__ st = nullptr,
                                                        const int* __restrict__ nst = nullptr, int S = 0) {
    using L = XLay<1>;
    constexpr int NW = 2, XS = L::XS, NI = NT * 64 / 256;
    int e = blockIdx.y, p0, p1;
    if (st) {  // super-tiles: at most S pairs of one expert per CTA
        if ((int) blockIdx.y >= *nst) return;
        const int2 tl = st[blockIdx.y];
        e = tl.x, p0 = tl.y, p1 = min(tl.y + S, offs[e + 1]);
    } else {
        p0 = offs[e], p1 = offs[e + 1];
    }
    if (p0 >= p1) return;
    __shared__ __align__(16) int x1s[NT][XS], x2s[NT][XS];
    __shared__ __align__(16) float d2s[NT][8];
    __shared__ int pr[2][NT];
    const int tid = threadIdx.x, slot = tid >> 2, q = tid & 3, h = q >> 1, l0 = (q & 1) * 16;
    const int row0 = blockIdx.x * 128 + slot;
    bool ok[NW] = {row0 < m, row0 + 64 < m};
    int W[NW][4][4];
    float ws[NW][4];
#pragma unroll
    for (int a = 0; a < NW; ++a) {
        const size_t gi = (size_t) e * m + row0 + 64 * a;  // nb == 1
        int4 A4 = make_int4(0, 0, 0, 0), B4 = A4, H4 = A4;
        uint2 S8 = make_uint2(0, 0);
        float d = 0.f;
        if (ok[a]) {
            const uint8_t* blk = q6s_blk(w1, gi);
            A4 = __ldg((const int4*) (blk + 64 * h + l0));
            B4 = __ldg((const int4*) (blk + 64 * h + 32 + l0));
            H4 = __ldg((const int4*) (blk + 128 + 32 * h + l0));
            S8 = __ldg((const uint2*) (blk + 192 + 8 * h));
            d = q6s_d(w1, gi);
        }
        const int lq = l0 >> 4;
#pragma unroll
        for (int r = 0; r < 4; ++r) ws[a][r] = d * (float) (int8_t) ((r < 2 ? S8.x : S8.y) >> (8 * (lq + 2 * (r & 1)))) * 0.25f;
        const uint32_t Av[4] = {(uint32_t) A4.x, (uint32_t) A4.y, (uint32_t) A4.z, (uint32_t) A4.w};
        const uint32_t Bv[4] = {(uint32_t) B4.x, (uint32_t) B4.y, (uint32_t) B4.z, (uint32_t) B4.w};
        const uint32_t Hv[4] = {(uint32_t) H4.x, (uint32_t) H4.y, (uint32_t) H4.z, (uint32_t) H4.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t A = Av[c], B = Bv[c], H = Hv[c];
            W[a][0][c] = (int) ((((A & 0x0F0F0F0Fu) | ((H << 4) & 0x30303030u)) ^ 0x20202020u) << 2);
            W[a][1][c] = (int) ((((B & 0x0F0F0F0Fu) | ((H << 2) & 0x30303030u)) ^ 0x20202020u) << 2);
            W[a][2][c] = (int) (((((A >> 4) & 0x0F0F0F0Fu) | (H & 0x30303030u)) ^ 0x20202020u) << 2);
            W[a][3][c] = (int) (((((B >> 4) & 0x0F0F0F0Fu) | ((H >> 2) & 0x30303030u)) ^ 0x20202020u) << 2);
        }
    }
    int PV1[PX ? NI : 1], PV2[PX ? NI : 1];
    float PD = 0.f;
    auto fetchx = [&](int base) {  // activation words of pairs base .. base + NT - 1 (pair index = activation row)
#pragma unroll
        for (int u = 0; u < NI; ++u) {
            const int i = tid + 256 * u, j = i >> 6, w = i & 63;
            const int r = base + j < p1 ? perm[base + j] : -1;
            PV1[u] = r >= 0 ? __ldg((const int*) (xq1 + (size_t) r * k) + w) : 0;
            PV2[u] = r >= 0 ? __ldg((const int*) (xq2 + (size_t) r * k) + w) : 0;
        }
        if (tid < NT * 8) {
            const int j = tid >> 3, b = tid & 7, r = base + j < p1 ? perm[base + j] : -1;
            PD = r >= 0 ? xd2[(size_t) r * (k / 32) + b] : 0.f;
        }
    };
    if constexpr (PX) fetchx(p0);
    int buf = 0;
    for (int base = p0; base < p1; base += NT, buf ^= 1) {
        const int n = min(NT, p1 - base);
        __syncthreads();  // the previous chunk's tile is no longer read
        if (tid < NT) pr[buf][tid] = tid < n ? perm[base + tid] : -1;
        if constexpr (PX) {
#pragma unroll
            for (int u = 0; u < NI; ++u) {
                const int i = tid + 256 * u, j = i >> 6, w = i & 63;
                x1s[j][L::st(w)] = PV1[u];
                x2s[j][L::st(w)] = PV2[u];
            }
            if (tid < NT * 8) d2s[tid >> 3][tid & 7] = PD;
            if (base + NT < p1) fetchx(base + NT);
        } else {
            for (int i = tid; i < NT * 64; i += 256) {
                const int j = i >> 6, w = i & 63, r = j < n ? perm[base + j] : -1;
                x1s[j][L::st(w)] = r >= 0 ? __ldg((const int*) (xq1 + (size_t) r * k) + w) : 0;
                x2s[j][L::st(w)] = r >= 0 ? __ldg((const int*) (xq2 + (size_t) r * k) + w) : 0;
            }
            if (tid < NT * 8) {
                const int j = tid >> 3, b = tid & 7, r = j < n ? perm[base + j] : -1;
                d2s[j][b] = r >= 0 ? xd2[(size_t) r * (k / 32) + b] : 0.f;
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (j >= n) break;
            float acc[NW] = {0.f, 0.f};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int xo = L::ld(h, r, l0);
                const int4 x1 = *(const int4*) &x1s[j][xo], x2 = *(const int4*) &x2s[j][xo];
                const float s2 = d2s[j][4 * h + r];
#pragma unroll
                for (int a = 0; a < NW; ++a) {
                    const int i1 = __dp4a(W[a][r][3], x1.w, __dp4a(W[a][r][2], x1.z, __dp4a(W[a][r][1], x1.y, __dp4a(W[a][r][0], x1.x, 0))));
                    const int ii = __dp4a(W[a][r][3], x2.w, __dp4a(W[a][r][2], x2.z, __dp4a(W[a][r][1], x2.y, __dp4a(W[a][r][0], x2.x, i1 << 8))));
                    acc[a] = fmaf(ws[a][r] * s2, (float) ii, acc[a]);
                }
            }
#pragma unroll
            for (int a = 0; a < NW; ++a) {
                float v = acc[a];
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                if (q == 0 && ok[a]) out[(size_t) pr[buf][j] * m + row0 + 64 * a] = v;
            }
        }
    }
}
template <int S> static void launch_ems(const MoeCtx& c, bool gate) {
    if (gate) {
        launch_pfn<8, true, true>(c, gate);
        return;
    }
    DpScratch& d = g_dp[0];
    const size_t mt = (size_t) c.t * 8 / S + 256;
    static int2* st = nullptr;
    static int* nst = nullptr;
    static size_t cap = 0;
    if (mt > cap) {
        cudaFree(st), cudaFree(nst);
        cudaMalloc(&st, mt * sizeof(int2)), cudaMalloc(&nst, sizeof(int));
        cap = mt;
    }
    moe_tiles_k<<<1, 256>>>(c.offs, S, st, nst);
    if (c.nt == 8) moe_em_down_k<8, true><<<dim3(c.dim / 128, mt), 256>>>(c.dn, c.offs, c.perm, d.q1, d.q2, d.d2, c.yp, c.dim, c.ff, st, nst, S);
    else moe_em_down_k<16, true><<<dim3(c.dim / 128, mt), 256>>>(c.dn, c.offs, c.perm, d.q1, d.q2, d.d2, c.yp, c.dim, c.ff, st, nst, S);
}
template <bool PX> static void launch_em(const MoeCtx& c, bool gate) {
    if (gate || c.ff != QKK) {  // gate_up: the PF kernel (2 CTAs, V2 decode, weight prefetch)
        launch_pf<2, false, true>(c, gate);
        return;
    }
    DpScratch& d = g_dp[0];
    if (c.nt == 8) moe_em_down_k<8, PX><<<dim3(c.dim / 128, c.ne), 256>>>(c.dn, c.offs, c.perm, d.q1, d.q2, d.d2, c.yp, c.dim, c.ff);
    else moe_em_down_k<16, PX><<<dim3(c.dim / 128, c.ne), 256>>>(c.dn, c.offs, c.perm, d.q1, d.q2, d.d2, c.yp, c.dim, c.ff);
}

// timing-only ablations of the XL1 kernel (outputs meaningless): which resource bounds it now
template <typename TM> static void moe_r_abl(MoeCtx& c, TM& tm) {
    DpScratch& d = g_dp[0];
    const int n32x = c.t * c.dim / 32;
    quant2_k<<<(n32x + 7) / 8, 256>>>(c.x, n32x, d.q1, d.q2, d.d1, d.d2, 1);
    auto T = [&](Launch f) { return tm.ms([&] { f(c, true); }); };
    printf("    XL1 gate_up ablations: full %.3f | no weight loads %.3f | no staging loads %.3f | no inner LDS %.3f | no I2F %.3f | no DP4A %.3f |"
           " no weights+staging %.3f | +no LDS %.3f | +no LDS +no I2F %.3f ms\n",
           T(launch_xl<1>), T(launch_xl<1, 1>), T(launch_xl<1, 2>), T(launch_xl<1, 4>), T(launch_xl<1, 8>), T(launch_xl<1, 16>), T(launch_xl<1, 3>),
           T(launch_xl<1, 7>), T(launch_xl<1, 15>));
}

// the production entry points (WM_MOE_R default on): quantisation included in the timing
static void launch_prod_r(const MoeCtx& c, bool gate) {
    if (gate) wm_moe_gate_up_dp(c.g, c.u, c.offs, c.perm, c.x, c.act, c.ff, c.dim, c.t, nullptr);
    else wm_moe_down_dp(c.dn, c.offs, c.perm, c.act, c.yp, c.ff, c.dim, c.t, nullptr);
}
// the production Q6R kernels alone (operands already quantised)
static void launch_q6r(const MoeCtx& c, bool gate) {
    DpScratch& d = g_dp[0];
    const size_t mt = (size_t) c.t + 256;
    if (gate) {
        moe_tiles_k<<<1, 256>>>(c.offs, 8, d.tiles, d.nt);
        moe_q6pf_k<true, 8><<<dim3(c.ff / 64, mt), 256>>>(c.g, c.u, c.offs, c.perm, d.tiles, d.nt, d.q1, d.q2, d.d2, c.act, c.ff, c.dim);
    } else {
        moe_tiles_k<<<1, 256>>>(c.offs, Q6R_S, d.stiles, d.nst);
        const size_t ms = (size_t) c.t * 8 / Q6R_S + 256;
        if (c.nt == 16) moe_q6em_k<16><<<dim3(c.dim / 128, ms), 256>>>(c.dn, c.offs, c.perm, d.stiles, d.nst, d.q1, d.q2, d.d2, c.yp, c.dim, c.ff);
        else moe_q6em_k<8><<<dim3(c.dim / 128, ms), 256>>>(c.dn, c.offs, c.perm, d.stiles, d.nst, d.q1, d.q2, d.d2, c.yp, c.dim, c.ff);
    }
}

template <typename TM>
static void moe_research(int t, int ff, int dim, const uint8_t* g, const uint8_t* u, const uint8_t* dn, const int* offs, const int* perm,
                         const float* x, float* act, float* yp, TM& tm) {
    MoeCtx c{t, ff, dim, 0, 0, g, u, dn, offs, perm, x, act, yp};
    if (!g_rt2) cudaMalloc(&g_rt2, (4096 + 256) * sizeof(int2)), cudaMalloc(&g_rn2, sizeof(int));
    moe_r_ref(c, tm);
    moe_r_cand(c, tm, "V1+V2 vector loads, shifted unpack", launch_xl<1, 192>);
    moe_r_cand(c, tm, "PF8 w+x prefetch, NT 8 forced", launch_pfn<8, true, true>);
    moe_r_cand(c, tm, "EMS128 down super-tiles 128 (+PF8)", launch_ems<128>);
    moe_r_cand(c, tm, "Q6R kernels (prefill.cu)", launch_q6r);
    moe_r_cand(c, tm, "PFT 128 threads (4 CTA/SM)", launch_pft<128>);
    moe_r_cand(c, tm, "PFT 256 threads (2 CTA/SM)", launch_pft<256>);
    moe_r_cand(c, tm, "PFT 512 threads (1 CTA/SM)", launch_pft<512>);
    moe_r_cand(c, tm, "Q6R production entry (incl. quant)", launch_prod_r);
}
