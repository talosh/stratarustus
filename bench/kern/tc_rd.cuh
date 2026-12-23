// T030 / T091 candidates (docs/rtx6000/EXPERIMENTS.md): the expert and SwiGLU tensor-core kernels of tc.cuh with each
// shared-memory read used for more MMAs. Every output keeps its float operations and their order: bitwise.
#pragma once
// gate_up / down over tiles of NT pairs, as moe_tc_k. A warp owns NM groups of 8 weight rows (gate_up: gate and up of NM / 2 row
// groups). ONCE: the scale of a 32-value activation block is read once for its two sub-blocks. FS: the next block is requested
// before the barrier (-1, production) or at step FS of the current block's 8 (T092), when part of its registers are free. NT:
// pairs per tile (T093).
template <bool GATE, int NM, int NW, int CT, bool ONCE, int FS, int NT>
__global__ void __launch_bounds__(32 * NW, CT) moe_rd_k(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const int* __restrict__ offs,
                                                        const int* __restrict__ perm, const int2* __restrict__ tiles, const int* __restrict__ ntiles,
                                                        const int8_t* __restrict__ xq1, const int8_t* __restrict__ xq2, const float* __restrict__ xd2,
                                                        float* __restrict__ out, int m, int k) {
#if WM_TC_BODY
    if ((int) blockIdx.y >= *ntiles) return;
    constexpr int TH = 32 * NW, RW = 8 * (GATE ? NM / 2 : NM), NJ = NT / 8;
    const int2 tl = tiles[blockIdx.y];
    const int e = tl.x, base = tl.y, n = min(NT, offs[e + 1] - base);
    __shared__ __align__(16) int2 xs[16][NT][4];
    __shared__ __align__(16) float ds[8][NT];
    __shared__ int xr[NT], pr[NT];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = lane >> 2, q = lane & 3;
    if (tid < NT) {
        const int p = tid < n ? perm[base + tid] : -1;
        pr[tid] = p;
        xr[tid] = p < 0 ? -1 : (GATE ? p >> 3 : p);
    }
    const int nb = k / QKK, r0 = blockIdx.x * RW * NW + RW * wid + g;
    auto rowof = [&](int a) { return r0 + 8 * (GATE ? a >> 1 : a); };
    auto wfetch = [&](TcQ6 (&R)[NM], int kb) {
#pragma unroll
        for (int a = 0; a < NM; ++a) tc_q6_fetch(R[a], GATE && (a & 1) ? w2 : w1, ((size_t) e * m + rowof(a)) * nb + kb, q, rowof(a) < m);
    };
    TcQ6 R[NM];
    wfetch(R, 0);
    __syncthreads();  // xr
    constexpr int NI = NT * 64 / TH;
    int v1[NI], v2[NI];
    float dv = 0.f;
    auto xfetch = [&](int kb) {
#pragma unroll
        for (int u = 0; u < NI; ++u) {
            const int i = tid + TH * u, r = xr[i >> 6], w = i & 63;
            v1[u] = r >= 0 ? __ldg((const int*) (xq1 + (size_t) r * k + kb * QKK) + w) : 0;
            v2[u] = r >= 0 ? __ldg((const int*) (xq2 + (size_t) r * k + kb * QKK) + w) : 0;
        }
        if (tid < NT * 8) {
            const int r = xr[tid >> 3];
            dv = r >= 0 ? xd2[(size_t) r * (k / 32) + kb * 8 + (tid & 7)] : 0.f;
        }
    };
    xfetch(0);
    float acc[NM][NJ][2][4];
#pragma unroll
    for (int i = 0; i < NM * NJ * 2 * 4; ++i) (&acc[0][0][0][0])[i] = 0.f;
    const int nj = (n + 7) >> 3;
    for (int kb = 0; kb < nb; ++kb) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < NI; ++u) {
            const int i = tid + TH * u, w = i & 63;
            xs[w >> 2][i >> 6][w & 3] = make_int2(v1[u], v2[u]);
        }
        if (tid < NT * 8) ds[tid & 7][tid >> 3] = dv;
        TcQ6 C[NM];
        float d[NM];
#pragma unroll
        for (int a = 0; a < NM; ++a) C[a] = R[a], d[a] = __half2float(__ushort_as_half(C[a].D));
        if (FS < 0 && kb + 1 < nb) wfetch(R, kb + 1), xfetch(kb + 1);
        __syncthreads();
        auto mul = [&](int h, int r, int lq, const float2 (&s2)[NJ]) {
            const int c = 2 * h + lq, sb = 8 * h + 2 * r + lq;
            uint32_t W[NM];
            float s[NM];
#pragma unroll
            for (int a = 0; a < NM; ++a) W[a] = tc_q6_w(C[a], c, r), s[a] = tc_q6_s(C[a], d[a], c, r);
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                if (j >= nj) break;
                const int2 x = xs[sb][8 * j + g][q];
                const float2 dj = ONCE ? s2[j] : *(const float2*) &ds[4 * h + r][8 * j + 2 * q];
#pragma unroll
                for (int a = 0; a < NM; ++a) {
                    int i[2] = {0, 0};
                    mma8(i, W[a], (uint32_t) x.x);
                    i[0] <<= 8, i[1] <<= 8;
                    mma8(i, W[a], (uint32_t) x.y);
                    acc[a][j][0][c] = fmaf(s[a] * dj.x, (float) i[0], acc[a][j][0][c]);
                    acc[a][j][1][c] = fmaf(s[a] * dj.y, (float) i[1], acc[a][j][1][c]);
                }
            }
        };
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (FS == 4 * h + r && kb + 1 < nb) wfetch(R, kb + 1), xfetch(kb + 1);
                float2 s2[NJ];
                if constexpr (ONCE)
#pragma unroll
                    for (int j = 0; j < NJ; ++j) s2[j] = *(const float2*) &ds[4 * h + r][8 * j + 2 * q];
                mul(h, r, 0, s2);
                mul(h, r, 1, s2);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int p = 8 * j + 2 * q + i;
            if (p >= n) continue;
            float v[NM];
#pragma unroll
            for (int a = 0; a < NM; ++a) v[a] = (acc[a][j][i][0] + acc[a][j][i][1]) + (acc[a][j][i][2] + acc[a][j][i][3]);
            float* o = out + (size_t) pr[p] * m;
#pragma unroll
            for (int a = 0; a < NM; ++a) {
                if constexpr (GATE) {
                    if (!(a & 1) && rowof(a) < m) o[rowof(a)] = silu(v[a]) * v[a + 1];
                } else if (rowof(a) < m) o[rowof(a)] = v[a];
            }
        }
#endif
}

// down with one Q6_K block per row, expert-major super-tiles, as moe_tc_em_k
template <int NM, int NW, int CT, bool ONCE>
__global__ void __launch_bounds__(32 * NW, CT) moe_rd_em_k(const uint8_t* __restrict__ w1, const int* __restrict__ offs, const int* __restrict__ perm,
                                                           const int2* __restrict__ stl, const int* __restrict__ nst, const int8_t* __restrict__ xq1,
                                                           const int8_t* __restrict__ xq2, const float* __restrict__ xd2, float* __restrict__ out, int m, int k) {
#if WM_TC_BODY
    if ((int) blockIdx.y >= *nst) return;
    constexpr int TH = 32 * NW;
    const int2 tl = stl[blockIdx.y];
    const int e = tl.x, p0 = tl.y, p1 = min(tl.y + Q6R_S, offs[e + 1]);
    __shared__ __align__(16) int2 xs[16][TCP][4];
    __shared__ __align__(16) float ds[8][TCP];
    __shared__ int xr[2][TCP];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = lane >> 2, q = lane & 3;
    const int row0 = blockIdx.x * 8 * NM * NW + 8 * NM * wid + g;
    uint32_t W[NM][4][4];
    float ws[NM][4][4];
#pragma unroll
    for (int a = 0; a < NM; ++a) {
        TcQ6 R;
        tc_q6_fetch(R, w1, (size_t) e * m + row0 + 8 * a, q, row0 + 8 * a < m);
        const float d = __half2float(__ushort_as_half(R.D));
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int r = 0; r < 4; ++r) W[a][c][r] = tc_q6_w(R, c, r), ws[a][c][r] = tc_q6_s(R, d, c, r);
    }
    if (tid < TCP) xr[0][tid] = p0 + tid < p1 ? perm[p0 + tid] : -1;
    __syncthreads();
    constexpr int NI = TCP * 64 / TH;
    int v1[NI], v2[NI];
    float dv = 0.f;
    auto xfetch = [&](const int* rr) {
#pragma unroll
        for (int u = 0; u < NI; ++u) {
            const int i = tid + TH * u, r = rr[i >> 6], w = i & 63;
            v1[u] = r >= 0 ? __ldg((const int*) (xq1 + (size_t) r * k) + w) : 0;
            v2[u] = r >= 0 ? __ldg((const int*) (xq2 + (size_t) r * k) + w) : 0;
        }
        if (tid < TCP * 8) {
            const int r = rr[tid >> 3];
            dv = r >= 0 ? xd2[(size_t) r * (k / 32) + (tid & 7)] : 0.f;
        }
    };
    xfetch(xr[0]);
    int buf = 0;
    for (int base = p0; base < p1; base += TCP, buf ^= 1) {
        const int n = min(TCP, p1 - base);
        __syncthreads();
#pragma unroll
        for (int u = 0; u < NI; ++u) {
            const int i = tid + TH * u, w = i & 63;
            xs[w >> 2][i >> 6][w & 3] = make_int2(v1[u], v2[u]);
        }
        if (tid < TCP * 8) ds[tid & 7][tid >> 3] = dv;
        if (tid < TCP) xr[buf ^ 1][tid] = base + TCP + tid < p1 ? perm[base + TCP + tid] : -1;
        __syncthreads();
        if (base + TCP < p1) xfetch(xr[buf ^ 1]);
#pragma unroll
        for (int j = 0; j < TCP / 8; ++j) {
            if (8 * j >= n) break;
            float acc[NM][2][4];
#pragma unroll
            for (int i = 0; i < NM * 2 * 4; ++i) (&acc[0][0][0])[i] = 0.f;
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float2 s2 = *(const float2*) &ds[4 * h + r][8 * j + 2 * q];
#pragma unroll
                    for (int lq = 0; lq < 2; ++lq) {
                        const int c = 2 * h + lq;
                        const int2 x = xs[8 * h + 2 * r + lq][8 * j + g][q];
                        if (!ONCE && lq) s2 = *(const float2*) &ds[4 * h + r][8 * j + 2 * q];
#pragma unroll
                        for (int a = 0; a < NM; ++a) {
                            int v[2] = {0, 0};
                            mma8(v, W[a][c][r], (uint32_t) x.x);
                            v[0] <<= 8, v[1] <<= 8;
                            mma8(v, W[a][c][r], (uint32_t) x.y);
                            acc[a][0][c] = fmaf(ws[a][c][r] * s2.x, (float) v[0], acc[a][0][c]);
                            acc[a][1][c] = fmaf(ws[a][c][r] * s2.y, (float) v[1], acc[a][1][c]);
                        }
                    }
                }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int p = 8 * j + 2 * q + i;
                if (p >= n) continue;
#pragma unroll
                for (int a = 0; a < NM; ++a)
                    if (row0 + 8 * a < m) out[(size_t) xr[buf][p] * m + row0 + 8 * a] = (acc[a][i][0] + acc[a][i][1]) + (acc[a][i][2] + acc[a][i][3]);
            }
        }
    }
#endif
}
// T030a: faster at 1024 rows, but the engine's shared expert has 256 rows per card: never dispatched, so it stays here.
// T030: the SwiGLU as mmq_tc_k<true>, a warp owning 8 NG gate rows and the same up rows x 8 NJ tokens (mmq_wr_k with two
// matrices). <2, 8, 64, 2> on 1024 x 2048: x1.10-1.27 above 128 tokens, equal below, bitwise.
template <int NG, int NJ, int RT, int CT>
__global__ void __launch_bounds__((wr_th<NG, NJ, RT>), CT) mmq_rs_k(const uint8_t* __restrict__ w, const uint8_t* __restrict__ u, const int8_t* __restrict__ xq,
                                                                  const float* __restrict__ xd, float* __restrict__ y, int rows, int k, int t) {
#if WM_TC_BODY
    constexpr int TH = wr_th<NG, NJ, RT>, WR = RT / (8 * NG), NP = TH >= 256 ? 1 : 256 / TH, NM = 2 * NG;
    __shared__ __align__(16) int xs[2][64][8];
    __shared__ __align__(16) float xds[2][64];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = lane >> 2, q = lane & 3;
    const int t0 = blockIdx.x * 64, r0 = blockIdx.y * RT + 8 * NG * (wid % WR) + g, j0 = NJ * (wid / WR), nb = k / 32;
    float acc[NM][NJ][2];
#pragma unroll
    for (int i = 0; i < NM * NJ * 2; ++i) (&acc[0][0][0])[i] = 0.f;
    int2 pw[NM][2];
    float pwd[NM][2];
    int4 px[NP];
    float pxd = 0.f;
    auto fetch = [&](int kk) {
#pragma unroll
        for (int a = 0; a < NM; ++a) {
            const uint8_t* wb = (a & 1) ? u : w;
            const int row = r0 + 8 * (a >> 1);
            const bool ok = row < rows;
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                pw[a][b] = ok ? __ldg((const int2*) (wb + (size_t) row * k + kk + 32 * b) + q) : make_int2(0, 0);
                pwd[a][b] = ok ? __half2float(((const __half*) (wb + (size_t) rows * k))[(size_t) row * nb + kk / 32 + b]) : 0.f;
            }
        }
#pragma unroll
        for (int v = 0; v < NP; ++v) {
            const int i = tid + TH * v, lr = i >> 2;
            px[v] = i < 256 && t0 + lr < t ? __ldg((const int4*) (xq + (size_t) (t0 + lr) * k + kk) + (i & 3)) : make_int4(0, 0, 0, 0);
        }
        if (tid < 128) pxd = t0 + (tid >> 1) < t ? xd[(size_t) (t0 + (tid >> 1)) * nb + kk / 32 + (tid & 1)] : 0.f;
    };
    fetch(0);
    for (int k0 = 0; k0 < k; k0 += 64) {
#pragma unroll
        for (int v = 0; v < NP; ++v) {
            const int i = tid + TH * v, lc = i & 3;
            if (i < 256) *(int4*) &xs[lc >> 1][i >> 2][4 * (lc & 1)] = px[v];
        }
        if (tid < 128) xds[tid & 1][tid >> 1] = pxd;
        int2 cw[NM][2];
        float cwd[NM][2];
#pragma unroll
        for (int a = 0; a < NM; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b) cw[a][b] = pw[a][b], cwd[a][b] = pwd[a][b];
        __syncthreads();
        if (k0 + 64 < k) fetch(k0 + 64);
#pragma unroll
        for (int b = 0; b < 2; ++b)
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const int2 xv = *(const int2*) &xs[b][8 * (j0 + j) + g][2 * q];
                const float2 dx = *(const float2*) &xds[b][8 * (j0 + j) + 2 * q];
#pragma unroll
                for (int a = 0; a < NM; ++a) {
                    int c[2] = {0, 0};
                    mma8(c, (uint32_t) cw[a][b].x, (uint32_t) xv.x);
                    mma8(c, (uint32_t) cw[a][b].y, (uint32_t) xv.y);
                    acc[a][j][0] += cwd[a][b] * dx.x * i2f(c[0]);
                    acc[a][j][1] += cwd[a][b] * dx.y * i2f(c[1]);
                }
            }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int tt = t0 + 8 * (j0 + j) + 2 * q + i;
            if (tt >= t) continue;
#pragma unroll
            for (int a = 0; a < NM; a += 2)
                if (r0 + 4 * a < rows) y[(size_t) tt * rows + r0 + 4 * a] = silu(acc[a][j][i]) * acc[a + 1][j][i];
        }
#endif
}
