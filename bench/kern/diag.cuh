// generated from the production moe_dp4a_k by a script (Q6F-A1 diagnostics); MODE 1 no compute, 2 no weight loads, 3 no x staging
#pragma once
template <bool GATE, int NT, bool Q8 = false, bool FUSED = false, int MODE = 0>
__global__ void __launch_bounds__(256) diag_k(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const int* __restrict__ offs,
                                                  const int* __restrict__ perm, const int2* __restrict__ tiles, const int* __restrict__ ntiles,
                                                  const int8_t* __restrict__ xq1, const int8_t* __restrict__ xq2, const float* __restrict__ xd1,
                                                  const float* __restrict__ xd2, float* __restrict__ out, int m, int k, size_t blob = 0) {
    // E100 (Q8): native Q8_0 drafter blobs (34-byte blocks): GATE w1 = blob base (gate rows, then up rows);
    //            DOWN w1 = blob base + down offset. Same thread layout: weight block 4h + r, bytes l0 .. l0 + 15.
    // GATE: m = ff rows, k = D, x rows = tokens (pair >> 3), out = a [pairs][m] = silu(g) u
    // DOWN: m = D rows, k = ff, x rows = pairs, out = yp [pairs][m]
    // weight sets per thread: GATE (gate, up) of one row; DOWN two rows (slot, slot + 64). Each x load serves both.
    constexpr int NW = 2, CR = GATE ? 64 : 128;
    if ((int) blockIdx.y >= *ntiles) return;
    const int2 tl = tiles[blockIdx.y];
    const int e = tl.x, base = tl.y, n = min(NT, offs[e + 1] - base);
    __shared__ __align__(16) int x1s[NT][64], x2s[NT][64];
    __shared__ float d1s[NT][8], d2s[NT][8];
    __shared__ int xr[NT], pr[NT];
    const int tid = threadIdx.x, slot = tid >> 2, q = tid & 3, h = q >> 1, l0 = (q & 1) * 16;
    if (tid < NT) {
        const int p = tid < n ? perm[base + tid] : -1;
        pr[tid] = p;
        xr[tid] = p < 0 ? -1 : (GATE ? p >> 3 : p);
    }
    const int nb = k / QKK;
    const int row0 = blockIdx.x * CR + slot;
    const uint8_t* wp[NW];
    const uint8_t* wb[NW];   // V7: tensor base and first block index of each weight row (split layout)
    size_t gw[NW];
    bool ok[NW];
    const size_t rb8 = (size_t) (k / 32) * 34;
    if constexpr (Q8) {
        wp[0] = w1 + (size_t) e * blob + (size_t) row0 * rb8;
        wp[1] = wp[0] + (GATE ? (size_t) m : (size_t) 64) * rb8;
        ok[0] = row0 < m;
        ok[1] = GATE ? row0 < m : row0 + 64 < m;
    } else if constexpr (GATE) {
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
        if (MODE != 3 && MODE < 4) for (int i = tid; i < NT * 64; i += 256) {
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
            d1s[j][b] = r >= 0 ? xd1[(size_t) r * (k / 32) + kb * 8 + b] : 0.f;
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
            if constexpr (Q8) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* b8 = wp[a] + (size_t) (kb * 8 + 4 * h + r) * 34;
                    ws[a][r] = __half2float(__ushort_as_half(__ldg((const uint16_t*) b8)));
                    if (r & 1) {  // odd block: quants 4-byte aligned
#pragma unroll
                        for (int c = 0; c < 4; ++c) W[a][r][c] = (int) ld32u(b8 + 2 + l0 + 4 * c);
                    } else {      // even block: 2 bytes past alignment
                        uint32_t v[5];
#pragma unroll
                        for (int c = 0; c < 5; ++c) v[c] = ld32u(b8 + l0 + 4 * c);
#pragma unroll
                        for (int c = 0; c < 4; ++c) W[a][r][c] = (int) __funnelshift_r(v[c], v[c + 1], 16);
                    }
                }
                continue;
            }
            if constexpr (MODE == 2 || MODE >= 4) {
#pragma unroll
                for (int r = 0; r < 4; ++r) { ws[a][r] = 1.f + r; for (int c = 0; c < 4; ++c) W[a][r][c] = 0x01020304 * (kb + r + c + a); }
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
            if (j >= n || MODE == 1) break;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int xo = 32 * h + 8 * r + (l0 >> 2);
                const int4 x1 = MODE == 5 ? make_int4(j, r, kb, xo) : *(const int4*) &x1s[j][xo], x2 = MODE == 5 ? make_int4(xo, j, r, kb) : *(const int4*) &x2s[j][xo];
                const float s1 = d1s[j][4 * h + r], s2 = d2s[j][4 * h + r];
#pragma unroll
                for (int a = 0; a < NW; ++a) {
                    const int i1 = __dp4a(W[a][r][3], x1.w, __dp4a(W[a][r][2], x1.z, __dp4a(W[a][r][1], x1.y, __dp4a(W[a][r][0], x1.x, 0))));
                    if constexpr (FUSED) {
                        const int ii = __dp4a(W[a][r][3], x2.w, __dp4a(W[a][r][2], x2.z, __dp4a(W[a][r][1], x2.y, __dp4a(W[a][r][0], x2.x, i1 << 8))));
                        acc[a][j] = fmaf(ws[a][r] * s2, MODE == 6 ? __int_as_float(ii) : (float) ii, acc[a][j]);
                    } else {
                        const int i2 = __dp4a(W[a][r][3], x2.w, __dp4a(W[a][r][2], x2.z, __dp4a(W[a][r][1], x2.y, __dp4a(W[a][r][0], x2.x, 0))));
                        acc[a][j] = fmaf(ws[a][r], fmaf(s1, i2f(i1), s2 * i2f(i2)), acc[a][j]);
                    }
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
