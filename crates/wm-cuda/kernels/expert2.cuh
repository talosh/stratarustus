// PS-5 (EXPERIMENTS.md, docs/prompts/p5000-speed.md): moe_q6pf_k<true, 8> (gate_up) and moe_q6em_k<16> (down) with fewer
// overhead instructions, the same float sequence per output (bitwise). Opt-in until measured on a P5000 (WM_MOE_DP2=1).
//   1. both int8 activation planes packed into int16 pairs at staging (PP-11's q16 = 256 q1 + q2): 8 DP2A per sub-block
//      instead of 4 DP4A, a shift and 4 DP4A; the integer is the same (|sum| < 2^27)
//   2. 32-bit byte offsets (the expert tensors are below 4 GB): a 64-bit product costs ~14 XMAD on Pascal, and the down
//      kernel computed one per output store
//   3. down: the pair loop is not unrolled 16 times (each pair's sums are complete within its iteration): 31 KB -> 2 KB of loop
//      code (PS-4 asks whether the instruction cache matters)
//   4. gate_up: 4 (q - 32) decoded with two shifts and two LOP3 per word
// Pairs past the end of a tile are clamped to its last pair (loaded, never stored) instead of branching around the loads.
#pragma once

// (included inside prefill.cu's anonymous namespace, after the Q6R kernels)
// the int16 pairs of word i & 63 of pair i >> 6: sub-block groups as in the transposed tile (q6r_st), words 0, 1 of a group in
// xt[0], words 2, 3 in xt[1], at the same position: an LDS.128 from each gives a thread its 16 values
template <int NT>
__device__ __forceinline__ void q16_put(int (*xt)[NT][64], int i, int v1, int v2) {
    const int y1 = (int) __vsub4((unsigned) v1, (unsigned) ((v2 >> 7) & 0x01010101));  // q2's low byte is stored unsigned
    const int sw = q6r_st(i & 63);
    *(int2*) &xt[(sw >> 1) & 1][i >> 6][(sw & ~3) | ((sw & 1) << 1)] = make_int2((int) __byte_perm(v2, y1, 0x5140), (int) __byte_perm(v2, y1, 0x7362));
}
__device__ __forceinline__ int q16_dot(const int4 a, const int4 b, const int (&W)[4]) {
    int s = __dp2a_lo(a.x, W[0], 0);
    s = __dp2a_hi(a.y, W[0], s);
    s = __dp2a_lo(a.z, W[1], s);
    s = __dp2a_hi(a.w, W[1], s);
    s = __dp2a_lo(b.x, W[2], s);
    s = __dp2a_hi(b.y, W[2], s);
    s = __dp2a_lo(b.z, W[3], s);
    return __dp2a_hi(b.w, W[3], s);
}

// down, one Q6_K block per row (ff = 256 per card), expert-major super-tiles as moe_q6em_k. UJ: unroll of the pair loop.
template <int NT, int UJ>
__global__ void __launch_bounds__(256, 2) moe_q6em2_k(const uint8_t* __restrict__ w1, const int* __restrict__ offs, const int* __restrict__ perm,
                                                      const int2* __restrict__ stl, const int* __restrict__ nst, const int8_t* __restrict__ xq1,
                                                      const int8_t* __restrict__ xq2, const float* __restrict__ xd2, float* __restrict__ out, int m, int k) {
    if ((int) blockIdx.y >= *nst) return;
    const int2 tl = stl[blockIdx.y];
    const int e = tl.x, p0 = tl.y, p1 = min(tl.y + Q6R_S, offs[e + 1]);
    __shared__ __align__(16) int xt[2][NT][64];
    __shared__ __align__(16) float d2s[NT][8];
    __shared__ uint32_t xr[2][NT];
    const int tid = threadIdx.x, slot = tid >> 2, q = tid & 3, h = q >> 1, l0 = (q & 1) * 16;
    const int row0 = blockIdx.x * 128 + slot;
    const bool ok[2] = {q == 0 && row0 < m, q == 0 && row0 + 64 < m};
    int W[2][4][4];
    float ws[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        Q6Raw R;
        q6r_fetch(R, w1, (size_t) ((uint32_t) (e * m + min(row0 + 64 * a, m - 1))), h, l0);
        q6r_decode(R, l0, W[a], ws[a]);
    }
    if (tid < NT) xr[0][tid] = perm[min(p0 + tid, p1 - 1)];
    __syncthreads();
    constexpr int NI = NT * 64 / 256;
    int v1[NI], v2[NI];
    float dv = 0.f;
    auto xfetch = [&](const uint32_t* rr) {
#pragma unroll
        for (int u = 0; u < NI; ++u) {
            const int i = tid + 256 * u;
            const uint32_t o = rr[i >> 6] * (uint32_t) k + 4 * (i & 63);
            v1[u] = __ldg((const int*) (xq1 + o));
            v2[u] = __ldg((const int*) (xq2 + o));
        }
        if (tid < NT * 8) dv = __ldg(xd2 + (((rr[tid >> 3] * (uint32_t) k) >> 5) + (tid & 7)));
    };
    xfetch(xr[0]);
    int buf = 0;
    for (int base = p0; base < p1; base += NT, buf ^= 1) {
        const int n = min(NT, p1 - base);
        __syncthreads();  // the previous chunk's tile and pair list are no longer read
#pragma unroll
        for (int u = 0; u < NI; ++u) q16_put<NT>(xt, tid + 256 * u, v1[u], v2[u]);
        if (tid < NT * 8) d2s[tid >> 3][tid & 7] = dv;
        if (tid < NT) xr[buf ^ 1][tid] = perm[min(base + NT + tid, p1 - 1)];
        __syncthreads();
        if (base + NT < p1) xfetch(xr[buf ^ 1]);
        const uint32_t* pr = xr[buf];
#pragma unroll (UJ)
        for (int j = 0; j < n; ++j) {
            float acc[2] = {0.f, 0.f};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int xo = 16 * r + 8 * h + (l0 >> 2);
                const int4 xa = *(const int4*) &xt[0][j][xo], xb = *(const int4*) &xt[1][j][xo];
                const float s2 = d2s[j][4 * h + r];
#pragma unroll
                for (int a = 0; a < 2; ++a) acc[a] = fmaf(ws[a][r] * s2, (float) q16_dot(xa, xb, W[a][r]), acc[a]);
            }
            float* o = out + (pr[j] * (uint32_t) m + row0);
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                float v = acc[a];
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                if (ok[a]) o[64 * a] = v;
            }
        }
    }
}

// (a & m) | (b & ~m), then (. & 0xFC) ^ 0x80 per byte: a = the low nibble at bits 2-5, b = the two high bits at 6-7
__device__ __forceinline__ int q6_w4(uint32_t a, uint32_t b) {
    uint32_t t, r;
    asm("lop3.b32 %0, %1, %2, %3, 0xe4;" : "=r"(t) : "r"(a), "r"(b), "r"(0x3C3C3C3Cu));         // c ? a : b
    asm("lop3.b32 %0, %1, %2, %3, 0x6a;" : "=r"(r) : "r"(t), "r"(0xFCFCFCFCu), "r"(0x80808080u));  // (a & b) ^ c
    return (int) r;
}
// gate_up (a = silu(gate . x) * (up . x)), k = 2048: the 8 blocks of a weight row are one group of the split layout
template <int NT>
__global__ void __launch_bounds__(256, 2) moe_q6pf2_k(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const int* __restrict__ offs,
                                                      const int* __restrict__ perm, const int2* __restrict__ tiles, const int* __restrict__ ntiles,
                                                      const int8_t* __restrict__ xq1, const int8_t* __restrict__ xq2, const float* __restrict__ xd2,
                                                      float* __restrict__ out, int m, int k) {
    if ((int) blockIdx.y >= *ntiles) return;
    const int2 tl = tiles[blockIdx.y];
    const int e = tl.x, base = tl.y, n = min(NT, offs[e + 1] - base);
    __shared__ __align__(16) int xt[2][NT][64];
    __shared__ __align__(16) float d2s[NT][8];
    __shared__ uint32_t pr[NT];
    const int tid = threadIdx.x, slot = tid >> 2, q = tid & 3, h = q >> 1, l0 = (q & 1) * 16;
    if (tid < NT) pr[tid] = perm[base + min(tid, n - 1)];
    constexpr int NB = 8, NI = NT * 64 / 256;
    const int row0 = blockIdx.x * 64 + slot;
    const uint32_t og = (uint32_t) (e * m + min(row0, m - 1)) * (uint32_t) GB8;
    int4 A[2], B[2], Hq[2];
    uint2 S[2];
    unsigned short Dh[2];
    auto wfetch = [&](int kb) {
        const uint32_t ob = og + 208 * kb;
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            const uint8_t* w = a ? w2 : w1;
            const uint8_t* pl = w + (ob + 64 * h + l0);
            A[a] = __ldg((const int4*) pl);
            B[a] = __ldg((const int4*) (pl + 32));
            Hq[a] = __ldg((const int4*) (w + (ob + 128 + 32 * h + l0)));
            S[a] = __ldg((const uint2*) (w + (ob + 192 + 8 * h)));
            Dh[a] = __ldg((const unsigned short*) (w + (og + 1664 + 2 * kb)));
        }
    };
    wfetch(0);
    __syncthreads();  // pr
    uint32_t xo[NI], xdo = 0;
#pragma unroll
    for (int u = 0; u < NI; ++u) {
        const int i = tid + 256 * u;
        xo[u] = (pr[i >> 6] >> 3) * (uint32_t) k + 4 * (i & 63);
    }
    if (tid < NT * 8) xdo = (((pr[tid >> 3] >> 3) * (uint32_t) k) >> 5) + (tid & 7);
    int v1[NI], v2[NI];
    float dv = 0.f;
    auto xfetch = [&](int kb) {
#pragma unroll
        for (int u = 0; u < NI; ++u) {
            v1[u] = __ldg((const int*) (xq1 + (xo[u] + QKK * kb)));
            v2[u] = __ldg((const int*) (xq2 + (xo[u] + QKK * kb)));
        }
        if (tid < NT * 8) dv = __ldg(xd2 + (xdo + 8 * kb));
    };
    xfetch(0);
    float acc[2][NT];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[a][j] = 0.f;
    const int sh = 8 * (l0 >> 4);
#pragma unroll 1
    for (int kb = 0; kb < NB; ++kb) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < NI; ++u) q16_put<NT>(xt, tid + 256 * u, v1[u], v2[u]);
        if (tid < NT * 8) d2s[tid >> 3][tid & 7] = dv;
        int W[2][4][4];
        float ws[2][4];
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            const float d4 = __half2float(__ushort_as_half(Dh[a])) * 0.25f;  // power of two: exact, (d s) / 4 = (d / 4) s
            ws[a][0] = d4 * (float) (int8_t) (S[a].x >> sh);
            ws[a][1] = d4 * (float) (int8_t) (S[a].x >> (sh + 16));
            ws[a][2] = d4 * (float) (int8_t) (S[a].y >> sh);
            ws[a][3] = d4 * (float) (int8_t) (S[a].y >> (sh + 16));
            const uint32_t Av[4] = {(uint32_t) A[a].x, (uint32_t) A[a].y, (uint32_t) A[a].z, (uint32_t) A[a].w};
            const uint32_t Bv[4] = {(uint32_t) B[a].x, (uint32_t) B[a].y, (uint32_t) B[a].z, (uint32_t) B[a].w};
            const uint32_t Hv[4] = {(uint32_t) Hq[a].x, (uint32_t) Hq[a].y, (uint32_t) Hq[a].z, (uint32_t) Hq[a].w};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                W[a][0][c] = q6_w4(Av[c] << 2, Hv[c] << 6);
                W[a][1][c] = q6_w4(Bv[c] << 2, Hv[c] << 4);
                W[a][2][c] = q6_w4(Av[c] >> 2, Hv[c] << 2);
                W[a][3][c] = q6_w4(Bv[c] >> 2, Hv[c]);
            }
        }
        if (kb + 1 < NB) {
            wfetch(kb + 1);
            xfetch(kb + 1);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (j >= n) break;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int xp = 16 * r + 8 * h + (l0 >> 2);
                const int4 xa = *(const int4*) &xt[0][j][xp], xb = *(const int4*) &xt[1][j][xp];
                const float s2 = d2s[j][4 * h + r];
#pragma unroll
                for (int a = 0; a < 2; ++a) acc[a][j] = fmaf(ws[a][r] * s2, (float) q16_dot(xa, xb, W[a][r]), acc[a][j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        float v[2];
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            v[a] = acc[a][j];
            v[a] += __shfl_xor_sync(0xffffffffu, v[a], 1);
            v[a] += __shfl_xor_sync(0xffffffffu, v[a], 2);
        }
        if (q == 0 && j < n && row0 < m) out[pr[j] * (uint32_t) m + row0] = silu(v[0]) * v[1];
    }
}
