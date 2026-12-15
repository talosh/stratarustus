// PS-1 / PS-2 / PS-3 (EXPERIMENTS.md, docs/prompts/p5000-speed.md): the dual of the prompt GEMM tiles mmq_r8_k / mmq_x2f_k,
// and the GatedResidual up projection fused with its combine. Plain DP4A / DP2A, for every architecture; opt-in until
// measured on a P5000 (WM_MMQ_DUAL, WM_GR_UPC).
//
// mmq_r8_k and mmq_x2f_k hold activations in registers and stream 8 weight rows; a warp covers 16 tokens x 2 rows, so each
// of its output stores writes 128 bytes into 16 different 32-byte segments. Here the roles are swapped: a thread holds the
// block of WR = 4 weight rows in registers and streams TS tokens through them; a warp covers 16 consecutive rows x 2
// tokens, so a store writes whole segments (4 of them). Shared loads per 32-block and thread, two planes:
//   mmq_x2f_k<8, 2>: 8 of 16 distinct rows (4.3 clk) + 16 broadcast (2.4) for 256 dot products = 0.28 clk each
//   TS = 4:          the same 8 + 16 for 256                                                  = 0.28
//   TS = 8:          8 + 32 for 512                                                           = 0.22
// Every output is the same float sequence as in those kernels (K ascending, the same expression): bitwise.
#pragma once

// (included inside prefill.cu's anonymous namespace, after the GatedResidual constants)
enum : int { DM_FIX = 0, DM_ADA = 2, DM_DP2 = 3, DM_I8 = 8 };  // mmq_x2f_k's MODE 0 / 2 / 3; DM_I8: mmq_r8_k (one plane)
enum : int { DK_MUL = 0, DK_COMB = 1, DK_SWIGLU = 2 };          // what a tile computes, below

// CTA: 64 weight rows x 16 TS tokens, K step 64, the next step's operands prefetched into registers. UB: unroll of the two
// blocks of a K step (1 halves the loop body: PS-4, the instruction cache probe).
// DK_MUL: y [t][rows] = W x. DK_COMB (the GatedResidual up projection, rows = H): a CTA covers 16 columns d x the HC = 4
// channels, a thread holds the four rows s D + d, and writes x [t][d] = mean_s sigmoid(W x)[s D + d] n[s D + d] directly,
// with gr_comb_rows_k's expression: the [t][H] gate buffer is neither written nor read back. DK_SWIGLU: a CTA covers 32
// rows of two matrices, a thread holds rows r, r + 16 of the gate and of the up projection, y = silu(W x) * (U x).
// Addresses: 32-bit byte offsets (every operand is far below 4 GB; a 64-bit product costs ~14 XMAD on Pascal), rows and
// tokens past the end clamped to the last one (loaded, never stored) instead of branching around the load.
template <int TS, int MODE, int KIND, int UB = 2>
__global__ void __launch_bounds__(256, 2) mmq_dual_k(const uint8_t* __restrict__ w, const int8_t* __restrict__ q1, const int8_t* __restrict__ q2,
                                                    const float* __restrict__ xd, const float* __restrict__ xd2, float* __restrict__ y, int rows, int k, int t,
                                                    const float* __restrict__ h, const float* __restrict__ rstd, const float* __restrict__ nw, const uint8_t* __restrict__ u) {
    constexpr int WR = 4, MR = 16 * WR, NT = 16 * TS, NP = MODE == DM_I8 ? 1 : 2, SP = KS / 4 + 4, SP16 = KS / 2 + 4;
    constexpr bool DP2 = MODE == DM_DP2, ADA = MODE == DM_ADA, COMB = KIND == DK_COMB, SW = KIND == DK_SWIGLU;
    constexpr int NPT = DP2 ? NT : NP * NT;                 // staged activation rows (DP2: both planes of a token together)
    constexpr int NU = (NPT * 4 + 255) / 256;               // 16-byte chunks of them per thread and K step
    static_assert(!COMB || WR == HC, "tile");
    __shared__ __align__(16) int ws[MR][SP];
    __shared__ __align__(16) int xs[NPT][DP2 ? SP16 : SP];  // plane 1 rows, then plane 2; DP2: int16 pairs
    __shared__ float wds[2][MR], xds[2][NT], xds2[ADA ? 2 : 1][ADA ? NT : 1];
    const int tid = threadIdx.x, ry = tid & 15, tx = tid >> 4;
    const int r0 = blockIdx.y * (COMB ? 16 : SW ? 32 : MR), t0 = blockIdx.x * NT;
    const uint32_t uk = (uint32_t) k;
    // tile slot (0 .. MR - 1) -> weight row; SwiGLU: slots 32 .. 63 are the up projection's
    auto rowof = [&](int s) { return COMB ? (s >> 4) * D + r0 + (s & 15) : min(r0 + (SW ? s & 31 : s), rows - 1); };
    const uint8_t *wp = SW && (tid >> 7) ? u : w, *wpd = SW && (tid >> 6) ? u : w;
    const uint32_t ow = (uint32_t) rowof(tid >> 2) * uk + 16 * (tid & 3);
    const uint32_t od = (uint32_t) rows * uk + (((uint32_t) rowof(tid >> 1) * uk) >> 4) + 2 * (tid & 1);
    const uint32_t ox = (((uint32_t) min(t0 + (tid >> 1), t - 1) * uk) >> 5) + (tid & 1);
    float acc[WR][TS];
#pragma unroll
    for (int m = 0; m < WR; ++m)
#pragma unroll
        for (int j = 0; j < TS; ++j) acc[m][j] = 0.f;
    int4 pw, px[DP2 ? 2 * NU : NU];
    float pwd = 0.f, pxd = 0.f, pxd2 = 0.f;
    auto fetch = [&](int kk) {
        pw = __ldg((const int4*) (wp + (ow + kk)));
        if (tid < 2 * MR) pwd = __half2float(__ldg((const __half*) (wpd + (od + (kk >> 4)))));
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int s = (tid >> 2) + 64 * u;
            if (NPT % 64 != 0 && s >= NPT) continue;
            const int tt = min(t0 + (s < NT ? s : s - NT), t - 1);
            const uint32_t o = (uint32_t) tt * uk + 16 * (tid & 3) + kk;
            if constexpr (DP2) {
                px[2 * u] = __ldg((const int4*) (q1 + o));
                px[2 * u + 1] = __ldg((const int4*) (q2 + o));
            } else {
                px[u] = __ldg((const int4*) ((s < NT ? q1 : q2) + o));
            }
        }
        if (tid < 2 * NT) {
            const uint32_t o = ox + (kk >> 5);
            pxd = __ldg(xd + o);
            if constexpr (ADA) pxd2 = __ldg(xd2 + o);
            else if constexpr (MODE != DM_I8) pxd *= 1.f / 256.f;  // folded in at staging (exact)
        }
    };
#pragma unroll
    for (int u = 0; u < (DP2 ? 2 * NU : NU); ++u) px[u] = make_int4(0, 0, 0, 0);
    fetch(0);
    for (int k0 = 0; k0 < k; k0 += KS) {
        *(int4*) &ws[tid >> 2][4 * (tid & 3)] = pw;
        if (tid < 2 * MR) wds[tid & 1][tid >> 1] = pwd;
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int s = (tid >> 2) + 64 * u, c = tid & 3;
            if (NPT % 64 != 0 && s >= NPT) continue;
            if constexpr (DP2) {
                const int a1[4] = {px[2 * u].x, px[2 * u].y, px[2 * u].z, px[2 * u].w}, a2[4] = {px[2 * u + 1].x, px[2 * u + 1].y, px[2 * u + 1].z, px[2 * u + 1].w};
                int o[8];
#pragma unroll
                for (int e = 0; e < 4; ++e) {  // q16 = 256 q1 + q2 as in mmq_x2f_k MODE 3
                    const int y1 = (int) __vsub4((unsigned) a1[e], (unsigned) ((a2[e] >> 7) & 0x01010101));
                    o[2 * e] = (int) __byte_perm(a2[e], y1, 0x5140);
                    o[2 * e + 1] = (int) __byte_perm(a2[e], y1, 0x7362);
                }
                *(int4*) &xs[s][8 * c] = make_int4(o[0], o[1], o[2], o[3]);
                *(int4*) &xs[s][8 * c + 4] = make_int4(o[4], o[5], o[6], o[7]);
            } else {
                *(int4*) &xs[s][4 * c] = px[u];
            }
        }
        if (tid < 2 * NT) {
            xds[tid & 1][tid >> 1] = pxd;
            if constexpr (ADA) xds2[tid & 1][tid >> 1] = pxd2;
        }
        __syncthreads();
        if (k0 + KS < k) fetch(k0 + KS);
#pragma unroll (UB)
        for (int b = 0; b < 2; ++b) {
            int4 wa[WR], wb[WR];
            float wdv[WR];
#pragma unroll
            for (int m = 0; m < WR; ++m) {
                wa[m] = *(const int4*) &ws[ry + 16 * m][8 * b];
                wb[m] = *(const int4*) &ws[ry + 16 * m][8 * b + 4];
                wdv[m] = wds[b][ry + 16 * m];
            }
#pragma unroll
            for (int j = 0; j < TS; ++j) {
                const int tk = tx + 16 * j;
                const float dx = xds[b][tk];
                if constexpr (DP2) {
                    const int4 x0 = *(const int4*) &xs[tk][16 * b], x1 = *(const int4*) &xs[tk][16 * b + 4];
                    const int4 x2 = *(const int4*) &xs[tk][16 * b + 8], x3 = *(const int4*) &xs[tk][16 * b + 12];
#pragma unroll
                    for (int m = 0; m < WR; ++m) {
                        int s = __dp2a_lo(x0.x, wa[m].x, 0);
                        s = __dp2a_hi(x0.y, wa[m].x, s);
                        s = __dp2a_lo(x0.z, wa[m].y, s);
                        s = __dp2a_hi(x0.w, wa[m].y, s);
                        s = __dp2a_lo(x1.x, wa[m].z, s);
                        s = __dp2a_hi(x1.y, wa[m].z, s);
                        s = __dp2a_lo(x1.z, wa[m].w, s);
                        s = __dp2a_hi(x1.w, wa[m].w, s);
                        s = __dp2a_lo(x2.x, wb[m].x, s);
                        s = __dp2a_hi(x2.y, wb[m].x, s);
                        s = __dp2a_lo(x2.z, wb[m].y, s);
                        s = __dp2a_hi(x2.w, wb[m].y, s);
                        s = __dp2a_lo(x3.x, wb[m].z, s);
                        s = __dp2a_hi(x3.y, wb[m].z, s);
                        s = __dp2a_lo(x3.z, wb[m].w, s);
                        s = __dp2a_hi(x3.w, wb[m].w, s);
                        acc[m][j] += wdv[m] * dx * (float) s;
                    }
                } else {
                    const int4 xa = *(const int4*) &xs[tk][8 * b], xb = *(const int4*) &xs[tk][8 * b + 4];
                    int4 ya = make_int4(0, 0, 0, 0), yb = ya;
                    if constexpr (NP == 2) ya = *(const int4*) &xs[NT + tk][8 * b], yb = *(const int4*) &xs[NT + tk][8 * b + 4];
                    float dx2 = 0.f;
                    if constexpr (ADA) dx2 = xds2[b][tk];
#pragma unroll
                    for (int m = 0; m < WR; ++m) {
                        int s1 = __dp4a(wa[m].w, xa.w, __dp4a(wa[m].z, xa.z, __dp4a(wa[m].y, xa.y, __dp4a(wa[m].x, xa.x, 0))));
                        s1 = __dp4a(wb[m].w, xb.w, __dp4a(wb[m].z, xb.z, __dp4a(wb[m].y, xb.y, __dp4a(wb[m].x, xb.x, s1))));
                        if constexpr (MODE == DM_I8) {
                            acc[m][j] += wdv[m] * dx * i2f(s1);
                        } else {
                            int s2 = ADA ? 0 : s1 << 8;  // fixed scale: one chain, I = 256 dot(w, q1) + dot(w, q2)
                            s2 = __dp4a(wa[m].w, ya.w, __dp4a(wa[m].z, ya.z, __dp4a(wa[m].y, ya.y, __dp4a(wa[m].x, ya.x, s2))));
                            s2 = __dp4a(wb[m].w, yb.w, __dp4a(wb[m].z, yb.z, __dp4a(wb[m].y, yb.y, __dp4a(wb[m].x, yb.x, s2))));
                            if constexpr (ADA) {
                                const float part = fmaf((float) s2, dx2, (float) s1 * dx);
                                acc[m][j] += wdv[m] * part;
                            } else {
                                acc[m][j] += wdv[m] * dx * (float) s2;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if constexpr (COMB) {
        const int d = r0 + ry;
        float nv[WR];
#pragma unroll
        for (int m = 0; m < WR; ++m) nv[m] = __ldg(nw + d + m * D);
#pragma unroll
        for (int j0 = 0; j0 < TS; j0 += 4) {  // h of up to four tokens in flight (registers)
            float hv[4][WR];
            float4 rv[4];
#pragma unroll
            for (int j = 0; j < 4 && j0 + j < TS; ++j) {
                const uint32_t tt = min(t0 + tx + 16 * (j0 + j), t - 1);
                const float* ht = h + (tt * H + d);
                rv[j] = __ldg((const float4*) rstd + tt);
#pragma unroll
                for (int m = 0; m < WR; ++m) hv[j][m] = __ldg(ht + m * D);
            }
#pragma unroll
            for (int j = 0; j < 4 && j0 + j < TS; ++j) {
                const uint32_t tt = t0 + tx + 16 * (j0 + j);
                const float rs[4] = {rv[j].x, rv[j].y, rv[j].z, rv[j].w};
                float a = 0.f;
#pragma unroll
                for (int m = 0; m < WR; ++m) {
                    const float n = hv[j][m] * rs[m] * nv[m];  // gr_comb_rows_k's expression
                    a += sigm(acc[m][j0 + j]) * n;
                }
                if ((int) tt < t) y[tt * D + d] = a / (float) HC;
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < TS; ++j) {
            const int tt = t0 + tx + 16 * j;
            float* yt = y + (uint32_t) (tt * rows + r0 + ry);
#pragma unroll
            for (int m = 0; m < (SW ? 2 : WR); ++m)
                if (r0 + ry + 16 * m < rows && tt < t) yt[16 * m] = SW ? silu(acc[m][j]) * acc[2 + m % 2][j] : acc[m][j];
        }
    }
}

// THE POLICY: which plain GEMMs and SwiGLUs take the dual tile under WM_MMQ_DUAL (planes: activation planes of the launch).
// bench/kern/ps_bench.cu uses it too, and prints a hint for every shape it decides wrongly on the card at hand.
static int mmq_dual_for(int rows, int k, int t, int planes) {
    const int v = mmq_dual_on();
    if (v == 0 || t <= 32) return 0;             // today's two-plane tile holds 32 tokens, a dual tile 64 or more
    if (v > 100) return v;                       // forced (tests)
    if (planes == 1 && rows == R && k == H) return 0;  // int8 GatedResidual down: 1.13x slower than the 4 x 4 tile (RTX 6000)
    return v;
}

static int sm_per_card() {
    static int n[16] = {};
    int d = 0;
    cudaGetDevice(&d);
    if (d >= 16) return 20;
    if (!n[d]) cudaDeviceGetAttribute(&n[d], cudaDevAttrMultiProcessorCount, d);
    return n[d] > 0 ? n[d] : 20;
}
constexpr int dual_row_tiles(int kind, int rows) { return kind == DK_COMB ? D / 16 : kind == DK_SWIGLU ? (rows + 31) / 32 : (rows + 63) / 64; }
// Tokens per thread for t rows, at most `want` (want = 100 + ts forces ts: tests). The CTAs are equal, so a launch lasts as
// long as the busiest SM's share of them: with few output rows or tokens a wide tile leaves SMs idle (256 x 8192 at t = 1024 on
// 72 SMs: 8 tokens per thread take 1.7x the time of 4). DUAL_COST: time per (row, token, block) relative to 4 tokens per
// thread, two planes, measured on a Quadro RTX 6000 (bench/kern/ps_bench.cu, 2026-12-14); to be checked on the P5000.
constexpr float DUAL_COST[3] = {1.f, 0.97f, 0.9f};
static int dual_ts(int want, int row_tiles, int t) {
    if (want > 100) return want - 100;
    const int sm = sm_per_card();
    int best = 4;
    float bc = 1e30f;
    for (int i = 0; i < 3 && 4 + 2 * i <= want; ++i) {
        const int ts = 4 + 2 * i, n = (t + 16 * ts - 1) / (16 * ts) * row_tiles;
        const float c = DUAL_COST[i] * ts * ((n + sm - 1) / sm);
        if (c < bc) bc = c, best = ts;
    }
    return best;
}

template <int TS, int MODE, int KIND>
static int dual_launch(const uint8_t* w, const uint8_t* u, const int8_t* q1, const int8_t* q2, const float* xd, const float* xd2, float* y, int rows, int k, int t,
                       const float* h, const float* rstd, const float* nw, bool roll, cudaStream_t s) {
    const dim3 g((t + 16 * TS - 1) / (16 * TS), dual_row_tiles(KIND, rows));
    ++g_ps_n[KIND == DK_COMB ? 1 : 0];
    g_ps_n[2] += roll;
    if (roll) mmq_dual_k<TS, MODE, KIND, 1><<<g, 256, 0, s>>>(w, q1, q2, xd, xd2, y, rows, k, t, h, rstd, nw, u);
    else mmq_dual_k<TS, MODE, KIND, 2><<<g, 256, 0, s>>>(w, q1, q2, xd, xd2, y, rows, k, t, h, rstd, nw, u);
    return (int) cudaGetLastError();
}
template <int MODE, int KIND>
static int dual_any(int ts, const uint8_t* w, const uint8_t* u, const int8_t* q1, const int8_t* q2, const float* xd, const float* xd2, float* y, int rows, int k, int t,
                    const float* h, const float* rstd, const float* nw, bool roll, cudaStream_t s) {
    switch (ts) {
        case 4: return dual_launch<4, MODE, KIND>(w, u, q1, q2, xd, xd2, y, rows, k, t, h, rstd, nw, roll, s);
        case 6: return dual_launch<6, MODE, KIND>(w, u, q1, q2, xd, xd2, y, rows, k, t, h, rstd, nw, roll, s);
        case 8: return dual_launch<8, MODE, KIND>(w, u, q1, q2, xd, xd2, y, rows, k, t, h, rstd, nw, roll, s);
        default: return 1;
    }
}
// y [t][rows] = W x (u = null) or silu(W x) * (U x), in MODE
template <int MODE>
static int mmq_dual(int want, const uint8_t* w, const uint8_t* u, const int8_t* q1, const int8_t* q2, const float* xd, const float* xd2, float* y, int rows, int k,
                    int t, cudaStream_t s) {
    const int ts = dual_ts(want, dual_row_tiles(u != nullptr ? DK_SWIGLU : DK_MUL, rows), t);
    if (u != nullptr) return dual_any<MODE, DK_SWIGLU>(ts, w, u, q1, q2, xd, xd2, y, rows, k, t, nullptr, nullptr, nullptr, roll_on(), s);
    return dual_any<MODE, DK_MUL>(ts, w, u, q1, q2, xd, xd2, y, rows, k, t, nullptr, nullptr, nullptr, roll_on(), s);
}
// x [t][D] = mean_s sigmoid(W_up tq)[s D + d] h[t][s D + d] rstd[t][s] nw[s D + d]: the GR up projection and gr_comb_rows_k
template <int MODE>
static int gr_upc(int want, const uint8_t* wu, const int8_t* tq, const int8_t* tq2, const float* td, const float* td2, const float* h, const float* rstd,
                  const float* nw, float* x, int t, cudaStream_t s) {
    return dual_any<MODE, DK_COMB>(dual_ts(want, dual_row_tiles(DK_COMB, H), t), wu, nullptr, tq, tq2, td, td2, x, H, R, t, h, rstd, nw, roll_on(), s);
}
