// T006 (docs/rtx6000/EXPERIMENTS.md): INT8 tensor-core GEMMs for sm_75 and later. The m8n8k16 inline assembly follows
// upstream Strata v0.2.29 (3f72fa2) engine/src/kernels/cuda/dense_i8_tc.cu, mma_s8_m16n8k16 (MIT, see
// THIRD_PARTY_NOTICES.md); the kernels are ours, on our planar Q8 layout.
// Each 32-weight block's integer dot is exact, and every output accumulates wd * dx * dot over the blocks in the same
// order and with the same expression as the DP4A kernels, so the results are bitwise equal to mmq_q8p_k / mmq_r8_k.
// Built for every architecture of the fat binary; on sm_61 the bodies are empty and the dispatch never selects them.
#pragma once
#include "cc.cuh"
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
#define WM_TC_BODY 1
#else
#define WM_TC_BODY 0
#endif

// (included inside prefill.cu's anonymous namespace)
// compute capability of the current device (cached), and the switch: WM_TC=0 reverts to DP4A everywhere
static int tc_force = -1;  // bench hook
static bool tc_on() {
    if (tc_force >= 0) return tc_force != 0;
    static int on = -1;
    if (on < 0) {
        const char* v = getenv("WM_TC");
        on = !(v && v[0] == '0');
    }
    return on && wm_cc() >= 75;
}

#if WM_TC_BODY
// c [8 rows][8 columns] += a [8 rows][16] . b [16][8 columns]; lane = 4 g + q holds a[g][4 q .. 4 q + 3],
// b[..][g] (same bytes) and c[g][2 q], c[g][2 q + 1]
__device__ __forceinline__ void mma8(int (&c)[2], uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n" : "+r"(c[0]), "+r"(c[1]) : "r"(a), "r"(b));
}
#endif

// y[t][r] (or silu(gate) * up): CTA tile 128 rows (SwiGLU: 64 gate + 64 up) x 64 tokens, K step 64. A warp owns 16 weight
// rows, read straight from global memory one K step ahead; the activations go through shared memory once per K step.
constexpr int TNT = 8;  // token tiles of 8 per warp
template <bool SWIGLU>
__global__ void __launch_bounds__(256, 2) mmq_tc_k(const uint8_t* __restrict__ w, const uint8_t* __restrict__ u, const int8_t* __restrict__ xq,
                                                  const float* __restrict__ xd, float* __restrict__ y, int rows, int k, int t) {
#if WM_TC_BODY
    __shared__ __align__(16) int xs[2][64][8];
    __shared__ __align__(16) float xds[2][64];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = lane >> 2, q = lane & 3;
    const int t0 = blockIdx.x * 64, r0 = blockIdx.y * (SWIGLU ? 64 : 128);
    const int nb = k / 32;
    const uint8_t* wb[2] = {w, SWIGLU ? u : w};
    int row[2];
    row[0] = r0 + (SWIGLU ? 8 * wid : 16 * wid) + g;
    row[1] = SWIGLU ? row[0] : row[0] + 8;
    const bool ok[2] = {row[0] < rows, row[1] < rows};
    float acc[2][TNT][2];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int j = 0; j < TNT; ++j) acc[a][j][0] = acc[a][j][1] = 0.f;
    int2 pw[2][2];
    float pwd[2][2];
    int4 px;
    float pxd = 0.f;
    const int lr = tid >> 2, lc = tid & 3;
    auto fetch = [&](int kk) {
#pragma unroll
        for (int a = 0; a < 2; ++a) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                pw[a][b] = ok[a] ? __ldg((const int2*) (wb[a] + (size_t) row[a] * k + kk + 32 * b) + q) : make_int2(0, 0);
                pwd[a][b] = ok[a] ? __half2float(((const __half*) (wb[a] + (size_t) rows * k))[(size_t) row[a] * nb + kk / 32 + b]) : 0.f;
            }
        }
        px = t0 + lr < t ? __ldg((const int4*) (xq + (size_t) (t0 + lr) * k + kk) + lc) : make_int4(0, 0, 0, 0);
        if (tid < 128) pxd = t0 + (tid >> 1) < t ? xd[(size_t) (t0 + (tid >> 1)) * nb + kk / 32 + (tid & 1)] : 0.f;
    };
    fetch(0);
    for (int k0 = 0; k0 < k; k0 += 64) {
        *(int4*) &xs[lc >> 1][lr][4 * (lc & 1)] = px;
        if (tid < 128) xds[tid & 1][tid >> 1] = pxd;
        int2 cw[2][2];
        float cwd[2][2];
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b) cw[a][b] = pw[a][b], cwd[a][b] = pwd[a][b];
        __syncthreads();
        if (k0 + 64 < k) fetch(k0 + 64);
#pragma unroll
        for (int b = 0; b < 2; ++b)
#pragma unroll
            for (int j = 0; j < TNT; ++j) {
                const int2 xv = *(const int2*) &xs[b][8 * j + g][2 * q];
                const float2 dx = *(const float2*) &xds[b][8 * j + 2 * q];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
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
    for (int j = 0; j < TNT; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int tt = t0 + 8 * j + 2 * q + i;
            if (tt >= t) continue;
            if constexpr (SWIGLU) {
                if (ok[0]) y[(size_t) tt * rows + row[0]] = silu(acc[0][j][i]) * acc[1][j][i];
            } else {
                if (ok[0]) y[(size_t) tt * rows + row[0]] = acc[0][j][i];
                if (ok[1]) y[(size_t) tt * rows + row[1]] = acc[1][j][i];
            }
        }
#endif
}

// T027: the same GEMM with 8 NA weight rows x 8 NJ tokens per warp and RT rows x 64 tokens per CTA. Shared-memory bytes per MMA
// bound mmq_tc_k (T026); NA = 4 uses each x / dx read for four MMA groups instead of two. Same float operations per output in
// the same order: bitwise. <4, 8, 128, 2>: x1.08-1.26 on the large matrices from 192 tokens up; fewer tokens, short (256 rows) or
// narrow (k = 256) matrices gain nothing or lose. <4, 8, 256, 1> is up to 5% better at 1024 tokens but loses 20-40% at 64-128.
template <int NA, int NJ, int RT> constexpr int wr_th = 32 * (RT / (8 * NA)) * (8 / NJ);
template <int NA, int NJ, int RT, int CT>
__global__ void __launch_bounds__((wr_th<NA, NJ, RT>), CT) mmq_wr_k(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq,
                                                  const float* __restrict__ xd, float* __restrict__ y, int rows, int k, int t) {
#if WM_TC_BODY
    constexpr int TH = wr_th<NA, NJ, RT>, WR = RT / (8 * NA), NP = TH >= 256 ? 1 : 256 / TH;
    __shared__ __align__(16) int xs[2][64][8];
    __shared__ __align__(16) float xds[2][64];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = lane >> 2, q = lane & 3;
    const int t0 = blockIdx.x * 64, r0 = blockIdx.y * RT + 8 * NA * (wid % WR) + g, j0 = NJ * (wid / WR), nb = k / 32;
    float acc[NA][NJ][2];
#pragma unroll
    for (int a = 0; a < NA; ++a)
#pragma unroll
        for (int j = 0; j < NJ; ++j) acc[a][j][0] = acc[a][j][1] = 0.f;
    int2 pw[NA][2];
    float pwd[NA][2];
    int4 px[NP];
    float pxd = 0.f;
    auto fetch = [&](int kk) {
#pragma unroll
        for (int a = 0; a < NA; ++a) {
            const int row = r0 + 8 * a;
            const bool ok = row < rows;
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                pw[a][b] = ok ? __ldg((const int2*) (w + (size_t) row * k + kk + 32 * b) + q) : make_int2(0, 0);
                pwd[a][b] = ok ? __half2float(((const __half*) (w + (size_t) rows * k))[(size_t) row * nb + kk / 32 + b]) : 0.f;
            }
        }
#pragma unroll
        for (int u = 0; u < NP; ++u) {
            const int i = tid + TH * u, lr = i >> 2;
            px[u] = i < 256 && t0 + lr < t ? __ldg((const int4*) (xq + (size_t) (t0 + lr) * k + kk) + (i & 3)) : make_int4(0, 0, 0, 0);
        }
        if (tid < 128) pxd = t0 + (tid >> 1) < t ? xd[(size_t) (t0 + (tid >> 1)) * nb + kk / 32 + (tid & 1)] : 0.f;
    };
    fetch(0);
    for (int k0 = 0; k0 < k; k0 += 64) {
#pragma unroll
        for (int u = 0; u < NP; ++u) {
            const int i = tid + TH * u, lc = i & 3;
            if (i < 256) *(int4*) &xs[lc >> 1][i >> 2][4 * (lc & 1)] = px[u];
        }
        if (tid < 128) xds[tid & 1][tid >> 1] = pxd;
        int2 cw[NA][2];
        float cwd[NA][2];
#pragma unroll
        for (int a = 0; a < NA; ++a)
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
                for (int a = 0; a < NA; ++a) {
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
            for (int a = 0; a < NA; ++a)
                if (r0 + 8 * a < rows) y[(size_t) tt * rows + r0 + 8 * a] = acc[a][j][i];
        }
#endif
}
// T027: WM_TC_WIDE=0 reverts
static bool tc_wide(int rows, int k, int t) {
    static const bool on = [] { const char* e = getenv("WM_TC_WIDE"); return !(e && e[0] == '0'); }();
    return on && rows >= 2048 && k >= 2048 && t > 128;
}
// T096: GatedResidual down (256 rows) in tiles of 32 rows while they all run at once (up to 576 tokens on 72 SMs), of 16 rows up to
// 128 tokens: x1.4-3.0; more tokens gain nothing. WM_TC_FINE=0 reverts
static bool tc_fine(int rows, int t) {
    static const bool on = [] { const char* e = getenv("WM_TC_FINE"); return !(e && e[0] == '0'); }();
    return on && t >= 64 && (rows + 31) / 32 * ((t + 63) / 64) <= wm_sms();
}
// T092: WM_TC_LATE=0 reverts
static bool tc_late() {
    static const bool on = [] { const char* e = getenv("WM_TC_LATE"); return !(e && e[0] == '0'); }();
    return on;
}

// ---- routed experts (split padded Q6_K, two-plane int8 activations): one Q6_K sub-block (16 weights of one scale) is
// exactly the K extent of one m8n8k16. The DP4A kernels (moe_q6pf_k / moe_q6em_k) spread an output over 4 lanes, lane
// 2 h + lq accumulating the sub-blocks (h, lq, r = 0..3) of every block, then sum the lanes as (0 + 1) + (2 + 3). Here a
// thread keeps those 4 partial sums itself for each of its outputs: the same float sequences, bitwise.
#if WM_TC_BODY
struct TcQ6 {
    uint32_t A[4], B[4], H[4];  // [2 h + lq]: this lane's word of the sub-block's low / low / high bits
    uint4 S;                    // 16 scales, byte 8 h + 2 r + lq
    unsigned short D;
};
__device__ __forceinline__ void tc_q6_fetch(TcQ6& R, const uint8_t* base, size_t gi, int q, bool ok) {
    if (!ok) {
        R = TcQ6{};
        return;
    }
    const uint8_t* blk = q6s_blk(base, gi);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int h = c >> 1, o = (c & 1) * 16 + 4 * q;
        R.A[c] = __ldg((const uint32_t*) (blk + 64 * h + o));
        R.B[c] = __ldg((const uint32_t*) (blk + 64 * h + 32 + o));
        R.H[c] = __ldg((const uint32_t*) (blk + 128 + 32 * h + o));
    }
    R.S = __ldg((const uint4*) (blk + 192));
    R.D = __ldg((const unsigned short*) (base + (gi >> 3) * GB8 + 1664) + (gi & 7));
}
// sub-block (c, r) of a fetched block: this lane's 4 weights as 4 (q - 32) and the scale / 4
__device__ __forceinline__ uint32_t tc_q6_w(const TcQ6& R, int c, int r) {
    const uint32_t H = R.H[c], L = (r & 1) ? R.B[c] : R.A[c];
    const uint32_t lo = r < 2 ? (L & 0x0F0F0F0Fu) : ((L >> 4) & 0x0F0F0F0Fu);
    const uint32_t hi = r == 0 ? (H << 4) : r == 1 ? (H << 2) : r == 2 ? H : (H >> 2);
    return ((lo | (hi & 0x30303030u)) ^ 0x20202020u) << 2;
}
__device__ __forceinline__ float tc_q6_s(const TcQ6& R, float d, int c, int r) {
    const int i = 8 * (c >> 1) + 2 * r + (c & 1);
    const uint32_t v = i < 4 ? R.S.x : i < 8 ? R.S.y : i < 12 ? R.S.z : R.S.w;
    return d * (float) (int8_t) (v >> (8 * (i & 3))) * 0.25f;
}
// Where a weight row lies and how a sub-block (c = 2 h + lq, r) of its 256 weights is read: split padded Q6_K ...
struct TcF6 {
    using R = TcQ6;
    struct Row { const uint8_t* b; size_t g; };
    static __device__ __forceinline__ Row row(const uint8_t* w1, const uint8_t* w2, int a, bool gate, int e, int m, int r, int nb, size_t) {
        return {gate && a ? w2 : w1, ((size_t) e * m + r) * nb};
    }
    static __device__ __forceinline__ void fetch(R& x, const Row& w, int kb, int q, bool ok) { tc_q6_fetch(x, w.b, w.g + kb, q, ok); }
    static __device__ __forceinline__ float d(const R& x) { return __half2float(__ushort_as_half(x.D)); }
    static __device__ __forceinline__ uint32_t w(const R& x, int c, int r) { return tc_q6_w(x, c, r); }
    static __device__ __forceinline__ float s(const R& x, float d, int c, int r) { return tc_q6_s(x, d, c, r); }
};
// ... and Q8_0 (AQ1; AQ5: codes and scales apart): an expert is a block of `blob` bytes, first the codes of its gate, up and down rows, then their
// scales in the same order. Sub-block (h, lq, r) = codes 16 lq .. + 15 of the 32 behind scale 4 h + r.
struct TcQ8 {
    uint32_t W[4][4];     // [c][r]
    unsigned short D[8];  // [4 h + r]
};
struct TcF8 {
    using R = TcQ8;
    struct Row { const uint8_t *q, *d; int s; };
    static __device__ __forceinline__ Row row(const uint8_t* w1, const uint8_t*, int a, bool gate, int e, int m, int r, int nb, size_t blob) {
        // gate: m = ff rows of nb * 256 codes, a = 1: up; down: m = dim rows of ff, behind 2 ff dim codes
        const size_t at = (size_t) (r + (gate ? (a ? m : 0) : 2 * m)) * nb * 256;
        const uint8_t* x = w1 + (size_t) e * blob;
        return {x + at, x + blob / 34 * 32 + at / 16, nb * 8};
    }
    static __device__ __forceinline__ void fetch(R& x, const Row& w, int kb, int q, bool ok) {
        if (!ok) {
            x = R{};
            return;
        }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            x.D[b] = __ldg((const unsigned short*) w.d + q8_si(8 * kb + b, w.s));
#pragma unroll
            for (int lq = 0; lq < 2; ++lq) x.W[2 * (b >> 2) + lq][b & 3] = __ldg((const uint32_t*) (w.q + (size_t) kb * 256 + 32 * b + 16 * lq + 4 * q));
        }
    }
    static __device__ __forceinline__ float d(const R&) { return 0.f; }
    static __device__ __forceinline__ uint32_t w(const R& x, int c, int r) { return x.W[c][r]; }
    static __device__ __forceinline__ float s(const R& x, float, int c, int r) { return __half2float(__ushort_as_half(x.D[4 * (c >> 1) + r])); }
};
#else
struct TcF6;
struct TcF8;
#endif
constexpr int TCP = 16;  // pairs per tile

// gate_up (a = silu(gate . x) * (up . x)) and down with more than one block per row: the grid of moe_q6pf_k
// FS (T092): the next Q6_K block is requested before the barrier (-1), or at step FS of the current block's 8. Two whole blocks
// in registers spill under the 128-register cap; by step 6 most of the current one is used up: x1.07-1.17, bitwise.
template <bool GATE, int FS = -1, class F = TcF6>
__global__ void __launch_bounds__(256, 2) moe_tc_k(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const int* __restrict__ offs,
                                                  const int* __restrict__ perm, const int2* __restrict__ tiles, const int* __restrict__ ntiles,
                                                  const int8_t* __restrict__ xq1, const int8_t* __restrict__ xq2, const float* __restrict__ xd2,
                                                  float* __restrict__ out, int m, int k, size_t blob = 0) {
#if WM_TC_BODY
    if ((int) blockIdx.y >= *ntiles) return;
    const int2 tl = tiles[blockIdx.y];
    const int e = tl.x, base = tl.y, n = min(TCP, offs[e + 1] - base);
    __shared__ __align__(16) int2 xs[16][TCP][4];  // [sub-block 8 h + 2 r + lq][pair][word]: (plane 1, plane 2)
    __shared__ __align__(16) float ds[8][TCP];
    __shared__ int xr[TCP], pr[TCP];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = lane >> 2, q = lane & 3;
    if (tid < TCP) {
        const int p = tid < n ? perm[base + tid] : -1;
        pr[tid] = p;
        xr[tid] = p < 0 ? -1 : (GATE ? p >> 3 : p);
    }
    const int nb = k / QKK;
    const int row0 = blockIdx.x * (GATE ? 64 : 128) + (GATE ? 8 : 16) * wid + g, row1 = GATE ? row0 : row0 + 8;
    const bool ok[2] = {row0 < m, row1 < m};
    const typename F::Row wr[2] = {F::row(w1, w2, 0, GATE, e, m, row0, nb, blob), F::row(w1, w2, 1, GATE, e, m, row1, nb, blob)};
    typename F::R R[2];
#pragma unroll
    for (int a = 0; a < 2; ++a) F::fetch(R[a], wr[a], 0, q, ok[a]);
    __syncthreads();  // xr
    constexpr int NI = TCP * 64 / 256;
    int v1[NI], v2[NI];
    float dv = 0.f;
    auto xfetch = [&](int kb) {
#pragma unroll
        for (int u = 0; u < NI; ++u) {
            const int i = tid + 256 * u, r = xr[i >> 6], w = i & 63;
            v1[u] = r >= 0 ? __ldg((const int*) (xq1 + (size_t) r * k + kb * QKK) + w) : 0;
            v2[u] = r >= 0 ? __ldg((const int*) (xq2 + (size_t) r * k + kb * QKK) + w) : 0;
        }
        if (tid < TCP * 8) {
            const int r = xr[tid >> 3];
            dv = r >= 0 ? xd2[(size_t) r * (k / 32) + kb * 8 + (tid & 7)] : 0.f;
        }
    };
    xfetch(0);
    float acc[2][TCP / 8][2][4];
#pragma unroll
    for (int i = 0; i < 2 * (TCP / 8) * 2 * 4; ++i) (&acc[0][0][0][0])[i] = 0.f;
    const int nj = (n + 7) >> 3;
    for (int kb = 0; kb < nb; ++kb) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < NI; ++u) {
            const int i = tid + 256 * u, w = i & 63;
            xs[w >> 2][i >> 6][w & 3] = make_int2(v1[u], v2[u]);  // word w = 32 h + 8 r + 4 lq + c
        }
        if (tid < TCP * 8) ds[tid & 7][tid >> 3] = dv;
        const typename F::R C0 = R[0], C1 = R[1];
        auto next = [&] {
            if (kb + 1 >= nb) return;
#pragma unroll
            for (int a = 0; a < 2; ++a) F::fetch(R[a], wr[a], kb + 1, q, ok[a]);
            xfetch(kb + 1);
        };
        if (FS < 0) next();
        __syncthreads();
        const float d0 = F::d(C0), d1 = F::d(C1);
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (FS == 4 * h + r) next();
#pragma unroll
                for (int lq = 0; lq < 2; ++lq) {
                    const int c = 2 * h + lq;
                    const int sb = 8 * h + 2 * r + lq;
                    const uint32_t W[2] = {F::w(C0, c, r), F::w(C1, c, r)};
                    const float sc[2] = {F::s(C0, d0, c, r), F::s(C1, d1, c, r)};
#pragma unroll
                    for (int j = 0; j < TCP / 8; ++j) {
                        if (j >= nj) break;
                        const int2 x = xs[sb][8 * j + g][q];
                        const float2 s2 = *(const float2*) &ds[4 * h + r][8 * j + 2 * q];
#pragma unroll
                        for (int a = 0; a < 2; ++a) {
                            int i[2] = {0, 0};
                            mma8(i, W[a], (uint32_t) x.x);
                            i[0] <<= 8, i[1] <<= 8;
                            mma8(i, W[a], (uint32_t) x.y);
                            acc[a][j][0][c] = fmaf(sc[a] * s2.x, (float) i[0], acc[a][j][0][c]);
                            acc[a][j][1][c] = fmaf(sc[a] * s2.y, (float) i[1], acc[a][j][1][c]);
                        }
                    }
                }
            }
    }
#pragma unroll
    for (int j = 0; j < TCP / 8; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int p = 8 * j + 2 * q + i;
            if (p >= n) continue;
            const float v0 = (acc[0][j][i][0] + acc[0][j][i][1]) + (acc[0][j][i][2] + acc[0][j][i][3]);
            const float u0 = (acc[1][j][i][0] + acc[1][j][i][1]) + (acc[1][j][i][2] + acc[1][j][i][3]);
            if constexpr (GATE) {
                if (ok[0]) out[(size_t) pr[p] * m + row0] = silu(v0) * u0;
            } else {
                if (ok[0]) out[(size_t) pr[p] * m + row0] = v0;
                if (ok[1]) out[(size_t) pr[p] * m + row1] = u0;
            }
        }
#endif
}

// down with one Q6_K block per row (ff = 256 per card): expert-major super-tiles as moe_q6em_k
template <class F = TcF6>
__global__ void __launch_bounds__(256, 2) moe_tc_em_k(const uint8_t* __restrict__ w1, const int* __restrict__ offs, const int* __restrict__ perm,
                                                     const int2* __restrict__ stl, const int* __restrict__ nst, const int8_t* __restrict__ xq1,
                                                     const int8_t* __restrict__ xq2, const float* __restrict__ xd2, float* __restrict__ out, int m, int k, size_t blob = 0) {
#if WM_TC_BODY
    if ((int) blockIdx.y >= *nst) return;
    const int2 tl = stl[blockIdx.y];
    const int e = tl.x, p0 = tl.y, p1 = min(tl.y + Q6R_S, offs[e + 1]);
    __shared__ __align__(16) int2 xs[16][TCP][4];
    __shared__ __align__(16) float ds[8][TCP];
    __shared__ int xr[2][TCP];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = lane >> 2, q = lane & 3;
    const int row0 = blockIdx.x * 128 + 16 * wid + g;
    const bool ok[2] = {row0 < m, row0 + 8 < m};
    uint32_t W[2][4][4];
    float ws[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        typename F::R R;
        F::fetch(R, F::row(w1, nullptr, a, false, e, m, row0 + 8 * a, 1, blob), 0, q, ok[a]);
        const float d = F::d(R);
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int r = 0; r < 4; ++r) W[a][c][r] = F::w(R, c, r), ws[a][c][r] = F::s(R, d, c, r);
    }
    if (tid < TCP) xr[0][tid] = p0 + tid < p1 ? perm[p0 + tid] : -1;
    __syncthreads();
    constexpr int NI = TCP * 64 / 256;
    int v1[NI], v2[NI];
    float dv = 0.f;
    auto xfetch = [&](const int* rr) {
#pragma unroll
        for (int u = 0; u < NI; ++u) {
            const int i = tid + 256 * u, r = rr[i >> 6], w = i & 63;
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
            const int i = tid + 256 * u, w = i & 63;
            xs[w >> 2][i >> 6][w & 3] = make_int2(v1[u], v2[u]);
        }
        if (tid < TCP * 8) ds[tid & 7][tid >> 3] = dv;
        if (tid < TCP) xr[buf ^ 1][tid] = base + TCP + tid < p1 ? perm[base + TCP + tid] : -1;
        __syncthreads();
        if (base + TCP < p1) xfetch(xr[buf ^ 1]);
#pragma unroll
        for (int j = 0; j < TCP / 8; ++j) {
            if (8 * j >= n) break;
            float acc[2][2][4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[0][0][c] = acc[0][1][c] = acc[1][0][c] = acc[1][1][c] = 0.f;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int2 x = xs[8 * (c >> 1) + 2 * r + (c & 1)][8 * j + g][q];
                    const float2 s2 = *(const float2*) &ds[4 * (c >> 1) + r][8 * j + 2 * q];
#pragma unroll
                    for (int a = 0; a < 2; ++a) {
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
                for (int a = 0; a < 2; ++a)
                    if (ok[a]) out[(size_t) xr[buf][p] * m + row0 + 8 * a] = (acc[a][i][0] + acc[a][i][1]) + (acc[a][i][2] + acc[a][i][3]);
            }
        }
    }
#endif
}
