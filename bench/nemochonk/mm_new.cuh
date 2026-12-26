#define NEW 6
namespace {
// As mm_k, SB steps of 16 columns at a time: the next batch is asked for while this one is multiplied, and the threads meet twice a batch instead of once a step (NM57).
template <int SB, int MP, int NP>   // MP panels of 16 rows, NP of 8 activation rows a block; a warp takes 2 by 4
__global__ void mm3_k(const uint4* __restrict__ w, const uint2* __restrict__ x, const int* __restrict__ ex, float* __restrict__ y, int ldy, int rows, int k, int t, int wex, int round) {
#if TC
    __shared__ uint4 as[SB][MP * 32];
    __shared__ uint2 bs[SB][NP * 32];
    constexpr int WN = NP / 4, W = MP / 2 * WN, LB = (NP + W - 1) / W;   // activation panels, warps, activation panels a warp loads
    static_assert(MP <= W, "a warp loads one row panel at most");
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, g = lane >> 2, q = lane & 3;
    const int p0 = blockIdx.y * MP, n0 = blockIdx.x * NP, steps = k / 16, pm = wid / WN, pn = wid % WN;
    const bool aw = wid < MP && (p0 + wid) * 16 < rows;
    const uint4* wp = w + (size_t) (p0 + wid) * steps * 32 + lane;
    float c[2][4][4] = {};
    uint4 av[SB]; uint2 bv[SB][LB];
    auto load = [&](int i) {
#pragma unroll
        for (int s = 0; s < SB; ++s) {
            av[s] = aw && i + s < steps ? wp[(size_t) (i + s) * 32] : make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int l = 0; l < LB; ++l) {
                const int n = l * W + wid;
                bv[s][l] = n < NP && (n0 + n) * 8 < t && i + s < steps ? x[((size_t) (n0 + n) * steps + i + s) * 32 + lane] : make_uint2(0, 0);
            }
        }
    };
    load(0);
    for (int i = 0; i < steps; i += SB) {
#pragma unroll
        for (int s = 0; s < SB; ++s) {
            if (id < MP * 32) as[s][id] = av[s];
#pragma unroll
            for (int l = 0; l < LB; ++l)
                if (l * W + wid < NP) bs[s][(l * W + wid) * 32 + lane] = bv[s][l];
        }
        if (i + SB < steps) load(i + SB);
        __syncthreads();
#pragma unroll
        for (int s = 0; s < SB; ++s) {
            uint4 a[2]; uint2 b[4];
#pragma unroll
            for (int m = 0; m < 2; ++m) a[m] = as[s][(2 * pm + m) * 32 + lane];
#pragma unroll
            for (int n = 0; n < 4; ++n) b[n] = bs[s][(4 * pn + n) * 32 + lane];
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int n = 0; n < 4; ++n) mma(c[m][n], a[m].x, a[m].y, b[n].x), mma(c[m][n], a[m].z, a[m].w, b[n].y);
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = (p0 + 2 * pm + m) * 16 + g + (j >> 1) * 8, u = (n0 + 4 * pn + n) * 8 + 2 * q + (j & 1);
                if (r >= rows || u >= t) continue;
                const int e = wex + ex[u];
                const float v = c[m][n][j] * pow2(e / 2) * pow2(e - e / 2);
                y[(size_t) u * ldy + r] = round ? bf(v) : v;
            }
#endif
}
}
template <int SB, int MP, int NP> static void go(const uint32_t* w, const uint32_t* xh, const int* ex, float* y, int ldy, int rows, int k, int t, int wex, int round) {
    mm3_k<SB, MP, NP><<<dim3(blocks(t, 8 * NP), blocks(rows, 16 * MP)), 32 * (MP / 2) * (NP / 4)>>>((const uint4*) w, (const uint2*) xh, ex, y, ldy, rows, k, t, wex, round);
}
static int mm_new(int V, const uint32_t* w, const uint32_t* xh, const int* ex, float* y, int ldy, int rows, int k, int t, int wex, int round) {
    if (V == 1) go<2, 8, 8>(w, xh, ex, y, ldy, rows, k, t, wex, round);
    if (V == 2) go<2, 4, 8>(w, xh, ex, y, ldy, rows, k, t, wex, round);
    if (V == 3) go<2, 2, 8>(w, xh, ex, y, ldy, rows, k, t, wex, round);
    if (V == 4) go<2, 4, 16>(w, xh, ex, y, ldy, rows, k, t, wex, round);
    if (V == 5) go<1, 4, 8>(w, xh, ex, y, ldy, rows, k, t, wex, round);
    if (V == 6) go<1, 8, 16>(w, xh, ex, y, ldy, rows, k, t, wex, round);
    return cudaGetLastError();
}
