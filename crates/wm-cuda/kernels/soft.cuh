// UR5K-49: the products of prompt chunks on cards without tensor cores (P5000, sm_61), as f32 products in the same layouts as `mm_k` and `mul16_k`, whose results they
// give (f32 sums of exact inputs). What the P5000 delivers decides their shape (HARDWARE.md, "P5000 operand delivery"): a multiply-add costs a quarter of a cycle of the SM, four words
// from shared memory 4.8, or 2.4 when all lanes read the same address, a shuffle as much as one word. So a thread sums 64 results at once and every load feeds 16 to 32 multiply-adds.
// Included in nemo_chunk.cu's namespace. They run on every card: WM_NEMO_SOFT=1 takes them on Turing too (tests).
constexpr float UP112 = 5192296858534827628530496329220096.f;   // 2^112
// both f16 of a word as f32, exactly
__device__ __forceinline__ float2 floats(uint32_t v) {
    return make_float2(__uint_as_float((uint32_t) ((int32_t) (v << 16) >> 3) & 0x8fffe000u) * UP112, __uint_as_float((uint32_t) ((int32_t) v >> 3) & 0x8fffe000u) * UP112);
}
// c [8 rows][8 activation rows] += W x for a block's 128 rows of W and 64 of x, `w` and `x` at the block's first panels; sx: steps from one panel of x to the next, nx: panels of x there are.
// A thread has 8 by 8 of them: row group id % 16, activation group id / 16. Shared memory: [4 columns][row in the group][group].
struct Tile { float4 w[8][8][16], x[8][8][8]; };
__device__ __forceinline__ void tile_pass(float (&c)[8][8], Tile& sh, const uint4* __restrict__ w, const uint4* __restrict__ x, int sx, int k, int np, int nx) {
    const int id = threadIdx.x, rg = id & 15, ag = id >> 4, lane = id & 31, wid = id >> 5, g = lane >> 2, q = lane & 3, steps = k / 32;
    const size_t span = (size_t) (k / 16) * 32;
    uint4 wv[2][2], xv[2];
    auto ask = [&](int s) {
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) wv[m][h] = 2 * wid + m < np ? w[(2 * wid + m) * span + (size_t) (2 * s + h) * 32 + lane] : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int m = 0; m < 2; ++m) xv[m] = 2 * wid + m < nx ? x[((size_t) (2 * wid + m) * sx + s) * 32 + lane] : make_uint4(0, 0, 0, 0);
    };
    ask(0);
    for (int s = 0; s < steps; ++s) {
        // columns 8 e + 2 q, + 1: a pair of the four columns 2 e + q / 2
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4 v = wv[m][h];
                const int p = 2 * (2 * wid + m), e = 4 * h + (q >> 1);
                ((float2*) &sh.w[e][g][p])[q & 1] = floats(v.x), ((float2*) &sh.w[e][g][p + 1])[q & 1] = floats(v.y);
                ((float2*) &sh.w[e + 2][g][p])[q & 1] = floats(v.z), ((float2*) &sh.w[e + 2][g][p + 1])[q & 1] = floats(v.w);
            }
            const uint4 v = xv[m];
            const int p = 2 * wid + m, e = q >> 1;
            ((float2*) &sh.x[e][g][p])[q & 1] = floats(v.x), ((float2*) &sh.x[e + 2][g][p])[q & 1] = floats(v.y);
            ((float2*) &sh.x[e + 4][g][p])[q & 1] = floats(v.z), ((float2*) &sh.x[e + 6][g][p])[q & 1] = floats(v.w);
        }
        __syncthreads();
        if (s + 1 < steps) ask(s + 1);
#pragma unroll 1
        for (int e = 0; e < 8; ++e) {
            float4 a[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) a[j] = sh.x[e][j][ag];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 b = sh.w[e][i][rg];
#pragma unroll
                for (int j = 0; j < 8; ++j) c[i][j] = fmaf(b.x, a[j].x, c[i][j]);
#pragma unroll
                for (int j = 0; j < 8; ++j) c[i][j] = fmaf(b.y, a[j].y, c[i][j]);
#pragma unroll
                for (int j = 0; j < 8; ++j) c[i][j] = fmaf(b.z, a[j].z, c[i][j]);
#pragma unroll
                for (int j = 0; j < 8; ++j) c[i][j] = fmaf(b.w, a[j].w, c[i][j]);
            }
        }
        __syncthreads();
    }
}
// `mm_k<4, 1>`
__global__ void __launch_bounds__(128, 3) mm_soft_k(const uint4* __restrict__ w, const uint4* __restrict__ x, const int* __restrict__ ex, float* __restrict__ y, int ldy, int rows, int k, int t, int wex, int round) {
    __shared__ Tile sh;
    const int p0 = blockIdx.y * 8, n0 = blockIdx.x * 8, r0 = p0 * 16 + (threadIdx.x & 15) * 8, u0 = (n0 + (threadIdx.x >> 4)) * 8;
    float c[8][8] = {};
    tile_pass(c, sh, w + (size_t) p0 * (k / 16) * 32, x + (size_t) n0 * (k / 32) * 32, k / 32, k, (rows + 15) / 16 - p0, (t + 7) / 8 - n0);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (u0 + j >= t) continue;
        const int e = wex + (ex ? ex[u0 + j] : -6);
        const float e0 = pow2(e / 2), e1 = pow2(e - e / 2);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (r0 + i >= rows) continue;
            const float v = c[i][j] * e0 * e1;
            y[(size_t) (u0 + j) * ldy + r0 + i] = round ? bf(v) : v;
        }
    }
}
// `mul16_k<4>`
__global__ void __launch_bounds__(128, 3) mul16_soft_k(const Half h0, const Half h1, uint4* __restrict__ y, int sy, int rows, int k, int t, int square) {
    __shared__ Tile sh;
    const int p0 = blockIdx.y * 8, n0 = blockIdx.x * 8, rg = threadIdx.x & 15, r0 = p0 * 16 + rg * 8, n = n0 + (threadIdx.x >> 4), np = (rows + 15) / 16 - p0, nx = (t + 7) / 8 - n0;
    float c[8][8] = {};
    auto pass = [&](const Half& h) { tile_pass(c, sh, h.w + (size_t) p0 * (k / 16) * 32, h.x + (size_t) n0 * h.sx * 32, h.sx, k, np, nx); };
    auto scale = [&](const int* ex, int wex, int u) { return wex + (ex ? (u < t ? ex[u] : 0) : -6); };
    const bool both = h1.w != nullptr;
    pass(h0);
    if (both) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float d = pow2(scale(h0.ex, h0.wex, n * 8 + j) - scale(h1.ex, h1.wex, n * 8 + j));
#pragma unroll
            for (int i = 0; i < 8; ++i) c[i][j] *= d;
        }
        pass(h1);
    }
    if (r0 >= rows || n * 8 >= t) return;
    const Half& h = both ? h1 : h0;
    // columns r0 .. r0 + 7 of a row are one word of four lanes in the order of `xat`
    uint32_t* o = (uint32_t*) (y + ((size_t) n * sy + r0 / 32) * 32) + (r0 % 32) / 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int e = scale(h.ex, h.wex, n * 8 + j);
        const float e0 = pow2(e / 2), e1 = pow2(e - e / 2);
        uint32_t v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float x = bf(c[i][j] * e0 * e1);
            if (square) {
                const float z = x > 0.f ? 16.f * tanhf(x * 0.0625f) : 0.f;
                v[i] = __half_as_ushort(__float2half_rn(bf(z * z) * 64.f));
            } else {
                v[i] = __float_as_uint(x) >> 16;
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) o[(4 * j + i) * 4] = v[2 * i] | v[2 * i + 1] << 16;
    }
}
// A code's bits, moved to f32's exponent, are its value times 2^-127, so one product gives it its scale
template <int S>
__device__ __forceinline__ float code1(uint32_t v, float f) {   // the four bits from S on
    const uint32_t m = S <= 22 ? v << (22 - S) : v >> (S - 22), n = v << (28 - S);
    return __uint_as_float((m & 0x01c00000u) | (n & 0x80000000u)) * f;
}
__device__ __forceinline__ float near127(uint32_t d) { return __uint_as_float((254u - d) << 23); }   // 2^(127 - d)
