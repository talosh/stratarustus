// UR5K-49: the products of prompt chunks on cards without tensor cores (P5000, sm_61), as f32 products in the same layouts as `mm_k`, `mul16_k`, `inner_k` and `outer_k`, whose results they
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
// ---- experts: a block takes up to 16 uses of an item (blockIdx.x of them first), a thread four rows of the matrix and all 16. The activations of 32 columns lie in shared memory, where all
// lanes read the same address; the weights go from their codes straight into registers. A code's bits, moved to f32's exponent, are its value times 2^-127, so one product gives it its scale.
constexpr int US = 16;
template <int S>
__device__ __forceinline__ float code1(uint32_t v, float f) {   // the four bits from S on
    const uint32_t m = S <= 22 ? v << (22 - S) : v >> (S - 22), n = v << (28 - S);
    return __uint_as_float((m & 0x01c00000u) | (n & 0x80000000u)) * f;
}
__device__ __forceinline__ float near127(uint32_t d) { return __uint_as_float((254u - d) << 23); }   // 2^(127 - d)
struct Acts {
    float4 x[2][US][8];   // [turn][use][4 columns]
};
__device__ __forceinline__ void acts_give(Acts& sh, int turn, int id, const uint4& v) {
    float4* o = &sh.x[turn][id >> 2][2 * (id & 3)];
    const float2 a = floats(v.x), b = floats(v.y), c = floats(v.z), d = floats(v.w);
    o[0] = make_float4(a.x, a.y, b.x, b.y), o[1] = make_float4(c.x, c.y, d.x, d.y);
}
// c [4][US] += four columns of weights w [row][column]
__device__ __forceinline__ void four(float (&c)[4][US], const float (&w)[4][4], const float4 (*x)[8], int e) {
#pragma unroll
    for (int u = 0; u < US; ++u) {
        const float4 a = x[u][e];
#pragma unroll
        for (int i = 0; i < 4; ++i) c[i][u] = fmaf(w[i][0], a.x, c[i][u]);
#pragma unroll
        for (int i = 0; i < 4; ++i) c[i][u] = fmaf(w[i][1], a.y, c[i][u]);
#pragma unroll
        for (int i = 0; i < 4; ++i) c[i][u] = fmaf(w[i][2], a.z, c[i][u]);
#pragma unroll
        for (int i = 0; i < 4; ++i) c[i][u] = fmaf(w[i][3], a.w, c[i][u]);
    }
}
// `inner_k`: a block has 1,024 rows
__global__ void __launch_bounds__(256, 2) inner_soft_k(const uint8_t* __restrict__ pool, const Item* __restrict__ items, const int* __restrict__ uses, int base, const uint32_t* __restrict__ lat, const int* __restrict__ ex,
                                                       uint32_t* __restrict__ a) {
    constexpr int ff = 2048, steps = LAT / 32;
    __shared__ Acts sh;
    const Item it = items[blockIdx.z];
    const int id = threadIdx.x, u0 = blockIdx.x * US, n = min(it.n - u0, US), r0 = blockIdx.y * 1024 + 4 * id;
    if (n <= 0) return;
    const uint8_t* e = pool + half_bytes(ff) * it.up;
    const uint2* info = (const uint2*) (e + (size_t) ff * (LAT / 2)) + r0;
    uint2 mine[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) mine[i] = info[i];
    const int use = id < 4 * n ? uses[it.first + u0 + (id >> 2)] : -1;   // whose activations this thread fetches: eight columns
    const uint4* xp = (const uint4*) (lat + (size_t) (max(use, 0) / TOP) * (LAT / 2)) + (id & 3);
    const uint4* wp = (const uint4*) (e + (size_t) r0 * (LAT / 2));
    uint4 xv = make_uint4(0, 0, 0, 0), wv[4];
    auto ask = [&](int s) {
        if (use >= 0) xv = xp[4 * s];
#pragma unroll
        for (int i = 0; i < 4; ++i) wv[i] = wp[i * (LAT / 32) + s];
    };
    float c[4][US] = {};
    ask(0);
    if (id < 4 * US) acts_give(sh, 0, id, xv);
    __syncthreads();
    for (int s = 0; s < steps; ++s) {
        uint4 w[4];
        float f[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = wv[i], f[i] = near127((s < 12 ? mine[i].x >> (8 + 2 * s) : mine[i].y >> 2 * (s - 12)) & 3u);
        if (s + 1 < steps) ask(s + 1);
        const float4(*x)[8] = sh.x[s & 1];
        // byte b of a row's 16 holds column b in its low bits and 16 + b in the high ones
        auto word = [&](auto part, int j, const uint32_t (&v)[4]) {
            constexpr int H = decltype(part)::value;
            float d[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) d[i][0] = code1<4 * H>(v[i], f[i]), d[i][1] = code1<8 + 4 * H>(v[i], f[i]), d[i][2] = code1<16 + 4 * H>(v[i], f[i]), d[i][3] = code1<24 + 4 * H>(v[i], f[i]);
            four(c, d, x, 4 * H + j);
        };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t v[4] = {j == 0 ? w[0].x : j == 1 ? w[0].y : j == 2 ? w[0].z : w[0].w, j == 0 ? w[1].x : j == 1 ? w[1].y : j == 2 ? w[1].z : w[1].w,
                                   j == 0 ? w[2].x : j == 1 ? w[2].y : j == 2 ? w[2].z : w[2].w, j == 0 ? w[3].x : j == 1 ? w[3].y : j == 2 ? w[3].z : w[3].w};
            word(std::integral_constant<int, 0>(), j, v), word(std::integral_constant<int, 1>(), j, v);
        }
        if (s + 1 < steps && id < 4 * US) acts_give(sh, (s + 1) & 1, id, xv);
        __syncthreads();
    }
    float pr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) pr[i] = pow2((int) (mine[i].x & 255u) - 128);
    uint32_t* to = a + ((size_t) (it.first - base + u0) * ff + r0) / 2;
    auto two_bits = [](uint32_t a, uint32_t b) { return __byte_perm(a, b, 0x7632) << 3; };
#pragma unroll
    for (int u = 0; u < US; ++u) {
        if (u >= n) continue;
        const float p = pow2(ex[uses[it.first + u0 + u] / TOP]) * (1.f / 72.f);
        *(uint2*) (to + (size_t) u * (ff / 2)) = make_uint2(two_bits(relu2_bits(c[0][u], pr[0], p), relu2_bits(c[1][u], pr[1], p)), two_bits(relu2_bits(c[2][u], pr[2], p), relu2_bits(c[3][u], pr[3], p)));
    }
}
// `outer_k`: a block has all 768 rows. A thread's are 32 (id / 8) + 16 (id / 4 % 2) + 4 (id % 4) .. + 3: one word of a column has them and those 16 further on
__global__ void __launch_bounds__(192, 2) outer_soft_k(const uint8_t* __restrict__ pool, const Item* __restrict__ items, const int* __restrict__ uses, int base, const uint32_t* __restrict__ a, float* __restrict__ out, int ff, int* late) {
    __shared__ Acts sh;
    __shared__ uint4 ws[2][32][LAT / 32];   // [turn][column]: codes
    const Item it = items[blockIdx.y];
    const int id = threadIdx.x, u0 = blockIdx.x * US, n = min(it.n - u0, US), steps = ff / 32, tile = id >> 3, high = id >> 2 & 1, k4 = id & 3, r0 = 32 * tile + 16 * high + 4 * k4;
    if (n <= 0) return;
    const uint8_t* e = pool + half_bytes(ff) * it.down;
    Steps far(e + (size_t) ff * (LAT / 2), ff);
    far.open(ff, late);
    const uint32_t odd[2] = {far.odd(0), far.odd(32)};
    const uint4* xp = (const uint4*) (a + (size_t) (it.first - base + u0 + (id >> 2)) * (ff / 2)) + (id & 3);
    const uint4* wp = (const uint4*) e + id;   // 768 a step
    uint4 xv = make_uint4(0, 0, 0, 0), wv[4];
    uint32_t sv = 0;
    auto ask = [&](int s) {
        if (id < 4 * n) xv = xp[4 * s];
#pragma unroll
        for (int i = 0; i < 4; ++i) wv[i] = wp[(size_t) s * 768 + 192 * i];
        sv = far.step[(size_t) s * 96 + 4 * tile + k4];
    };
    auto give = [&](int s) {
        if (id < 4 * US) acts_give(sh, s & 1, id, xv);
#pragma unroll
        for (int i = 0; i < 4; ++i) (&ws[s & 1][0][0])[192 * i + id] = wv[i];
    };
    float c[4][US] = {};
    ask(0), give(0);
    __syncthreads();
    for (int s = 0; s < steps; ++s) {
        float f[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) f[i] = near127(sv >> (8 * high + 2 * i) & 3u);
        if (odd[s >> 5] >> (s & 31) & 1u) {   // rows whose scale is further off than two bits can say
#pragma unroll 1
            for (uint32_t i = 0; i < far.n; ++i) {
                const uint32_t v = far.list[4 + i], r = v & 1023u, d = v >> 16;
                if ((v >> 10 & 63u) == (uint32_t) s && (r & ~3u) == (uint32_t) r0) f[r & 3u] = d < 254u ? near127(d) : 0.f;
            }
        }
        if (s + 1 < steps) ask(s + 1);
        const float4(*x)[8] = sh.x[s & 1];
        const uint32_t* w = (const uint32_t*) &ws[s & 1][0][tile] + k4;
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            float d[4][4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t v = w[(4 * j + m) * (LAT / 8)] >> 4 * high;
                d[0][m] = code1<0>(v, f[0]), d[1][m] = code1<8>(v, f[1]), d[2][m] = code1<16>(v, f[2]), d[3][m] = code1<24>(v, f[3]);
            }
            four(c, d, x, j);
        }
        if (s + 1 < steps) give(s + 1);
        __syncthreads();
    }
    float pr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) pr[i] = pow2((int) far.top[r0 + i] - 134);
#pragma unroll
    for (int u = 0; u < US; ++u) {
        if (u >= n) continue;
        *(float4*) (out + (size_t) uses[it.first + u0 + u] * LAT + r0) = make_float4(c[0][u] * pr[0], c[1][u] * pr[1], c[2][u] * pr[2], c[3][u] * pr[3]);
    }
}
