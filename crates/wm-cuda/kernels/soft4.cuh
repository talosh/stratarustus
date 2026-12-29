// UR5K-55: the experts' products of prompt chunks on cards without tensor cores in integers instead of f32 (soft.cuh), in the same layouts as `inner_k` and `outer_k`.
// A code becomes a signed byte by a table in two registers (PRMT), already times 2^(3 - d) for its step's distance d: at most 12 * 8 = 96. DP2A adds two products of such bytes and
// activations of 16 bits. The sums stay integers to the end: no activation loses more than half of 2^-14 of its row's largest, the row 1.1e-3 of its norm at the very worst.
#pragma once
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t c) {   // unlike `__byte_perm`, sure to give a byte's sign eight times where a nibble of c has its high bit
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
struct Tab4 { uint32_t lo, hi; };
__device__ __forceinline__ Tab4 tab4(uint32_t d) { return {0x03020100u << (3u - d), 0x0c080604u << (3u - d)}; }   // d <= 3
// the values of the four codes in v's low half. All bytes of the table are positive: the first look-up gives 0 for negative codes, the second for the others
__device__ __forceinline__ uint32_t bytes4(const Tab4& t, uint32_t v) { return (prmt(t.lo, t.hi, v) - prmt(t.lo, t.hi, v ^ 0x8888u) + 0x80808080u) ^ 0x80808080u; }
__device__ __forceinline__ uint32_t ints(uint32_t v, float f) {   // two f16 times f as integers
    const float2 h = floats(v);
    return ((uint32_t) __float2int_rn(h.x * f) & 0xffffu) | (uint32_t) __float2int_rn(h.y * f) << 16;
}
constexpr int US4 = 16;
// c [row][use] += eight columns: b [row][4 columns], x [use] pairs of activations
__device__ __forceinline__ void eight4(int (&c)[4][US4], const uint32_t (&b)[4][2], const uint4* x, int stride) {
#pragma unroll
    for (int u = 0; u < US4; u += 2) {   // two uses at a time: sums that do not wait for each other
        const uint4 z[2] = {x[u * stride], x[(u + 1) * stride]};
#pragma unroll
        for (int l = 0; l < 4; ++l)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t y = l == 0 ? z[h].x : l == 1 ? z[h].y : l == 2 ? z[h].z : z[h].w;
#pragma unroll
                for (int i = 0; i < 4; ++i) c[i][u + h] = l & 1 ? dp2hi(y, b[i][l >> 1], c[i][u + h]) : dp2lo(y, b[i][l >> 1], c[i][u + h]);
            }
    }
}
// `inner_k`: a block has 512 rows and all 32 uses, a thread four rows and 16 uses; a step has 64 columns, so that no half of what the L2 cache hands over (32 bytes) is left unused
__global__ void __launch_bounds__(256, 2) inner4_k(const uint8_t* __restrict__ pool, const Item* __restrict__ items, const int* __restrict__ uses, int base, const uint32_t* __restrict__ lat, const int* __restrict__ ex,
                                                   uint32_t* __restrict__ a) {
    constexpr int ff = 2048, R = 512, steps = LAT / 64;
    __shared__ uint4 ws[2][2][4][128];   // [turn][32 columns][row % 4][row / 4, or that ^ 4 (row % 4 + 4 [32 columns])]: so the lanes that write do not meet in a bank
    __shared__ uint4 xs[2][32][2][4];    // [turn][use][32 columns][q]: pairs of columns 4 q + i, 4 q + 16 + i, as a byte of codes has them
    const Item it = items[blockIdx.y];
    const int id = threadIdx.x, part = id >> 7, pos = id & 127, r0 = blockIdx.x * R + 4 * pos, half = id & 1;
    const uint8_t* e = pool + half_bytes(ff) * it.up;
    uint2 mine[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) mine[i] = ((const uint2*) (e + (size_t) ff * (LAT / 2)))[r0 + i];
    const int use = (id >> 3) < it.n ? uses[it.first + (id >> 3)] : -1;   // whose activations this thread fetches
    const uint2* xp = (const uint2*) (lat + (size_t) (max(use, 0) / TOP) * (LAT / 2)) + 8 * (id >> 2 & 1) + (id & 3);
    const uint4* wp = (const uint4*) (e + (size_t) (blockIdx.x * R + (id >> 1)) * (LAT / 2)) + half;
    uint4 wv[4];
    uint2 xv[2] = {make_uint2(0, 0), make_uint2(0, 0)};
    auto slot = [](int h, int i, int p) { return p ^ (i | h << 2) << 2; };
    auto ask = [&](int s) {
#pragma unroll
        for (int m = 0; m < 4; ++m) wv[m] = wp[128 * m * (LAT / 32) + 2 * s];
        if (use >= 0) xv[0] = xp[16 * s], xv[1] = xp[16 * s + 4];
    };
    auto give = [&](int n) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int r = (id >> 1) + 128 * m;
            ws[n][half][r & 3][slot(half, r & 3, r >> 2)] = wv[m];
        }
        const uint32_t p = ints(xv[0].x, .5f), q = ints(xv[1].x, .5f), v = ints(xv[0].y, .5f), w = ints(xv[1].y, .5f);
        xs[n][id >> 3][id >> 2 & 1][id & 3] = make_uint4(__byte_perm(p, q, 0x5410), __byte_perm(p, q, 0x7632), __byte_perm(v, w, 0x5410), __byte_perm(v, w, 0x7632));
    };
    int c[4][US4] = {};
    ask(0), give(0);
    __syncthreads();
    for (int s = 0; s < steps; ++s) {
        const int n = s & 1;
        if (s + 1 < steps) ask(s + 1);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint4 w[4];
            Tab4 t[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) w[i] = ws[n][h][i][slot(h, i, pos)], t[i] = tab4((s < 6 ? mine[i].x >> (8 + 4 * s + 2 * h) : mine[i].y >> (4 * (s - 6) + 2 * h)) & 3u);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b[4][2];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t v = j == 0 ? w[i].x : j == 1 ? w[i].y : j == 2 ? w[i].z : w[i].w;
                    b[i][0] = bytes4(t[i], v), b[i][1] = bytes4(t[i], v >> 16);
                }
                eight4(c, b, &xs[n][US4 * part][h][j], 8);
            }
        }
        if (s + 1 < steps) give(n ^ 1);
        __syncthreads();
    }
    float pr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) pr[i] = pow2((int) (mine[i].x & 255u) - 130);
    uint32_t* to = a + ((size_t) (it.first - base + US4 * part) * ff + r0) / 2;
    auto two_bits = [](uint32_t a, uint32_t b) { return __byte_perm(a, b, 0x7632) << 3; };
#pragma unroll
    for (int u = 0; u < US4; ++u) {
        if (US4 * part + u >= it.n) continue;
        const float p = pow2(ex[uses[it.first + US4 * part + u] / TOP]) * (1.f / 72.f);
        *(uint2*) (to + (size_t) u * (ff / 2)) = make_uint2(two_bits(relu2_bits((float) c[0][u], pr[0], p), relu2_bits((float) c[1][u], pr[1], p)), two_bits(relu2_bits((float) c[2][u], pr[2], p), relu2_bits((float) c[3][u], pr[3], p)));
    }
}
// `outer_k`: a block has all 768 rows and 16 uses. A thread's rows are r0, r0 + 1, r0 + 16, r0 + 17: half a word of each column.
// Blocks further below their row's top than two bits can say are taken as three steps below it: `far4_k` adds what is missing
__global__ void __launch_bounds__(192, 2) outer4_k(const uint8_t* __restrict__ pool, const Item* __restrict__ items, const int* __restrict__ uses, int base, const uint32_t* __restrict__ a, float* __restrict__ out, int ff, int* late) {
    __shared__ uint4 xs[2][US4][4];          // [turn][use][8 columns]
    __shared__ uint4 ws[2][32][LAT / 32];    // [turn][column]: codes
    __shared__ float2 fs[US4];               // what an activation is multiplied by to be an integer, and the inverse
    const Item it = items[blockIdx.y];
    const int id = threadIdx.x, u0 = blockIdx.x * US4, n = min(it.n - u0, US4), steps = ff / 32, at = id >> 1, r0 = 32 * (id >> 3) + 2 * (id & 7);   // at: the thread's word of 96
    if (n <= 0) return;
    const uint8_t* e = pool + half_bytes(ff) * it.down;
    Steps far(e + (size_t) ff * (LAT / 2), ff);
    far.open(ff, late);
    const uint32_t* ap = a + (size_t) (it.first - base + u0 + (id >> 3)) * (ff / 2);
    // No sum can leave 32 bits: it is at most 96 times the sum of the activations, which are not negative
    if (id < 8 * US4) {
        float most = 0.f, sum = 0.f;
        if (id < 8 * n)
            for (int i = id & 7; i < ff / 8; i += 8) {
                const uint4 v = ((const uint4*) ap)[i];
                const float2 p = floats(v.x), q = floats(v.y), r = floats(v.z), s = floats(v.w);
                most = fmaxf(most, fmaxf(fmaxf(fmaxf(p.x, p.y), fmaxf(q.x, q.y)), fmaxf(fmaxf(r.x, r.y), fmaxf(s.x, s.y))));
                sum += ((p.x + p.y) + (q.x + q.y)) + ((r.x + r.y) + (s.x + s.y));
            }
#pragma unroll
        for (int l = 1; l < 8; l *= 2) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, l)), sum += __shfl_xor_sync(0xffffffffu, sum, l);
        const float f = most > 0.f ? fminf(32767.f / most, 2.2e7f / sum) : 0.f;
        if ((id & 7) == 0) fs[id >> 3] = make_float2(f, most > 0.f ? 1.f / f : 0.f);
    }
    __syncthreads();
    const float mul = id < 8 * n ? fs[id >> 3].x : 0.f;
    const uint2* xp = (const uint2*) ap + (id & 7);
    const uint4* wp = (const uint4*) e + id;   // 768 a step
    uint2 xv = make_uint2(0, 0);
    uint4 wv[4];
    uint32_t sv = 0;
    auto ask = [&](int s) {
        if (id < 8 * n) xv = xp[8 * s];
#pragma unroll
        for (int i = 0; i < 4; ++i) wv[i] = wp[(size_t) s * 768 + 192 * i];
        sv = far.step[(size_t) s * 96 + at];
    };
    auto give = [&](int n) {
        if (id < 8 * US4) ((uint2*) xs[n])[id] = make_uint2(ints(xv.x, mul), ints(xv.y, mul));
#pragma unroll
        for (int i = 0; i < 4; ++i) (&ws[n][0][0])[192 * i + id] = wv[i];
    };
    const uint32_t pick = id & 1 ? 0x7362u : 0x5140u;
    // columns 8 j .. of this thread's rows
    auto bytes = [&](const uint32_t* w, int j, const Tab4 (&t)[4], uint32_t (&b)[4][2]) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t* v = w + (8 * j + 4 * g) * (LAT / 8);
            const uint32_t p = prmt(v[0], v[2 * (LAT / 8)], pick), q = prmt(v[LAT / 8], v[3 * (LAT / 8)], pick);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t y = prmt(p, q, i ? 0x7632u : 0x5410u), z = y >> 4;   // bytes: columns 0, 2, 1, 3; the low nibbles are of row i, the high ones of the one 16 further on
                b[i][g] = bytes4(t[i], (y & 0x0f0fu) | (y >> 12 & 0xf0f0u)), b[2 + i][g] = bytes4(t[2 + i], (z & 0x0f0fu) | (z >> 12 & 0xf0f0u));
            }
        }
    };
    int c[4][US4] = {};
    ask(0), give(0);
    __syncthreads();
    for (int s = 0; s < steps; ++s) {
        const int turn = s & 1;
        const uint32_t dv = sv >> 4 * (id & 1);
        const uint32_t* w = (const uint32_t*) &ws[turn][0][0] + at;
        const Tab4 t[4] = {tab4(dv & 3u), tab4(dv >> 2 & 3u), tab4(dv >> 8 & 3u), tab4(dv >> 10 & 3u)};
        if (s + 1 < steps) ask(s + 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t b[4][2];
            bytes(w, j, t, b);
            eight4(c, b, &xs[turn][0][j], 4);
        }
        if (s + 1 < steps) give(turn ^ 1);
        __syncthreads();
    }
    float pr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) pr[i] = pow2((int) far.top[r0 + (i & 1) + 8 * (i & 2)] - 137);
#pragma unroll
    for (int u = 0; u < US4; ++u) {
        if (u >= n) continue;
        const float f = fs[u].y;
        float* o = out + (size_t) uses[it.first + u0 + u] * LAT + r0;
        *(float2*) o = make_float2((float) c[0][u] * f * pr[0], (float) c[1][u] * f * pr[1]), *(float2*) (o + 16) = make_float2((float) c[2][u] * f * pr[2], (float) c[3][u] * f * pr[3]);
    }
}
// adds the difference to `outer4_k`'s results: a lane has one use, a warp all listed blocks of a row (they follow each other), so that the sum is the same every time
__global__ void __launch_bounds__(256) far4_k(const uint8_t* __restrict__ pool, const Item* __restrict__ items, const int* __restrict__ uses, int base, const uint32_t* __restrict__ a, float* __restrict__ out, int ff, int* late) {
    const Item it = items[blockIdx.x];
    const int u = threadIdx.x & 31;
    const uint8_t* e = pool + half_bytes(ff) * it.down;
    Steps far(e + (size_t) ff * (LAT / 2), ff);
    far.open(ff, late);
    if (far.n == 0 || u >= it.n) return;
    const int row = uses[it.first + u];
    for (uint32_t i = threadIdx.x >> 5; i < far.n; i += 8) {
        const uint32_t r = far.list[4 + i] & 1023u;
        if (r >= LAT || (i > 0 && (far.list[3 + i] & 1023u) == r)) continue;
        float all = 0.f;
        for (uint32_t m = i; m < far.n; ++m) {
            const uint32_t v = far.list[4 + m], g = v >> 10 & 63u;
            if ((v & 1023u) != r) break;
            const uint8_t* w = e + (size_t) g * 32 * (LAT / 2) + r / 32 * 16 + r % 16;
            const uint4* x = (const uint4*) (a + (size_t) (it.first - base + u) * (ff / 2)) + 4 * g;
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 y = x[j];
                const float2 h[4] = {floats(y.x), floats(y.y), floats(y.z), floats(y.w)};
#pragma unroll
                for (int k = 0; k < 8; ++k) sum = fmaf(code1<0>((uint32_t) w[(8 * j + k) * (LAT / 2)] >> (r >> 2 & 4u), near127(0)), k & 1 ? h[k >> 1].y : h[k >> 1].x, sum);
            }
            all = fmaf(sum, below(v >> 16) - .125f, all);
        }
        out[(size_t) row * LAT + r] += all * pow2((int) far.top[r] - 134);
    }
}
