// UR5K-55: the experts' products of prompt chunks on cards without tensor cores in integers instead of f32 (soft.cuh), in the same layouts as `inner_k` and `outer_k`.
// A code becomes a signed byte by a table in two registers (PRMT), already times 2^(3 - d) for its step's distance d: at most 12 * 8 = 96. DP2A adds two products of such bytes and
// activations of 16 bits. The sums stay integers to the end: no activation loses more than half of 2^-14 of its row's largest, the row 1.1e-3 of its norm at the very worst.
#pragma once
#include "codes4.cuh"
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
// Inner values of a use as lists of those that are not zero, for soft_few.cuh: [use][ROOM4 words]. Each 128 columns have 64 words, either up to 64 entries (column in this tile << 24 | f16),
// or, if more are not zero, all 128 values as f16 as `inner_k` leaves them. Behind the 16 tiles a word for each: how many are not zero | the largest, as f16, << 16.
constexpr int TILE4 = 128, HEAD4 = 1024, ROOM4 = HEAD4 + 16;
// `inner_k`: a block has ROWS rows and 16 PARTS uses, a thread four rows and 16 uses. Codes are fetched for 64 columns at a time, whole 32 bytes of the L2 cache, and unpacked by the threads that
// fetch them, once for all uses of the block, to unsigned bytes: the weight + 128. What the 128 add is the same for all rows, 128 times the sum of a use's activations: taken off at the end.
__device__ __forceinline__ int du2lo(uint32_t x, uint32_t w, int c) { int o; asm("dp2a.lo.s32.u32 %0, %1, %2, %3;" : "=r"(o) : "r"(x), "r"(w), "r"(c)); return o; }
__device__ __forceinline__ int du2hi(uint32_t x, uint32_t w, int c) { int o; asm("dp2a.hi.s32.u32 %0, %1, %2, %3;" : "=r"(o) : "r"(x), "r"(w), "r"(c)); return o; }
__device__ __forceinline__ uint32_t over4(const Tab4& t, uint32_t v) { return prmt(t.lo, t.hi, v) - prmt(t.lo, t.hi, v ^ 0x8888u) + 0x80808080u; }   // `bytes4` + 128
// up ? a : b, up being all ones or zero. In assembly: written as a choice, nvcc put the array that a and b come from into the card's memory
__device__ __forceinline__ uint32_t either(uint32_t up, uint32_t a, uint32_t b) { uint32_t o; asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(o) : "r"(up), "r"(a), "r"(b)); return o; }
template <int ROWS, int PARTS> struct Inner4 {
    uint4 w[2][2][4][ROWS / 4];     // [turn][16 columns][row % 4][row / 4]
    uint4 x[2][16 * PARTS][2][4];   // [turn][use][32 columns][q]: pairs of columns 4 q + i, 4 q + 16 + i, as a byte of codes has them
};
// the four values that a lane has of a tile (columns 4 lane + i), as pairs of f16: the list through `mine`, 128 words of the warp's own in shared memory, so that it leaves in one piece.
// Gives back the head: how many are not zero, and above that the largest of this lane's
__device__ __forceinline__ uint32_t list4(uint32_t* to, uint32_t* mine, uint32_t lo, uint32_t hi) {
    const uint32_t lane = threadIdx.x & 31u, below = (1u << lane) - 1u;
    const uint32_t v[4] = {lo & 0xffffu, lo >> 16, hi & 0xffffu, hi >> 16};
    uint32_t at = 0u, n = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t m = __ballot_sync(0xffffffffu, v[i] != 0u);
        at += __popc(m & below), n += __popc(m);
    }
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i)
        if (v[i]) mine[at++] = (4u * lane + i) << 24 | v[i];
    __syncwarp();
    uint2 o = ((const uint2*) mine)[lane];
    __syncwarp();
    if (n > 64u) o = make_uint2(lo, hi);
    if (n > 64u || 2u * lane < n) ((uint2*) to)[lane] = o;
    return n | max(max(v[0], v[1]), max(v[2], v[3])) << 16;
}
template <bool LISTS, int ROWS, int PARTS>
__global__ void __launch_bounds__(ROWS / 4 * PARTS, 512 / (ROWS / 4 * PARTS)) inner4_k(const uint8_t* __restrict__ pool, const Item* __restrict__ items, const int* __restrict__ uses, int base, const uint32_t* __restrict__ lat,
                                                                                    const int* __restrict__ ex, uint32_t* __restrict__ a) {
    constexpr int ff = 2048, steps = LAT / 32, L = ROWS / 4, THREADS = L * PARTS, OWN = 4 / PARTS, XS = 512 / ROWS;   // XS: eights of columns that a thread fetches of the activations
    __shared__ Inner4<ROWS, PARTS> sh;
    const Item it = items[blockIdx.y];
    const int id = threadIdx.x, part = id / L, pos = id % L, r0 = blockIdx.x * ROWS + 4 * pos;
    const uint8_t* e = pool + half_bytes(ff) * it.up;
    const uint2* tops = (const uint2*) (e + (size_t) ff * (LAT / 2));
    uint2 own[OWN];   // of the rows that this thread fetches
#pragma unroll
    for (int m = 0; m < OWN; ++m) own[m] = tops[blockIdx.x * ROWS + id + THREADS * m];
    constexpr int EACH = 8 / XS;   // threads that fetch one use
    const int mine = id / EACH, use = mine < it.n ? uses[it.first + mine] : -1, first = id >> 2 & 1;
    const uint2* xp = (const uint2*) (lat + (size_t) (max(use, 0) / TOP) * (LAT / 2)) + (XS == 1 ? 8 * first : 0) + (id & 3);
    const uint4* wp = (const uint4*) (e + (size_t) (blockIdx.x * ROWS + id) * (LAT / 2));
    char* const all = (char*) &sh;
    constexpr uint32_t X = sizeof(sh.w), WT = sizeof(sh.w[0]), XT = sizeof(sh.x[0]), WH = WT / 2, WR = WH / 4;
    uint4 wv[OWN][2];
    uint2 xv[XS][2] = {};
    int sum = 0;
    auto ask = [&]() {   // 64 columns
#pragma unroll
        for (int m = 0; m < OWN; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) wv[m][h] = wp[THREADS * m * (LAT / 32) + h];
#pragma unroll
        for (int h = 0; h < XS; ++h)
            if (use >= 0) xv[h][0] = xp[8 * h], xv[h][1] = xp[8 * h + 4];
        wp += 2, xp += 16;
    };
    auto codes = [&](int s, uint32_t turn) {   // 32 columns
        const int h = s & 1;
#pragma unroll
        for (int m = 0; m < OWN; ++m) {
            const Tab4 t = tab4((s < 12 ? own[m].x >> (8 + 2 * s) : own[m].y >> (2 * s - 24)) & 3u);
            const uint4 v = h ? wv[m][1] : wv[m][0];
            char* to = all + turn + WR * (id & 3) + 16 * ((id >> 2) + THREADS / 4 * m);
            *(uint4*) to = make_uint4(over4(t, v.x), over4(t, v.x >> 16), over4(t, v.y), over4(t, v.y >> 16));
            *(uint4*) (to + WH) = make_uint4(over4(t, v.z), over4(t, v.z >> 16), over4(t, v.w), over4(t, v.w >> 16));
        }
    };
    auto given = [&](uint32_t turn) {
        uint4 y[XS];
#pragma unroll
        for (int h = 0; h < XS; ++h) {
            const uint32_t p = ints(xv[h][0].x, .5f), q = ints(xv[h][1].x, .5f), v = ints(xv[h][0].y, .5f), w = ints(xv[h][1].y, .5f);
            y[h] = make_uint4(__byte_perm(p, q, 0x5410), __byte_perm(p, q, 0x7632), __byte_perm(v, w, 0x5410), __byte_perm(v, w, 0x7632));
            sum = dp2lo(p, 0x0101u, dp2lo(q, 0x0101u, dp2lo(v, 0x0101u, dp2lo(w, 0x0101u, sum))));
        }
        if (XS == 1) *(uint4*) (all + X + turn + 16 * id) = y[0];
        else {
            char* to = all + X + turn + 128 * mine + 16 * (id & 3);   // in this order the lanes that write do not meet in a bank
            *(uint4*) (to + 64 * first) = first ? y[XS - 1] : y[0];
            *(uint4*) (to + 64 * (first ^ 1)) = first ? y[0] : y[XS - 1];
        }
    };
    int c[4][US4] = {};
    ask(), codes(0, 0), given(0);
    __syncthreads();
    const bool on = US4 * part < it.n;   // an item may have fewer uses
    const uint32_t rl = 16 * pos, rx = X + 128 * US4 * part;
    for (int s = 0; s < steps; ++s) {
        const uint32_t wt = rl + (s & 1 ? WT : 0), xt = rx + (s >> 1 & 1 ? XT : 0) + (s & 1 ? 64 : 0);
#pragma unroll
        for (int g = 0; g < 4; ++g) {   // eight columns
            if (g == 1) {
                if (s + 1 < steps) codes(s + 1, s & 1 ? 0 : WT);
                if ((s & 1) && s + 1 < steps) given(s >> 1 & 1 ? 0 : XT);
            }
            if (g == 2 && !(s & 1) && s + 2 < steps) ask();
            if (!on) continue;
            uint2 b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) b[i] = *(const uint2*) (all + wt + WH * (g >> 1) + WR * i + 8 * (g & 1));
#pragma unroll
            for (int u = 0; u < US4; u += 2) {   // two uses at a time: sums that do not wait for each other
                const uint4 z[2] = {*(const uint4*) (all + xt + 128 * u + 16 * g), *(const uint4*) (all + xt + 128 * (u + 1) + 16 * g)};
#pragma unroll
                for (int l = 0; l < 4; ++l)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t y = l == 0 ? z[h].x : l == 1 ? z[h].y : l == 2 ? z[h].z : z[h].w;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t w = l < 2 ? b[i].x : b[i].y;
                            c[i][u + h] = l & 1 ? du2hi(y, w, c[i][u + h]) : du2lo(y, w, c[i][u + h]);
                        }
                    }
            }
        }
        __syncthreads();
    }
    // What each use needs, by the threads that fetched it: what the 128 have added, and its scale. Looked up by every thread for every use it took longer than a fifth of the products (UR5K-62).
    float pr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) pr[i] = pow2((int) (tops[r0 + i].x & 255u) - 130);
    const float scale = use >= 0 ? pow2(ex[use / TOP]) * (1.f / 72.f) : 0.f;
#pragma unroll
    for (int l = 1; l < EACH; l *= 2) sum += __shfl_xor_sync(0xffffffffu, sum, l);
    if (id % EACH == 0) ((uint2*) sh.x)[mine] = make_uint2((uint32_t) sum << 7, __float_as_uint(scale));
    __syncthreads();
    auto two_bits = [](uint32_t a, uint32_t b) { return __byte_perm(a, b, 0x7632) << 3; };
    uint32_t heads[US4] = {};
    const int lane = id & 31, tile = ROWS / TILE4 * blockIdx.x + (pos >> 5);
    uint32_t* const mylist = (uint32_t*) sh.w + 128 * (id >> 5);
    // Two uses a turn, the sums moved up behind them. Written out for all 16 it was 28 KB of code that every block ran once, and its warps waited for instructions half of the time
    constexpr int TAIL = 2;
#pragma unroll 1
    for (int u0 = 0; u0 < US4; u0 += TAIL) {
        uint32_t h[TAIL] = {};
#pragma unroll
        for (int j = 0; j < TAIL; ++j) {
            const int u = US4 * part + u0 + j;
            if (u >= it.n) continue;
            const uint2 f = ((const uint2*) sh.x)[u];
            const int off = (int) f.x;
            const float p = __uint_as_float(f.y);
            const uint2 v = make_uint2(two_bits(relu2_bits((float) (c[0][j] - off), pr[0], p), relu2_bits((float) (c[1][j] - off), pr[1], p)), two_bits(relu2_bits((float) (c[2][j] - off), pr[2], p), relu2_bits((float) (c[3][j] - off), pr[3], p)));
            if (LISTS) h[j] = list4(a + (size_t) (it.first - base + u) * ROOM4 + 64 * tile, mylist, v.x, v.y);
            else *(uint2*) (a + ((size_t) (it.first - base + u) * ff + r0) / 2) = v;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < US4 - TAIL; ++j) c[i][j] = c[i][j + TAIL];
#pragma unroll
        for (int j = 0; j < US4; ++j) heads[j] = j < US4 - TAIL ? heads[j + TAIL] : h[j - (US4 - TAIL)];
    }
    if (LISTS) {   // the largest of each use's: half of them to each half of the lanes, and so on; at the end two lanes have one use
#pragma unroll
        for (int l = 16, k = US4 / 2; k > 0; l /= 2, k /= 2)
#pragma unroll
            for (int u = 0; u < k; ++u) {
                const uint32_t up = lane & l ? ~0u : 0u;
                const uint32_t p = heads[u], q = heads[k + u];
                heads[u] = max(either(up, q, p), (uint32_t) __shfl_xor_sync(0xffffffffu, either(up, p, q), l));
            }
        const uint32_t h = max(heads[0], (uint32_t) __shfl_xor_sync(0xffffffffu, heads[0], 1));
        const int u = US4 * part + (lane >> 1);
        if (!(lane & 1) && u < it.n) a[(size_t) (it.first - base + u) * ROOM4 + HEAD4 + tile] = h;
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
