// UR5K-64: products with inputs of 8 bits instead of 16 on cards without tensor cores, by DP4A: four products and their sum in one instruction instead of DP2A's two. A little less exact, so an option
// (WM_NEMO_BYTES): the inputs then err about as much as the 8-bit weights do. Sums of 32 columns stay below 2^22 and become f32 without a conversion (`M15`). In nemo_chunk.cu's
// namespace, behind soft8.cuh and soft4.cuh, whose layouts and order of work these kernels have.
__device__ __forceinline__ int dp4(uint32_t x, uint32_t w, int c) { int o; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(o) : "r"(x), "r"(w), "r"(c)); return o; }
constexpr float M15 = 12582912.f;   // 1.5 * 2^23: an integer below 2^22 added to its bits is added to its value
// Rows of f16 in the order of `xat` as bytes, a scale per 32 columns: o [panel][32 columns][lane 4 g + q]: columns 8 q + 4 .. and 8 q ..; behind them (`bytes_by`) [panel][32 columns][8 rows] what one is worth.
// That has 20 bits, so that M15 times it is exact.
__device__ __forceinline__ size_t bytes_by(int k, int t) { return (size_t) ((t + 7) / 8) * k * 2; }   // words
__device__ __forceinline__ uint32_t four(uint32_t v, uint32_t w, float d) {
    auto at = [&](uint32_t x) { return __float_as_uint(fmaf(__uint_as_float((uint32_t) ((int32_t) x >> 3) & 0x8fffe000u), d, M15)); };
    return __byte_perm(__byte_perm(at(v << 16), at(v), 0x0040), __byte_perm(at(w << 16), at(w), 0x0040), 0x5410);
}
__global__ void __launch_bounds__(256) bytes_k(const uint4* __restrict__ x, int sx, uint2* __restrict__ o, int k, int t) {
    const int p = blockIdx.x, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3, steps = k / 32;
    float* f = (float*) ((uint32_t*) o + bytes_by(k, t)) + (size_t) p * steps * 8;
    for (int s = threadIdx.x >> 5; s < steps; s += 8) {
        const uint4 v = x[((size_t) p * sx + s) * 32 + lane];
        auto top = [](uint32_t a) { return max(a & 0x7fffu, a >> 16 & 0x7fffu); };
        uint32_t h = max(max(top(v.x), top(v.y)), max(top(v.z), top(v.w)));
        h = max(h, __shfl_xor_sync(0xffffffffu, h, 1));
        h = max(h, __shfl_xor_sync(0xffffffffu, h, 2));
        // 2^112 times too small, like the values. A row's largest is 2^14 or more: 32 columns below 2^-3 (f16 0x3000) are as good as zero, and what one of theirs is worth has to stay a normal number
        const float m = __uint_as_float(max(h, 0x3000u) << 13), one = __uint_as_float(__float_as_uint(m * (1.f / 127.f)) & ~15u), d = 1.f / one;
        o[((size_t) p * steps + s) * 32 + lane] = make_uint2(four(v.z, v.w, d), four(v.x, v.y, d));
        if (q == 0) f[s * 8 + g] = one * UP112;
    }
}
struct Turn4 {
    uint4 w[8][32], x[64][2];     // [e = 2 q + g % 2][lane, or lane ^ (q | 4 for an odd e)]; [activation row][16 columns]
    float4 sw[32], sx[32];        // scales: a thread's rows; two activation rows: what one is worth, and that -M15 times
};
static_assert(sizeof(Turn4) % 512 == 0, "tile4 counts on it");
struct Tile4 { Turn4 t[2]; };
// `tile8`; the second band of rows and the second panel of inputs a thread fetches are found from the first: with pointers of their own the loop kept registers in the card's memory
__device__ __forceinline__ void tile4(float (&c)[4][16], Tile4& sh, const Mat8& m, int band0, const uint2* __restrict__ x, const float* __restrict__ f, int k, int nb, int nx) {
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, g = lane >> 2, q = lane & 3, steps = k / 32;
    char* const all = (char*) &sh;
    constexpr uint32_t X = offsetof(Turn4, x), SW = offsetof(Turn4, sw), SX = offsetof(Turn4, sx);
    const bool scales = id < 64 && (id >> 3) < nb, rows2 = id < 32 && (id >> 2) < nx;
    const bool hw[2] = {2 * wid < nb, 2 * wid + 1 < nb}, hx[2] = {2 * wid < nx, 2 * wid + 1 < nx};
    const uint4* __restrict__ wp = m.w + (size_t) (band0 + 2 * wid) * steps * 32 + lane;
    const uint2* __restrict__ xp = x + (size_t) (2 * wid) * steps * 32 + lane;
    const uint16_t* __restrict__ sp = m.s + (size_t) (band0 + (id >> 3)) * 8 * steps + (size_t) (id & 7) * steps;
    const float2* __restrict__ fp = (const float2*) (f + (size_t) (id >> 2) * steps * 8 + 2 * (id & 3));
    uint4 wv[2] = {};
    uint2 xv[2] = {};
    uint32_t sv = 0;
    float2 fv = make_float2(0.f, 0.f);
    auto ask = [&]() {
        if (hw[0]) wv[0] = *wp;
        if (hx[0]) xv[0] = *xp;
        if (hw[1]) wv[1] = wp[(uint32_t) k];
        if (hx[1]) xv[1] = xp[(uint32_t) k];
        wp += 32, xp += 32;
        if (rows2) fv = *fp;
        if (scales) sv = *sp;
        fp += 4, ++sp;
    };
    uint32_t tw = (2 * q + (g & 1)) * 512 + (8 * wid + ((g >> 1) ^ (q | (g & 1) << 2))) * 16, tx = 512 * wid + 8 * lane, ts = 8 * id, tf = 16 * id, rl = 16 * lane, rx = 512 * wid, rs = 128 * wid;
    auto give = [&]() {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 a = wv[i];
            // a row's four columns a word: rows g and g + 8
            *(uint4*) (all + (tw ^ 64 * i)) = make_uint4(__byte_perm(a.x, a.y, 0x5410), __byte_perm(a.z, a.w, 0x5410), __byte_perm(a.x, a.y, 0x7632), __byte_perm(a.z, a.w, 0x7632));
            *(uint2*) (all + tx + X + 256 * i) = xv[i];
        }
        if (id < 32) *(float4*) (all + tf + SX) = make_float4(fv.x, -M15 * fv.x, fv.y, -M15 * fv.y);
        if (id < 64) *(float2*) (all + ts + SW) = scales ? make_float2(scale8(sv, m.base), scale8(sv >> 8, m.base)) : make_float2(0.f, 0.f);
    };
    uint32_t to = sizeof(Turn4);
    ask(), give();
    tw += to, tx += to, ts += to, tf += to;
    ask();
    __syncthreads();
    for (int s = steps; s > 0; --s) {
        uint4 v[4][2];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i >> 1][i & 1] = *(const uint4*) (all + (rl ^ 16 * (i >> 1 | (i & 1) << 2)) + 512 * i);
        const float4 d = *(const float4*) (all + rl + SW);
#pragma unroll
        for (int u4 = 0; u4 < 4; ++u4) {
            if (u4 == 3) {
                if (s > 1) give();
                tw -= to, tx -= to, ts -= to, tf -= to;
                if (s > 2) ask();
            }
#pragma unroll
            for (int u1 = 0; u1 < 4; u1 += 2) {
                constexpr int H = 2;
                const int u = 4 * u4 + u1;
                const float4 f2 = *(const float4*) (all + rs + SX + 8 * u);
                const float f[2] = {f2.x, f2.z}, e[2] = {f2.y, f2.w};
                int a[H][4];
#pragma unroll
                for (int i = 0; i < 4 * H; ++i) a[i >> 2][i & 3] = 0x4b400000;
#pragma unroll
                for (int j = 0; j < 2; ++j) {   // 16 columns
                    uint4 z[H];
#pragma unroll
                    for (int h = 0; h < H; ++h) z[h] = *(const uint4*) (all + rx + X + 32 * (u + h) + 16 * j);
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint4 &p = v[2 * j + (l >> 1)][0], &o = v[2 * j + (l >> 1)][1];
                        const uint32_t w4[4] = {l & 1 ? p.y : p.x, l & 1 ? p.w : p.z, l & 1 ? o.y : o.x, l & 1 ? o.w : o.z};
#pragma unroll
                        for (int h = 0; h < H; ++h) {
                            const uint32_t y = l == 0 ? z[h].y : l == 1 ? z[h].x : l == 2 ? z[h].w : z[h].z;   // next to its place: never in the register bank of the weights
#pragma unroll
                            for (int r = 0; r < 4; ++r) a[h][r] = dp4(y, w4[r], a[h][r]);
                        }
                    }
                }
#pragma unroll
                for (int h = 0; h < H; ++h) {
                    auto at = [&](int r) { return fmaf(__int_as_float(a[h][r]), f[h], e[h]); };
                    c[0][u + h] = fmaf(at(0), d.x, c[0][u + h]), c[1][u + h] = fmaf(at(1), d.y, c[1][u + h]);
                    c[2][u + h] = fmaf(at(2), d.z, c[2][u + h]), c[3][u + h] = fmaf(at(3), d.w, c[3][u + h]);
                }
            }
        }
        rl += to, rx += to, rs += to, to = 0u - to;
        __syncthreads();
    }
}
// `mm8_k`; x: from `bytes_k`
__global__ void __launch_bounds__(128, 3) mm4_k(const Mat8 m, const uint2* __restrict__ x, const int* __restrict__ ex, float* __restrict__ y, int ldy, int rows, int k, int t, int round) {
    __shared__ Tile4 sh;
    const int b0 = blockIdx.y * 8, n0 = blockIdx.x * 8, lane = threadIdx.x & 31, r0 = (b0 + (lane >> 2)) * 16 + 2 * (lane & 3), u0 = n0 * 8 + (threadIdx.x >> 5) * 16;
    float c[4][16] = {};
    tile4(c, sh, m, b0, x + (size_t) n0 * k, (const float*) ((const uint32_t*) x + bytes_by(k, t)) + (size_t) n0 * k / 4, k, (rows + 15) / 16 - b0, (t + 7) / 8 - n0);
#pragma unroll
    for (int u = 0; u < 16; ++u) {
        if (u0 + u >= t) continue;
        const float e = pow2(ex ? ex[u0 + u] : -6);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = r0 + (i >> 1) + 8 * (i & 1);
            if (r < rows) y[(size_t) (u0 + u) * ldy + r] = round ? bf(c[i][u] * e) : c[i][u] * e;
        }
    }
}
struct Half4 { Mat8 m; const uint2* x; const int* ex; };
// `mul16_8_k`
__global__ void __launch_bounds__(128, 3) mul16_4_k(const Half4 h0, const Half4 h1, uint4* __restrict__ y, int sy, int rows, int k, int t, int square) {
    __shared__ Tile4 sh;
    const int b0 = blockIdx.y * 8, n0 = blockIdx.x * 8, lane = threadIdx.x & 31, r0 = (b0 + (lane >> 2)) * 16 + 2 * (lane & 3), u0 = n0 * 8 + (threadIdx.x >> 5) * 16;
    float c[4][16] = {};
    auto pass = [&](const Half4& h) { tile4(c, sh, h.m, b0, h.x + (size_t) n0 * k, (const float*) ((const uint32_t*) h.x + bytes_by(k, t)) + (size_t) n0 * k / 4, k, (rows + 15) / 16 - b0, (t + 7) / 8 - n0); };
    auto scale = [&](const int* ex, int u) { return ex ? (u < t ? ex[u] : 0) : -6; };
    const bool both = h1.x != nullptr;
    pass(h0);
    if (both) {
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            const float d = pow2(scale(h0.ex, u0 + u) - scale(h1.ex, u0 + u));
#pragma unroll
            for (int i = 0; i < 4; ++i) c[i][u] *= d;
        }
        pass(h1);
    }
    if (r0 >= rows) return;
#pragma unroll
    for (int u = 0; u < 16; ++u) {
        if (u0 + u >= (t + 7) / 8 * 8) continue;
        const float e = pow2(scale(both ? h1.ex : h0.ex, u0 + u));
        uint32_t v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float z = bf(c[i][u] * e);
            if (square) {
                const float a = z > 0.f ? 16.f * tanhf(z * 0.0625f) : 0.f;
                v[i] = __half_as_ushort(__float2half_rn(bf(a * a) * 64.f));
            } else {
                v[i] = __float_as_uint(z) >> 16;
            }
        }
        // `xat` with sy steps: columns r0, r0 + 1 are one word, those 8 further on the next
        uint32_t* o = (uint32_t*) (y + ((size_t) ((u0 + u) / 8) * sy + r0 / 32) * 32 + (u0 + u) % 8 * 4 + r0 % 8 / 2) + r0 % 32 / 8;
        o[0] = v[0] | v[2] << 16, o[1] = v[1] | v[3] << 16;
    }
}
__device__ __forceinline__ int du4(uint32_t x, uint32_t w, int c) { int o; asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(o) : "r"(x), "r"(w), "r"(c)); return o; }
template <int ROWS, int PARTS> struct Inner4b {
    uint4 w[2][2][4][ROWS / 4];     // [turn][16 columns][row % 4][row / 4]
    uint2 x[2][16 * PARTS][2][4];   // [turn][use][32 columns][q]: pairs of columns 4 q + i, 4 q + 16 + i, as a byte of codes has them
};
// `inner4_k`; one [row]: what one is worth, a 127th of the largest input (`lat_k`). A word of an expert's codes has columns c, c + 16, c + 1, c + 17
template <bool LISTS, int ROWS, int PARTS>
__global__ void __launch_bounds__(ROWS / 4 * PARTS, 512 / (ROWS / 4 * PARTS)) inner4b_k(const uint8_t* __restrict__ pool, const Item* __restrict__ items, const int* __restrict__ uses, int base, const uint32_t* __restrict__ lat,
                                                                                    const int* __restrict__ ex, const float* __restrict__ one, uint32_t* __restrict__ a) {
    constexpr int ff = 2048, steps = LAT / 32, L = ROWS / 4, THREADS = L * PARTS, OWN = 4 / PARTS, XS = 512 / ROWS;   // XS: eights of columns that a thread fetches of the activations
    __shared__ Inner4b<ROWS, PARTS> sh;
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
    const float worth = use >= 0 ? one[use / TOP] : 1.f, to_byte = UP112 / worth;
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
        uint2 y[XS];
        auto at = [&](uint32_t v) { return __float_as_uint(fmaf(__uint_as_float((uint32_t) ((int32_t) v >> 3) & 0x8fffe000u), to_byte, M15)); };
        // columns c, c + 16, c + 1, c + 17 of both words
        auto bytes = [&](uint32_t p, uint32_t q) { return __byte_perm(__byte_perm(at(p << 16), at(q << 16), 0x0040), __byte_perm(at(p), at(q), 0x0040), 0x5410); };
#pragma unroll
        for (int h = 0; h < XS; ++h) {
            y[h] = make_uint2(bytes(xv[h][0].x, xv[h][1].x), bytes(xv[h][0].y, xv[h][1].y));
            sum = dp4(y[h].x, 0x01010101u, dp4(y[h].y, 0x01010101u, sum));
        }
        if (XS == 1) *(uint2*) (all + X + turn + 8 * id) = y[0];
        else {
            char* to = all + X + turn + 64 * mine + 8 * (id & 3);
            *(uint2*) to = y[0], *(uint2*) (to + 32) = y[XS - 1];
        }
    };
    int c[4][US4] = {};
    ask(), codes(0, 0), given(0);
    __syncthreads();
    const bool on = US4 * part < it.n;   // an item may have fewer uses
    const uint32_t rl = 16 * pos, rx = X + 64 * US4 * part;
    for (int s = 0; s < steps; ++s) {
        const uint32_t wt = rl + (s & 1 ? WT : 0), xt = rx + (s >> 1 & 1 ? XT : 0) + (s & 1 ? 32 : 0);
#pragma unroll
        for (int g = 0; g < 2; ++g) {   // 16 columns
            if (g == 0) {
                if (s + 1 < steps) codes(s + 1, s & 1 ? 0 : WT);
                if ((s & 1) && s + 1 < steps) given(s >> 1 & 1 ? 0 : XT);
            }
            if (g == 1 && !(s & 1) && s + 2 < steps) ask();
            if (!on) continue;
            uint4 b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) b[i] = *(const uint4*) (all + wt + WH * g + WR * i);
#pragma unroll
            for (int u = 0; u < US4; u += 2) {   // two uses at a time: sums that do not wait for each other
                const uint4 z[2] = {*(const uint4*) (all + xt + 64 * u + 16 * g), *(const uint4*) (all + xt + 64 * (u + 1) + 16 * g)};
#pragma unroll
                for (int l = 0; l < 4; ++l)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t y = l == 0 ? z[h].x : l == 1 ? z[h].y : l == 2 ? z[h].z : z[h].w;
#pragma unroll
                        for (int i = 0; i < 4; ++i) c[i][u + h] = du4(y, l == 0 ? b[i].x : l == 1 ? b[i].y : l == 2 ? b[i].z : b[i].w, c[i][u + h]);
                    }
            }
        }
        __syncthreads();
    }
    // What each use needs, by the threads that fetched it: what the 128 have added, and its scale. Looked up by every thread for every use it took longer than a fifth of the products (UR5K-62).
    float pr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) pr[i] = pow2((int) (tops[r0 + i].x & 255u) - 130);
    const float scale = use >= 0 ? pow2(ex[use / TOP]) * (1.f / 144.f) * worth : 0.f;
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
