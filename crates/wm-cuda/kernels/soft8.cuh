// UR5K-50: products with 8-bit matrices (`pack8` in src/nemo.rs) on cards without tensor cores, by DP2A: two products of 16 by 8 bits and their sum in one instruction, as fast as one
// multiply-add of f32 (P5000: 3.55 a cycle and SM of both). The weights are those the tensor cores get; the activations have 15 bits below the largest of their 32 columns instead of f16's 11.
// Sums over 32 columns are exact integers, then f32. Included in nemo_chunk.cu's namespace, behind soft.cuh.
#include "codes4.cuh"
// The words of the matrix are `pack8`'s, each made ready when it is loaded (`Mat::new8`): signed bytes, row g's (low half) and row g + 8's for two neighbouring columns.
// both f16 of a word times d 2^-112, as rounded 16-bit integers
__device__ __forceinline__ uint32_t fixed(uint32_t v, float d) {
    const float a = __uint_as_float((uint32_t) ((int32_t) (v << 16) >> 3) & 0x8fffe000u), b = __uint_as_float((uint32_t) ((int32_t) v >> 3) & 0x8fffe000u);
    return __byte_perm(__float_as_uint(fmaf(a, d, 12582912.f)), __float_as_uint(fmaf(b, d, 12582912.f)), 0x5410);
}
__device__ __forceinline__ uint4 fixed(const uint4& v, float d) { return make_uint4(fixed(v.x, d), fixed(v.y, d), fixed(v.z, d), fixed(v.w, d)); }
struct Mat8 { const uint4* w; const uint16_t* s; uint32_t base; };
// Rows of f16 in the order of `xat` for these products, once instead of in every block: o the same words as 16-bit integers, behind them (`fixed_by`) [panel][32 columns][8 rows] what one is worth.
// sx: steps from one panel of x to the next; those of o are k / 32.
__device__ __forceinline__ size_t fixed_by(int k, int t) { return (size_t) ((t + 7) / 8) * k * 4; }   // words
__global__ void __launch_bounds__(256) fixed_k(const uint4* __restrict__ x, int sx, uint4* __restrict__ o, int k, int t) {
    const int p = blockIdx.x, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3, steps = k / 32;
    float* f = (float*) ((uint32_t*) o + fixed_by(k, t)) + (size_t) p * steps * 8;
    for (int s = threadIdx.x >> 5; s < steps; s += 8) {
        const uint4 v = x[((size_t) p * sx + s) * 32 + lane];
        // the largest of the row's 32 columns to 2^14 .. 2^15, but no more than 2^15 times itself
        uint32_t h = max(max(max(v.x & 0x7c00u, v.x >> 16 & 0x7c00u), max(v.y & 0x7c00u, v.y >> 16 & 0x7c00u)), max(max(v.z & 0x7c00u, v.z >> 16 & 0x7c00u), max(v.w & 0x7c00u, v.w >> 16 & 0x7c00u)));
        h = max(h, __shfl_xor_sync(0xffffffffu, h, 1));
        h = max(h, __shfl_xor_sync(0xffffffffu, h, 2));
        const int up = min(29 - (int) (h >> 10), 15);   // f16 exponent 29: 2^14
        const uint4 z = fixed(v, __int_as_float((up + 112 + 127) << 23));
        o[((size_t) p * steps + s) * 32 + lane] = make_uint4(z.z, z.w, z.x, z.y);   // two places on: `tile8`
        if (q == 0) f[s * 8 + g] = __int_as_float((127 - up) << 23);
    }
}
// c [row][activation row] += W x for a block's 128 rows of W and 64 of x; a thread has rows 16 (lane / 4) + g, g + 8, g + 1, g + 9 with g = 2 (lane % 4), and 16 activation rows by warp.
// Two buffers in turn, one meeting of the threads a step. x: from `fixed_k`, f: its scales, both at the block's first panel. What the next step needs is asked for in the last quarter of a
// step and handed over in the middle of the next: at its end it kept 16 registers from the compiler all the time, and the threads waited at the meeting for each other's stores (UR5K-62).
// Every address is a register that moves on by a step, or to the other buffer and back: worked out anew they were a tenth of all instructions.
struct Turn8 {
    uint4 w[8][32], x[64][4];     // [e = 2 q + g % 2][lane, or lane ^ (q | 4 for an odd e): so the lanes that write do not meet in a bank]; [activation row][q]
    float4 sw[32], sx[32];        // scales: a thread's rows; four activation rows (16)
};
static_assert(sizeof(Turn8) % 512 == 0, "tile8 counts on it");
struct Tile8 { Turn8 t[2]; };
__device__ __forceinline__ void tile8(float (&c)[4][16], Tile8& sh, const Mat8& m, int band0, const uint4* __restrict__ x, const float* __restrict__ f, int k, int nb, int nx) {
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, g = lane >> 2, q = lane & 3, steps = k / 32;
    char* const all = (char*) &sh;
    constexpr uint32_t X = offsetof(Turn8, x), SW = offsetof(Turn8, sw), SX = offsetof(Turn8, sx);
    const bool scales = id < 64 && (id >> 3) < nb, rows4 = id < 16 && (id >> 1) < nx;
    const bool hw[2] = {2 * wid < nb, 2 * wid + 1 < nb}, hx[2] = {2 * wid < nx, 2 * wid + 1 < nx};
    const uint4* __restrict__ wp[2] = {m.w + (size_t) (band0 + 2 * wid) * steps * 32 + lane, m.w + (size_t) (band0 + 2 * wid + 1) * steps * 32 + lane};
    const uint4* __restrict__ xp[2] = {x + (size_t) (2 * wid) * steps * 32 + lane, x + (size_t) (2 * wid + 1) * steps * 32 + lane};
    const uint16_t* __restrict__ sp = m.s + (size_t) (band0 + (id >> 3)) * 8 * steps + (id & 7) * steps;
    const float4* __restrict__ fp = (const float4*) f + (size_t) (id >> 1) * steps * 2 + (id & 1);
    uint4 wv[2] = {}, xv[2] = {};
    float4 fv = make_float4(0.f, 0.f, 0.f, 0.f);
    uint32_t sv = 0;
    auto ask = [&]() {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (hw[i]) wv[i] = *wp[i];
            if (hx[i]) xv[i] = *xp[i];
            wp[i] += 32, xp[i] += 32;
        }
        if (rows4) fv = *fp;
        if (scales) sv = *sp;
        fp += 2, ++sp;
    };
    // where this thread writes and reads
    uint32_t tw = (2 * q + (g & 1)) * 512 + (8 * wid + ((g >> 1) ^ (q | (g & 1) << 2))) * 16, tx = 1024 * wid + 16 * lane, ts = 8 * id, tf = 16 * id, rl = 16 * lane, rx = 1024 * wid, rs = 64 * wid;
    auto give = [&]() {
#pragma unroll
        for (int i = 0; i < 2; ++i) *(uint4*) (all + (tw ^ 64 * i)) = wv[i], *(uint4*) (all + tx + X + 512 * i) = xv[i];
        if (id < 16) *(float4*) (all + tf + SX) = fv;
        if (id < 64) *(float2*) (all + ts + SW) = scales ? make_float2(scale8(sv, m.base), scale8(sv >> 8, m.base)) : make_float2(0.f, 0.f);
    };
    uint32_t to = sizeof(Turn8);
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
            if (u4 == 2) {
                if (s > 1) give();
                tw -= to, tx -= to, ts -= to, tf -= to;
            }
            if (u4 == 3 && s > 2) ask();
            const float4 f4 = *(const float4*) (all + rs + SX + 16 * u4);
            const float f[4] = {f4.x, f4.y, f4.z, f4.w};
#pragma unroll
            for (int u1 = 0; u1 < 4; u1 += 2) {
                constexpr int H = 2;
                const int u = 4 * u4 + u1;
                int a[H][4] = {};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t p[2][4] = {{v[j][0].x, v[j][0].y, v[j][0].z, v[j][0].w}, {v[j][1].x, v[j][1].y, v[j][1].z, v[j][1].w}};
                    uint4 z[H];
#pragma unroll
                    for (int h = 0; h < H; ++h) z[h] = *(const uint4*) (all + rx + X + 64 * (u + h) + 16 * j);
#pragma unroll
                    for (int l = 0; l < 4; ++l)
#pragma unroll
                        for (int h = 0; h < H; ++h) {
                            const uint32_t y = l == 0 ? z[h].z : l == 1 ? z[h].w : l == 2 ? z[h].x : z[h].y;   // two places on: never in the register bank of the weights' word
                            a[h][0] = dp2lo(y, p[0][l], a[h][0]), a[h][1] = dp2hi(y, p[0][l], a[h][1]), a[h][2] = dp2lo(y, p[1][l], a[h][2]), a[h][3] = dp2hi(y, p[1][l], a[h][3]);
                        }
                }
#pragma unroll
                for (int h = 0; h < H; ++h) {
                    c[0][u + h] = fmaf((float) a[h][0] * f[u1 + h], d.x, c[0][u + h]), c[1][u + h] = fmaf((float) a[h][1] * f[u1 + h], d.y, c[1][u + h]);
                    c[2][u + h] = fmaf((float) a[h][2] * f[u1 + h], d.z, c[2][u + h]), c[3][u + h] = fmaf((float) a[h][3] * f[u1 + h], d.w, c[3][u + h]);
                }
            }
        }
        rl += to, rx += to, rs += to, to = 0u - to;
        __syncthreads();
    }
}
// `mm_k`; x: from `fixed_k`
__global__ void __launch_bounds__(128, 3) mm8_k(const Mat8 m, const uint4* __restrict__ x, const int* __restrict__ ex, float* __restrict__ y, int ldy, int rows, int k, int t, int round) {
    __shared__ Tile8 sh;
    const int b0 = blockIdx.y * 8, n0 = blockIdx.x * 8, lane = threadIdx.x & 31, r0 = (b0 + (lane >> 2)) * 16 + 2 * (lane & 3), u0 = n0 * 8 + (threadIdx.x >> 5) * 16;
    float c[4][16] = {};
    tile8(c, sh, m, b0, x + (size_t) n0 * k, (const float*) ((const uint32_t*) x + fixed_by(k, t)) + (size_t) n0 * k / 4, k, (rows + 15) / 16 - b0, (t + 7) / 8 - n0);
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
struct Half8 { Mat8 m; const uint4* x; const int* ex; };
// `mul16_k`
__global__ void __launch_bounds__(128, 3) mul16_8_k(const Half8 h0, const Half8 h1, uint4* __restrict__ y, int sy, int rows, int k, int t, int square) {
    __shared__ Tile8 sh;
    const int b0 = blockIdx.y * 8, n0 = blockIdx.x * 8, lane = threadIdx.x & 31, r0 = (b0 + (lane >> 2)) * 16 + 2 * (lane & 3), u0 = n0 * 8 + (threadIdx.x >> 5) * 16;
    float c[4][16] = {};
    auto pass = [&](const Half8& h) { tile8(c, sh, h.m, b0, h.x + (size_t) n0 * k, (const float*) ((const uint32_t*) h.x + fixed_by(k, t)) + (size_t) n0 * k / 4, k, (rows + 15) / 16 - b0, (t + 7) / 8 - n0); };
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
// `mul8_k`: rows from .. from + T - 1 of the inputs (in8.cuh) through one or two matrices. A block has 32 rows of a matrix, a warp an eighth of the columns of 16 of them. Reading the
// matrix is all that counts here. A thread asks for its next weights before it multiplies those it has, and a block goes on with the next rows of a large matrix (`many` times 32): its
// inputs are there already (UR5K-57).
template <int T, int K>
__global__ void __launch_bounds__(512, 2) mul8_soft_k(By8 a, By8 second, const uint4* __restrict__ x, const float* __restrict__ e, int k, int from, int many) {
    constexpr int S = 8;
    __shared__ uint4 xs[T][K / 8];
    __shared__ float sx[T][K / 32], red[S][32][T];   // [warp of a band][row]
    const int id = threadIdx.x, lane = id & 31, part = id >> 5 & 7, G = k / 32, q = lane & 3, g = lane >> 2;
    int b = blockIdx.x * many;
    if (b * 32 >= a.rows) b -= (a.rows + 32 * many - 1) / (32 * many) * many, a = second;
    // whole pairs of groups: their scales are one word
    const int c0 = G / 2 * part / S * 2, c1 = G / 2 * (part + 1) / S * 2, first = 2 * b + (id >> 8);
    uint4 v[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
    uint32_t h = 0;
    auto ask = [&](int band, int c) {
        if (band * 16 >= a.rows) return;
        const uint4* __restrict__ w = a.w + ((size_t) band * G + c) * 32 + lane;
        v[0] = w[0], v[1] = w[32], h = *(const uint32_t*) (a.s + (size_t) band * 8 * G + g * G + c);
    };
    ask(first, c0);
#pragma unroll
    for (int r = 0; r < T; ++r) {
        const int row = from + r, p = row / 8, i = row % 8;
        for (int j = id; j < 4 * G; j += 512) xs[r][j] = fixed(x[((size_t) (p * G + j / 4) * 8 + i) * 4 + j % 4], __uint_as_float((111 + 127) << 23));   // half of it: 2^15 does not fit
        for (int j = id; j < G; j += 512) sx[r][j] = e[((size_t) (p * G + j) * 4 + i / 2) * 4 + i % 2];
    }
    __syncthreads();
    for (int n = 0; n < many; ++n) {
        const int band = first + 2 * n, y0 = (b + n) * 32 + lane;
        if ((b + n) * 32 >= a.rows) return;
        const bool here = band * 16 < a.rows;
        float o[T][2] = {};
        for (int c = c0; c < c1; c += 2) {
            const uint4 now[2] = {v[0], v[1]};
            const uint32_t s = h;
            const bool last = c + 2 >= c1;
            if (!last || n + 1 < many) ask(last ? band + 2 : band, last ? c0 : c + 2);
            if (!here) continue;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4 u = now[i];
                const float s0 = scale8(s >> 16 * i, a.base), s1 = scale8(s >> (16 * i + 8), a.base);
#pragma unroll
                for (int r = 0; r < T; ++r) {
                    const uint4 z = xs[r][(c + i) * 4 + q];
                    const float f = sx[r][c + i];
                    const int l = dp2lo(z.w, u.w, dp2lo(z.z, u.z, dp2lo(z.y, u.y, dp2lo(z.x, u.x, 0)))), m = dp2hi(z.w, u.w, dp2hi(z.z, u.z, dp2hi(z.y, u.y, dp2hi(z.x, u.x, 0))));
                    o[r][0] = fmaf((float) l * f, s0, o[r][0]), o[r][1] = fmaf((float) m * f, s1, o[r][1]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 2 * T; ++i) {
            float& w = o[i >> 1][i & 1];
            w += __shfl_xor_sync(0xffffffffu, w, 1);
            w += __shfl_xor_sync(0xffffffffu, w, 2);
        }
        if (n) __syncthreads();   // the last band's sums are read
        if (q < 2)
#pragma unroll
            for (int r = 0; r < T; ++r) red[part][(id >> 8) * 16 + 8 * q + g][r] = o[r][q];
        __syncthreads();
        const int r = id >> 5;
        if (r < T && y0 < a.rows) {
            float w = 0.f;
#pragma unroll
            for (int p = 0; p < S; ++p) w += red[p][lane][r];
            w *= 2.f;
            a.y[(size_t) (from + r) * a.rows + y0] = a.round ? bf(w) : w;
        }
    }
}
// four rows of 6144 columns: they take all of a block's shared memory
__global__ void __launch_bounds__(512) mul8_wide_k(By8 a, By8 second, const uint4* __restrict__ x, const float* __restrict__ e, int k, int from) {
    constexpr int S = 8, T = 4, K = 6144;
    __shared__ uint4 xs[T][K / 8];
    float(*red)[32][T] = (float(*)[32][T]) xs;   // [warp of a band][row]: when all have read their inputs
    const int id = threadIdx.x, lane = id & 31, part = id >> 5 & 7, G = k / 32, q = lane & 3, g = lane >> 2;
    int b = blockIdx.x;
    if (b * 32 >= a.rows) b -= (a.rows + 31) / 32, a = second;
    const int band = 2 * b + (id >> 8);
#pragma unroll
    for (int r = 0; r < T; ++r) {
        const int row = from + r, p = row / 8, i = row % 8;
        for (int j = id; j < 4 * G; j += 512) xs[r][j] = fixed(x[((size_t) (p * G + j / 4) * 8 + i) * 4 + j % 4], __uint_as_float((111 + 127) << 23));   // half of it: 2^15 does not fit
    }
    __syncthreads();
    const bool here = band * 16 < a.rows;
    float o[T][2] = {};
    if (here) {
        const uint4* __restrict__ w = a.w + (size_t) band * G * 32 + lane;
        const uint16_t* __restrict__ s = a.s + (size_t) band * 8 * G + g * G;
        // whole pairs of groups: their scales are one word
        const int c0 = G / 2 * part / S * 2, c1 = G / 2 * (part + 1) / S * 2;
        for (int c = c0; c < c1; c += 2) {
            const uint4 v[2] = {w[(size_t) c * 32], w[(size_t) (c + 1) * 32]};
            const uint32_t h = *(const uint32_t*) (s + c);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4 u = v[i];
                const float s0 = scale8(h >> 16 * i, a.base), s1 = scale8(h >> (16 * i + 8), a.base);
#pragma unroll
                for (int r = 0; r < T; ++r) {
                    const uint4 z = xs[r][(c + i) * 4 + q];
                    const int row = from + r;
                    const float f = e[((size_t) (row / 8 * G + c + i) * 4 + row % 8 / 2) * 4 + row % 2];
                    const int l = dp2lo(z.w, u.w, dp2lo(z.z, u.z, dp2lo(z.y, u.y, dp2lo(z.x, u.x, 0)))), m = dp2hi(z.w, u.w, dp2hi(z.z, u.z, dp2hi(z.y, u.y, dp2hi(z.x, u.x, 0))));
                    o[r][0] = fmaf((float) l * f, s0, o[r][0]), o[r][1] = fmaf((float) m * f, s1, o[r][1]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2 * T; ++i) {
        float& v = o[i >> 1][i & 1];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
    }
    __syncthreads();
    if (q < 2)
#pragma unroll
        for (int r = 0; r < T; ++r) red[part][(id >> 8) * 16 + 8 * q + g][r] = o[r][q];
    __syncthreads();
    const int r = id >> 5, y0 = b * 32 + lane;
    if (r >= T || y0 >= a.rows) return;
    float v = 0.f;
#pragma unroll
    for (int p = 0; p < S; ++p) v += red[p][lane][r];
    v *= 2.f;
    a.y[(size_t) (from + r) * a.rows + y0] = a.round ? bf(v) : v;
}
