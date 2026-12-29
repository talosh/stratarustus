// UR5K-59: attention of a window's few rows deep in a conversation, on cards without tensor cores. `iscore_k` reads all keys for every row, `select_k` goes six times over all scores four bytes
// at a time on one SM, `avalue_k` reads the chosen values again for every head. Here the rows share the keys, the heads the values, and the choice (the same one) needs fewer and wider looks.
#pragma once
// `iscore_k` for rows from .. from + T - 1 at once; a block has 128 keys
template <int T>
__global__ void __launch_bounds__(256) iscores_k(const float* __restrict__ q, const float* __restrict__ w, const uint16_t* __restrict__ keys, float* __restrict__ score, int stride, const int* __restrict__ at, int from) {
    constexpr int G = 4;
    __shared__ __align__(16) uint16_t qs[T][IH][ID];
    const int pos = *at + from, id = threadIdx.x, p0 = blockIdx.x * 32 * G + (id >> 3), l = id & 7;   // 8 threads a key
    if ((int) blockIdx.x * 32 * G > pos + T - 1) return;
    uint4 v[2];
    auto ask = [&](int g) {
        if (p0 + 32 * g > pos + T - 1) return;
        const uint4* k = (const uint4*) keys + (size_t) (p0 + 32 * g) * (ID / 8) + l;
        v[0] = k[0], v[1] = k[8];
    };
    v[0] = v[1] = make_uint4(0, 0, 0, 0);
    ask(0);
    for (int i = id; i < T * IH * ID; i += 256) (&qs[0][0][0])[i] = (uint16_t) hi16(q[(size_t) from * IH * ID + i]);   // they are BF16 (`enter_k`)
    float wt[T][IH];
#pragma unroll
    for (int r = 0; r < T; ++r)
#pragma unroll
        for (int h = 0; h < IH; ++h) wt[r][h] = w[(from + r) * IH + h] * 0.044194173824159216f;
    __syncthreads();
    for (int g = 0; g < G; ++g) {
        const uint4 u[2] = {v[0], v[1]};
        if (g + 1 < G) ask(g + 1);
        float x[2][8];
#pragma unroll
        for (int j = 0; j < 2; ++j) x[j][0] = lo(u[j].x), x[j][1] = up(u[j].x), x[j][2] = lo(u[j].y), x[j][3] = up(u[j].y), x[j][4] = lo(u[j].z), x[j][5] = up(u[j].z), x[j][6] = lo(u[j].w), x[j][7] = up(u[j].w);
#pragma unroll
        for (int r = 0; r < T; ++r) {
            float s = 0.f;
#pragma unroll
            for (int h = 0; h < IH; ++h) {
                float a = 0.f;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint4 y = *(const uint4*) &qs[r][h][(l + 8 * j) * 8];
                    a = fmaf(x[j][0], lo(y.x), fmaf(x[j][1], up(y.x), fmaf(x[j][2], lo(y.y), fmaf(x[j][3], up(y.y), fmaf(x[j][4], lo(y.z), fmaf(x[j][5], up(y.z), fmaf(x[j][6], lo(y.w), fmaf(x[j][7], up(y.w), a))))))));
                }
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                s = fmaf(wt[r][h], fmaxf(a, 0.f), s);
            }
            const int p = p0 + 32 * g;
            if (l == 0 && p <= pos + r) score[(size_t) (from + r) * stride + p] = s;
        }
    }
}
// In the block's first warp: of `groups` x 32 counts the highest place whose counts from there on reach `rem`; rem: what is left of it for that place
__device__ __forceinline__ int reach(const uint32_t* hist, int groups, uint32_t& rem) {
    const int lane = threadIdx.x & 31;
    auto suffix = [&](uint32_t v) {
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t n = __shfl_down_sync(0xffffffffu, v, o);
            v += lane + o < 32 ? n : 0u;
        }
        return v;
    };
    uint32_t sum = 0;
    if (lane < groups)
#pragma unroll 4
        for (int i = 0; i < 32; ++i) sum += hist[32 * lane + i];
    int at = 0;
#pragma unroll 1
    for (int level = 0; level < 2; ++level) {
        const uint32_t from = suffix(sum), m = __ballot_sync(0xffffffffu, from >= rem);
        const int l = 31 - __clz(m | 1u);
        rem -= __shfl_sync(0xffffffffu, from - sum, l);
        at = 32 * at + l;
        if (level == 0) sum = hist[32 * l + lane];
    }
    return at;
}
// `select_k` with the same result. The scores are counted in 1,024 equal steps up to the largest; only those in the step where the count reaches k are ranked exactly.
__global__ void __launch_bounds__(1024) select_wide_k(const float* __restrict__ score, int stride, int* __restrict__ sel, const int* __restrict__ at, int k) {
    constexpr int BINS = 1024, SOME = 4096, A = 4;
    __shared__ uint32_t hist[BINS], some[SOME], found, th_, left_;
    __shared__ int cnt[1024];
    __shared__ float top[32];
    const int pos = *at, t = blockIdx.x, n = pos + t + 1, id = threadIdx.x, lane = id & 31, wid = id >> 5, n4 = (n + 3) / 4;
    int* out = sel + (size_t) t * k;
    if (n <= k) {
        for (int i = id; i < n; i += 1024) out[i] = i;
        return;
    }
    const float4* s4 = (const float4*) (score + (size_t) t * stride);
    // f(score, position) for vectors first, first + step ..: A of them on their way at a time
    auto each = [&](int first, int step, int end, auto f) {
#pragma unroll 1
        for (int i = first; i < end; i += A * step) {
            float4 v[A];
#pragma unroll
            for (int j = 0; j < A; ++j)
                if (i + j * step < end) v[j] = s4[i + j * step];
#pragma unroll
            for (int j = 0; j < A; ++j) {
                const int p = 4 * (i + j * step);
                if (i + j * step >= end || p >= n) break;
                f(v[j].x, p);
                if (p + 1 < n) f(v[j].y, p + 1);
                if (p + 2 < n) f(v[j].z, p + 2);
                if (p + 3 < n) f(v[j].w, p + 3);
            }
        }
    };
    hist[id] = 0;
    if (id == 0) found = 0;
    float m = 0.f;
    each(id, 1024, n4, [&](float v, int) { m = fmaxf(m, v); });
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) top[wid] = m;
    __syncthreads();
    m = top[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float f = m > 1e-30f ? (BINS - 1) / m : 0.f;
    auto bin = [&](float v) { return v > 0.f ? min((int) (v * f), BINS - 1) : 0; };   // never falls while v rises
    each(id, 1024, n4, [&](float v, int) { atomicAdd(&hist[bin(v)], 1u); });
    __syncthreads();
    uint32_t rem = k;
    int b = 0;
    if (wid == 0) {
        b = reach(hist, BINS / 32, rem);
        if (lane == 0) th_ = b, left_ = rem;
    }
    __syncthreads();
    b = th_, rem = left_;
    const uint32_t many = hist[b];
    __syncthreads();
    uint32_t th = 0;
    // the rem-th largest of those in step b: from a list, or if they are too many from all scores
    const bool list = many <= SOME;
    if (list) each(id, 1024, n4, [&](float v, int) { if (bin(v) == b) some[atomicAdd(&found, 1u)] = okey(v); });
#pragma unroll 1
    for (int sh = 24; sh >= 0; sh -= 8) {
        __syncthreads();
        if (id < 256) hist[id] = 0;
        __syncthreads();
        const uint32_t mask = sh == 24 ? 0u : ~0u << (sh + 8);
        if (list) {
            for (uint32_t i = id; i < many; i += 1024)
                if ((some[i] & mask) == th) atomicAdd(&hist[some[i] >> sh & 255u], 1u);
        } else each(id, 1024, n4, [&](float v, int) { if (bin(v) == b && (okey(v) & mask) == th) atomicAdd(&hist[okey(v) >> sh & 255u], 1u); });
        __syncthreads();
        if (wid == 0) {
            const int d = reach(hist, 8, rem);
            if (lane == 0) th_ = th | (uint32_t) d << sh, left_ = rem;
        }
        __syncthreads();
        th = th_, rem = left_;
    }
    __syncthreads();
    // above the threshold: all; at it: the first `rem`. Each thread takes one run of positions, so the output is in order.
    const int run = (n4 + 1023) / 1024, from = min(n4, id * run), to = min(n4, from + run);
    int over = 0, eq = 0;
    each(from, 1, to, [&](float v, int) { const uint32_t u = okey(v); over += u > th, eq += u == th; });
    auto scan = [&](int mine) {   // exclusive prefix sum over the block's threads: in warps, then over them
        int v = mine;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, v, o);
            v += lane >= o ? u : 0;
        }
        if (lane == 31) cnt[wid] = v;
        __syncthreads();
        if (wid == 0) {
            int w = cnt[lane], own = w;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int u = __shfl_up_sync(0xffffffffu, w, o);
                w += lane >= o ? u : 0;
            }
            cnt[32 + lane] = w - own;
        }
        __syncthreads();
        const int r = cnt[32 + wid] + v - mine;
        __syncthreads();
        return r;
    };
    const int eq0 = scan(eq), left = (int) rem, mine = over + max(0, min(eq, left - eq0));
    int o = scan(mine), e = eq0;
    if (mine) each(from, 1, to, [&](float v, int p) { const uint32_t u = okey(v); if (u > th || (u == th && e++ < left)) out[o++] = p; });
}
// `avalue_k` for all heads of a row: a block has one of `parts` runs of the chosen positions, half of its threads half of them. nh <= 16, a run <= 128
__global__ void __launch_bounds__(256) avalues_k(const float* __restrict__ a, const uint16_t* __restrict__ vals, const int* __restrict__ sel, float* __restrict__ part, int nh, int stride, const int* __restrict__ at, int k, int parts) {
    constexpr int A = 4, NH = 16, RUN = 128;
    __shared__ float4 es[RUN][NH / 4];
    __shared__ float2 sums[NH][AD / 2];
    __shared__ float red[8][NH];
    const int pos = *at, c = blockIdx.x, t = blockIdx.y, id = threadIdx.x, lane = id & 31, wid = id >> 5, n = sel ? min(k, pos + t + 1) : pos + t + 1;
    const int run = (n + parts - 1) / parts, i0 = min(n, c * run), i1 = min(n, i0 + run), i = i0 + id;
    float m[NH], w[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) m[h] = h < nh && i < i1 ? a[((size_t) t * nh + h) * stride + i] : -INFINITY;
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        float v = m[h];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) red[wid][h] = v;
    }
    __syncthreads();
    float big[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        big[h] = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) big[h] = fmaxf(big[h], red[j][h]);
        w[h] = i < i1 && h < nh ? expf(m[h] - big[h]) : 0.f;
        if (id < RUN) ((float*) es[id])[h] = w[h];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) w[h] += __shfl_xor_sync(0xffffffffu, w[h], o);
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < NH; ++h)
        if (lane == 0) red[wid][h] = w[h];
    // a thread has two neighbouring columns
    const int half = id >> 7, d = id & 127;
    float s[NH][2] = {};
#pragma unroll 1
    for (int j = i0 + half; j < i1; j += 2 * A) {
        uint32_t v[A];
#pragma unroll
        for (int g = 0; g < A; ++g) {
            const int y = j + 2 * g;
            v[g] = y < i1 ? ((const uint32_t*) vals)[(size_t) (sel ? sel[(size_t) t * k + y] : y) * (AD / 2) + d] : 0u;
        }
#pragma unroll
        for (int g = 0; g < A; ++g) {
            const int y = j + 2 * g;
            if (y >= i1) break;
            const float x0 = lo(v[g]), x1 = up(v[g]);
#pragma unroll
            for (int q = 0; q < NH / 4; ++q) {
                if (4 * q >= nh) break;
                const float4 e = es[y - i0][q];
                s[4 * q][0] = fmaf(e.x, x0, s[4 * q][0]), s[4 * q][1] = fmaf(e.x, x1, s[4 * q][1]), s[4 * q + 1][0] = fmaf(e.y, x0, s[4 * q + 1][0]), s[4 * q + 1][1] = fmaf(e.y, x1, s[4 * q + 1][1]);
                s[4 * q + 2][0] = fmaf(e.z, x0, s[4 * q + 2][0]), s[4 * q + 2][1] = fmaf(e.z, x1, s[4 * q + 2][1]), s[4 * q + 3][0] = fmaf(e.w, x0, s[4 * q + 3][0]), s[4 * q + 3][1] = fmaf(e.w, x1, s[4 * q + 3][1]);
            }
        }
    }
    if (half)
#pragma unroll
        for (int h = 0; h < NH; ++h) sums[h][d] = make_float2(s[h][0], s[h][1]);
    __syncthreads();
    if (half) return;
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        if (h >= nh) break;
        float* o = part + (((size_t) t * nh + h) * parts + c) * PART;
        *(float2*) (o + 2 * d) = make_float2(s[h][0] + sums[h][d].x, s[h][1] + sums[h][d].y);
        if (id == 0) {
            float all = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) all += red[j][h];
            o[AD] = big[h], o[AD + 1] = all;
        }
    }
}
