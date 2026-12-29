// UR5K-66: `nemo_pick` for many rows on cards without tensor cores, by products of 8-bit integers (DP4A: four and their sum in one instruction). Their scores are off by a known measure, so they only
// tell which keys are sure and which lie too close to the K-th best; those few are scored again in f32, exactly as `iscores_k` does it. The choice is the same.
#pragma once
__device__ __forceinline__ int dp4(uint32_t x, uint32_t w, int c) { int o; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(o) : "r"(x), "r"(w), "r"(c)); return o; }
constexpr float M15 = 12582912.f;   // 1.5 * 2^23: an integer below 2^22 added to its bits is added to its value
constexpr float SAFE = 5.5f;        // standard deviations: 5 for a score's error, 0.5 for the K-th best's
struct Row4 { float4 f; float less, far, pad[2]; };   // what a unit of the four sums is worth; that of M15 in each; SAFE deviations of the score's error; all per unit of the key's
struct Bytes {
    uint4 *keys, *q;   // [key][8], [row][IH][8]: 16 columns each; a query's words with their neighbours' places
    float* one;        // [key]: what a unit is worth
    Row4* rows;
    unsigned long long* tally;   // [rows]: entries of the list | keys that are sure << 32
    int* most;         // the largest sum of squares of a key's bytes
};
__device__ __forceinline__ uint32_t word4(float a, float b, float c, float d, float by) {
    auto at = [&](float x) { return __float_as_uint(fmaf(x, by, M15)); };
    return __byte_perm(__byte_perm(at(a), at(b), 0x0040), __byte_perm(at(c), at(d), 0x0040), 0x5410);
}
__global__ void __launch_bounds__(256) key_bytes_k(const uint4* __restrict__ keys, Bytes y, int n) {
    const int id = threadIdx.x, l = id & 15, i = blockIdx.x * 16 + (id >> 4);
    const uint4 v = i < n ? keys[(size_t) i * 16 + l] : make_uint4(0, 0, 0, 0);
    auto top = [](uint32_t a) { return max(a & 0x7fffu, a >> 16 & 0x7fffu); };
    uint32_t h = max(max(top(v.x), top(v.y)), max(top(v.z), top(v.w)));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) h = max(h, __shfl_xor_sync(0xffffffffu, h, o));
    const float one = __uint_as_float(max(h, 0x1000u) << 16) * (1.f / 127.f), by = 1.f / one;   // never so small that its inverse is none
    const uint2 o = make_uint2(word4(lower(v.x), upper(v.x), lower(v.y), upper(v.y), by), word4(lower(v.z), upper(v.z), lower(v.w), upper(v.w), by));
    int s = dp4(o.x, o.x, dp4(o.y, o.y, 0));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    s = max(s, __shfl_xor_sync(0xffffffffu, s, 16));
    if ((id & 31) == 0) atomicMax(y.most, s);
    if (i >= n) return;
    ((uint2*) y.keys)[(size_t) i * 16 + l] = o;
    if (l == 0) y.one[i] = one;
}
// a block a row
__global__ void __launch_bounds__(64) query_bytes_k(const float* __restrict__ q, const float* __restrict__ w, Bytes y) {
    __shared__ float one[IH], sq[IH];
    const int r = blockIdx.x, id = threadIdx.x, l = id & 15, h = id >> 4;
    const float4* p = (const float4*) (q + ((size_t) r * IH + h) * ID) + 2 * l;
    const float4 a = p[0], b = p[1];
    float m = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))), fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    float s = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o)), s += __shfl_xor_sync(0xffffffffu, s, o);
    const float u = fmaxf(m, 1e-20f) * (1.f / 127.f), by = 1.f / u;
    ((uint2*) y.q)[((size_t) r * IH + h) * 16 + l] = make_uint2(word4(b.x, b.y, b.z, b.w, by), word4(a.x, a.y, a.z, a.w, by));
    if (l == 0) one[h] = u, sq[h] = s;
    __syncthreads();
    if (id) return;
    float f[IH], A = 0.f, B = 0.f, c = 0.f;
#pragma unroll
    for (int i = 0; i < IH; ++i) {
        const float g = w[r * IH + i] * 0.044194173824159216f;
        f[i] = g * one[i], A += g * g * sq[i], B += f[i] * f[i], c += f[i];
    }
    Row4 o;
    o.f = make_float4(f[0], f[1], f[2], f[3]), o.less = c * M15, o.far = SAFE * sqrtf((A + B * (float) *y.most) * (1.f / 12.f)) + 4.f * fabsf(c), o.pad[0] = o.pad[1] = 0.f;   // and what M15 costs
    y.rows[r] = o, y.tally[r] = 0;
}
// `seen_soft_k`: 32 rows a block, four a warp; a lane has four of 128 keys at a time
template <bool SAMPLES>
__global__ void __launch_bounds__(256, 2) seen4_k(Bytes y, Way v, const int* __restrict__ at, int t, int turns) {
    __shared__ struct { uint4 q[128][8], k[4][8][32]; float4 f[32], l[32]; float one[128]; } sh;   // [query][16 columns]; [32 keys][16 columns][lane]
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, r0 = blockIdx.y * 32, pos = *at + r0, n = SAMPLES ? v.sample : pos + min(t - r0, 32), first = blockIdx.x * turns * 128;
    if (first >= n) return;
    const int c128 = id & 127, half = id >> 7;
    {
        const bool row = r0 + (c128 >> 2) < t;
        const uint4* p = y.q + ((size_t) r0 * IH + c128) * 8 + 4 * half;
#pragma unroll
        for (int i = 0; i < 4; ++i) sh.q[c128][4 * half + i] = row ? p[i] : make_uint4(0, 0, 0, 0);
        if (id < 32) {
            const int r = r0 + id;
            sh.f[id] = make_float4(0.f, 0.f, 0.f, 0.f), sh.l[id] = make_float4(0.f, 0.f, INFINITY, INFINITY);
            if (r < t) {
                const Row4 o = y.rows[r];
                sh.f[id] = o.f, sh.l[id] = SAMPLES ? make_float4(-o.less, 0.f, 0.f, 0.f) : make_float4(-o.less - o.far, 2.f * o.far, v.lim[r].x, v.lim[r].y);
            }
        }
    }
    auto where = [&](int i) { return SAMPLES ? (int) ((2u * i + 1) * (uint32_t) (pos + 1) / (2u * v.sample)) : i; };
    uint4 kv[4];
    float one = 0.f;
    auto ask = [&](int k0) {
        const int i = k0 + c128;
        const bool is = i < n;
        const int k = is ? where(i) : 0;
        const uint4* p = y.keys + (size_t) k * 8 + 4 * half;
#pragma unroll
        for (int j = 0; j < 4; ++j) kv[j] = is ? p[j] : make_uint4(0, 0, 0, 0);
        if (half == 0) one = is ? y.one[k] : 0.f;
    };
    auto give = [&]() {
#pragma unroll
        for (int j = 0; j < 4; ++j) sh.k[c128 >> 5][4 * half + j][lane] = kv[j];
        if (half == 0) sh.one[c128] = one;
    };
    ask(first), give();
    __syncthreads();
#pragma unroll 1
    for (int k0 = first;; k0 += 128) {
        const bool more = k0 + 128 < min(n, first + turns * 128);
        int c[4][16];   // [32 keys][query]
#pragma unroll
        for (int i = 0; i < 64; ++i) c[i & 3][i >> 2] = 0x4b400000;
#pragma unroll 1
        for (int e = 0; e < 8; ++e) {
            uint4 k[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) k[j] = sh.k[j][e][lane];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint4 x = sh.q[16 * wid + i][e];
#pragma unroll
                for (int j = 0; j < 4; ++j) c[j][i] = dp4(x.y, k[j].x, c[j][i]);
#pragma unroll
                for (int j = 0; j < 4; ++j) c[j][i] = dp4(x.x, k[j].y, c[j][i]);
#pragma unroll
                for (int j = 0; j < 4; ++j) c[j][i] = dp4(x.w, k[j].z, c[j][i]);
#pragma unroll
                for (int j = 0; j < 4; ++j) c[j][i] = dp4(x.z, k[j].w, c[j][i]);
            }
        }
        if (more) ask(k0 + 128);
        float s[4], a[4][4];   // [row][32 keys]: the score less its error's bound
#pragma unroll
        for (int j = 0; j < 4; ++j) s[j] = sh.one[32 * j + lane];
        uint32_t in[4][4], part[4][4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float4 f = sh.f[4 * wid + p], l = sh.l[4 * wid + p];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                auto sum = [&](int h) { return fmaxf(__int_as_float(c[j][4 * p + h]), M15); };
                a[p][j] = fmaf(sum(3), f.w, fmaf(sum(2), f.z, fmaf(sum(1), f.y, fmaf(sum(0), f.x, l.x)))) * s[j];
            }
            if (SAMPLES) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool is = a[p][j] > l.z;
                const float b = fmaf(l.y, s[j], a[p][j]);
                in[p][j] = __ballot_sync(0xffffffffu, is), part[p][j] = __ballot_sync(0xffffffffu, !is && b > l.w);
                a[p][j] = 0.5f * (a[p][j] + b);
            }
        }
        if (SAMPLES) {
#pragma unroll
            for (int p = 0; p < 4; ++p)
                if (r0 + 4 * wid + p < t)
#pragma unroll
                    for (int j = 0; j < 4; ++j) v.samp[(size_t) (r0 + 4 * wid + p) * v.sample + k0 + 32 * j + lane] = a[p][j];
        } else {
            uint32_t some = 0, sure = 0;
            uint4 bits = make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (k0 + 128 > pos) {   // not every row sees all these keys
                    const int left = pos + 4 * wid + p + 1 - k0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t m = left >= 32 * j + 32 ? ~0u : left <= 32 * j ? 0u : (1u << (left - 32 * j)) - 1;
                        in[p][j] &= m, part[p][j] &= m;
                    }
                }
                const uint32_t m = __popc(part[p][0]) + __popc(part[p][1]) + __popc(part[p][2]) + __popc(part[p][3]), u = __popc(in[p][0]) + __popc(in[p][1]) + __popc(in[p][2]) + __popc(in[p][3]);
                if (lane == p) some = m, sure = u, bits = make_uint4(in[p][0], in[p][1], in[p][2], in[p][3]);
            }
            uint32_t to = 0;
            const int r = r0 + 4 * wid + lane;
            if (lane < 4 && r < t) {
                ((uint4*) v.flat)[(size_t) r * blocks(v.panels, 8) + k0 / 128] = bits;
                if (some | sure) to = (uint32_t) atomicAdd(y.tally + r, (unsigned long long) sure << 32 | some);
            }
            const uint32_t below = (1u << lane) - 1;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t o = __shfl_sync(0xffffffffu, to, p);
                uint2* list = v.list + (size_t) (r0 + 4 * wid + p) * v.cap;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (part[p][j] >> lane & 1u) {
                        const uint32_t i = o + __popc(part[p][j] & below);
                        if (i < (uint32_t) v.cap) list[i] = make_uint2((uint32_t) (k0 + 32 * j + lane) | __float_as_uint(s[j]) >> 17 << 18, __float_as_uint(a[p][j]));
                    }
                    o += __popc(part[p][j]);
                }
            }
        }
        if (!more) break;
        __syncthreads();
        give();
        __syncthreads();
    }
}
// Row blockIdx.x's choice from its bits and its list: `pick_k` once those too close to the K-th best have their exact scores
template <int WORDS>
__global__ void __launch_bounds__(256) choose_k(const float* __restrict__ q, const float* __restrict__ w, const uint16_t* __restrict__ keys, Bytes y, Way v, int* __restrict__ sel, const int* __restrict__ at) {
    constexpr int HC = 1024, OPEN = 1536, A = 4;
    __shared__ __align__(16) uint32_t has[WORDS], hist[HC];
    __shared__ __align__(16) float qs[IH][ID];
    __shared__ uint32_t open[OPEN];
    __shared__ float score[OPEN], wide[8];
    __shared__ int cnt[8], some, cut, left;
    const int t = blockIdx.x, n = *at + t + 1, id = threadIdx.x, lane = id & 31, wid = id >> 5, words = (n + 31) / 32;
    int* out = sel + (size_t) t * K;
    if (n <= K) {
        for (int i = id; i < n; i += 256) out[i] = i;
        return;
    }
    const unsigned long long all = y.tally[t];
    const int m = (int) (uint32_t) all, r = K - (int) (all >> 32);
    if (m > v.cap || r < 1 || r > m) return;   // `redo_k`
    const float4 lim = v.lim[t];
    const float far = y.rows[t].far;
    const uint2* list = v.list + (size_t) t * v.cap;
    {
        const uint4* flat = (const uint4*) (v.flat + (size_t) t * blocks(v.panels, 8) * 4);
        for (int i = id; i < (words + 3) / 4; i += 256) ((uint4*) has)[i] = flat[i];
        ((float2*) qs)[id] = ((const float2*) (q + (size_t) t * IH * ID))[id];
        ((uint4*) hist)[id] = make_uint4(0, 0, 0, 0);
        if (id == 0) some = 0;
    }
    __syncthreads();
    // f(position | what a unit of the key is worth << 18, score): A entries on their way at a time
    auto each = [&](auto f) {
#pragma unroll 1
        for (int i = id; i < m; i += 256 * A) {
            uint2 e[A];
#pragma unroll
            for (int j = 0; j < A; ++j)
                if (i + 256 * j < m) e[j] = list[i + 256 * j];
#pragma unroll
            for (int j = 0; j < A; ++j)
                if (i + 256 * j < m) f(e[j].x, __uint_as_float(e[j].y));
        }
    };
    auto cls = [&](float s, float from, float by) { return min(max((int) ((s - from) * by) + 1, 0), HC - 1); };
    each([&](uint32_t, float s) { atomicAdd(&hist[cls(s, lim.z, lim.w)], 1u); });
    __syncthreads();
    if (wid == 0) {
        int q = r;
        const int c = reach(hist, HC / 32, q);
        if (lane == 0) cut = c;
    }
    __syncthreads();
    if (cut < 1 || cut > HC - 2) return;
    const float to = lim.z + (float) cut / lim.w, from = to - 1.f / lim.w;   // the K-th best of these scores lies between them
    int sure = 0;
    float most = 0.f;
    each([&](uint32_t x, float s) {
        const float e = far * __uint_as_float(((x >> 18) + 1) << 17);
        const uint32_t p = x & 0x3ffffu;
        if (s > to + e) atomicOr(&has[p >> 5], 1u << (p & 31)), ++sure;
        else if (s >= from - e) {
            const int o = atomicAdd(&some, 1);
            if (o < OPEN) open[o] = p;
            most = fmaxf(most, e);
        }
    });
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sure += __shfl_xor_sync(0xffffffffu, sure, o), most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
    if (lane == 0) cnt[wid] = sure, wide[wid] = most;
    __syncthreads();
    const int nopen = some;
    int need = r;
#pragma unroll
    for (int i = 0; i < 8; ++i) need -= cnt[i], most = fmaxf(most, wide[i]);
    if (nopen > OPEN || need < 1 || need > nopen) return;
    ((uint4*) hist)[id] = make_uint4(0, 0, 0, 0);
    {   // `iscores_k`: eight threads a key
        const int l = id & 7;
        float wt[IH];
#pragma unroll
        for (int h = 0; h < IH; ++h) wt[h] = w[t * IH + h] * 0.044194173824159216f;
#pragma unroll 1
        for (int i = id >> 3; i < nopen; i += 32 * A) {
            uint4 u[A][2];
#pragma unroll
            for (int a = 0; a < A; ++a)
                if (i + 32 * a < nopen) {
                    const uint4* k = (const uint4*) (keys + (size_t) open[i + 32 * a] * ID) + l;
                    u[a][0] = k[0], u[a][1] = k[8];
                }
#pragma unroll
            for (int a = 0; a < A; ++a) {
                if (i + 32 * a >= nopen) break;
                float s = 0.f;
#pragma unroll
                for (int h = 0; h < IH; ++h) {
                    float c = 0.f;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const uint4 x = u[a][j];
                        const float4 *z = (const float4*) &qs[h][(l + 8 * j) * 8], b = z[0], d = z[1];
                        c = fmaf(lower(x.x), b.x, fmaf(upper(x.x), b.y, fmaf(lower(x.y), b.z, fmaf(upper(x.y), b.w, fmaf(lower(x.z), d.x, fmaf(upper(x.z), d.y, fmaf(lower(x.w), d.z, fmaf(upper(x.w), d.w, c))))))));
                    }
#pragma unroll
                    for (int o = 4; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
                    s = fmaf(wt[h], fmaxf(c, 0.f), s);
                }
                if (l == 0) score[i + 32 * a] = s;
            }
        }
    }
    __syncthreads();
    // the `need` best of them; the exact K-th best lies next to the other one
    const float z0 = from - 0.5f * most, by = 1022.f / (to - from + most);
    for (int j = id; j < nopen; j += 256) atomicAdd(&hist[cls(score[j], z0, by)], 1u);
    if (id == 0) some = 0;
    __syncthreads();
    if (wid == 0) {
        int q = need;
        const int c = reach(hist, HC / 32, q);
        if (lane == 0) cut = c, left = q;
    }
    __syncthreads();
    const int c = cut, q1 = left;
    if (c < 1 || c > HC - 2) return;
    uint2* mem = (uint2*) hist;
    for (int j = id; j < nopen; j += 256) {
        const int k = cls(score[j], z0, by);
        const uint32_t p = open[j];
        if (k > c) atomicOr(&has[p >> 5], 1u << (p & 31));
        else if (k == c) { const int o = atomicAdd(&some, 1); if (o < HC / 2) mem[o] = make_uint2(p, okey(score[j])); }
    }
    __syncthreads();
    const int own = some;
    if (own > HC / 2) return;
    for (int j = id; j < own; j += 256) {
        const uint2 e = mem[j];
        int before = 0;
        for (int i = 0; i < own; ++i) before += mem[i].y > e.y || (mem[i].y == e.y && mem[i].x < e.x);
        if (before < q1) atomicOr(&has[e.x >> 5], 1u << (e.x & 31));
    }
    __syncthreads();
    if (id == 0) v.ok[t] = 1;
    in_order(has, cnt, words, out);
}
