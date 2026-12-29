// UR5K-61: an expert's second matrix times the inner values that are not zero (one in six) on cards without tensor cores. In nemo_chunk.cu's namespace, behind soft4.cuh, whose
// `inner4_k` leaves them as lists.
#pragma once
// W2 a of up to 64 uses. A block has 256 rows and a step 128 columns, whose codes it unpacks to bytes, times 2^(3 - d) like `outer4_k`. Half a warp has up to four uses: for each it goes
// through the list in pairs of columns; a lane has 16 rows. While it does, the codes of the next step are on their way.
struct Few {
    uint4 w[TILE4][16];    // [column][rows by lanes]
    uint2 x[16][34];       // [half a warp][pair]: two activations, where their columns are in w; two more are read than there may be
    uint32_t head[64][16];
};
__global__ void __launch_bounds__(256, 2) few4_k(const uint8_t* __restrict__ pool, const Item* __restrict__ items, const int* __restrict__ uses, int base, const uint32_t* __restrict__ a, float* __restrict__ out, int ff, int* late) {
    __shared__ Few sh;
    constexpr int UW = 4;
    const Item it = items[blockIdx.y];
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, q = lane & 7, rows = 8 * blockIdx.x, tiles = ff / TILE4;   // q: 32 rows
    const int hw = id >> 4, sub = id & 15;
    if (it.n <= 0) return;
    const uint8_t* e = pool + half_bytes(ff) * it.down;
    Steps far(e + (size_t) ff * (LAT / 2), ff);
    if (id == 0) far.open(ff, late);
    const uint32_t* ap = a + (size_t) (it.first - base) * ROOM4;
    ((uint4*) sh.head)[id] = (id >> 2) < it.n ? ((const uint4*) (ap + (size_t) (id >> 2) * ROOM4 + HEAD4))[id & 3] : make_uint4(0, 0, 0, 0);   // [use][4 tiles]
    __syncthreads();
    // Uses with as many entries as each other side by side, and as many for one warp as for another: by rank, in pairs, to and fro over the warps
    uint32_t* const keys = (uint32_t*) sh.x[0];
    if (id < 64) {
        uint32_t sum = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 h = ((const uint4*) sh.head[id])[i];
            sum += (h.x & 0xffffu) + (h.y & 0xffffu) + (h.z & 0xffffu) + (h.w & 0xffffu);
        }
        keys[id] = sum << 8 | (uint32_t) id;
    }
    __syncthreads();
    if (id < 64) {
        const uint32_t key = keys[id];
        int rank = 0;
#pragma unroll 4
        for (int i = 0; i < 16; ++i) {
            const uint4 h = ((const uint4*) keys)[i];
            rank += (h.x > key) + (h.y > key) + (h.z > key) + (h.w > key);
        }
        const int k = rank >> 4, w = rank >> 1 & 7;
        keys[64 + 16 * k + 2 * (k & 1 ? 7 - w : w) + (rank & 1)] = id;
    }
    __syncthreads();
    int us[UW];
#pragma unroll
    for (int k = 0; k < UW; ++k) us[k] = keys[64 + 16 * k + hw];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 3; ++i)
        if (id + 256 * i < 16 * 34) sh.x[0][id + 256 * i] = make_uint2(0, 0);
    __syncthreads();
    // No sum can leave 32 bits: it is at most 96 times the sum of the activations, which are not negative
    float mul[UW], inv[UW];
#pragma unroll
    for (int k = 0; k < UW; ++k) {
        const uint32_t h = sh.head[us[k]][sub];
        float most = floats(h >> 16).x, sum = most * (float) (h & 0xffffu);
#pragma unroll
        for (int l = 1; l < 16; l *= 2) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, l)), sum += __shfl_xor_sync(0xffffffffu, sum, l);
        mul[k] = most > 0.f ? fminf(32767.f / most, 2.2e7f / sum) : 0.f, inv[k] = most > 0.f ? 1.f / mul[k] : 0.f;
    }
    int c[UW][16] = {};
    const uint4* wp = (const uint4*) (e + (size_t) (16 * wid + (lane >> 3)) * (LAT / 2)) + rows + q;   // columns 16 wid + 4 m + lane / 8
    const uint2* sp = (const uint2*) (far.step + (size_t) (wid >> 1) * 96) + rows + q;
    const Tab4 t = tab4(3);
    uint4 wv[4];
    uint2 sv;
    auto ask = [&](int s) {
#pragma unroll
        for (int m = 0; m < 4; ++m) wv[m] = wp[(size_t) (128 * s + 4 * m) * (LAT / 32)];
        sv = sp[(size_t) s * 4 * 24];
    };
    // bytes of rows (k, k + 16, k + 1, k + 17) for each half word of codes; masks: whose distance d has bit 0, bit 1
    auto give = [&]() {
        uint32_t one[8], two[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t v = (j < 2 ? sv.x : sv.y) >> 16 * (j & 1);
            one[2 * j] = prmt(v << 7, v << 5, 0xdc98u), one[2 * j + 1] = prmt(v << 3, v << 1, 0xdc98u);
            two[2 * j] = prmt(v << 6, v << 4, 0xdc98u), two[2 * j + 1] = prmt(v << 2, v, 0xdc98u);
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            uint32_t o[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t y = (j < 2 ? wv[m].x : j < 4 ? wv[m].y : j < 6 ? wv[m].z : wv[m].w) >> 16 * (j & 1);
                uint32_t g = prmt(t.lo, t.hi, y & 0x7777u);
                g = (g & one[j]) | (g << 1 & ~one[j]);
                g = (g & two[j]) | (g << 2 & ~two[j]);
                const uint32_t n = prmt(0x80808080u, 0x80808080u, y);   // 0x80, or 0xff where the code is negative
                o[j] = ((g ^ n) - n + 0x80808080u) ^ 0x80808080u;
            }
            uint4* to = sh.w[16 * wid + 4 * m + (lane >> 3)] + 2 * q;
            const uint4 p[2] = {make_uint4(o[0], o[1], o[2], o[3]), make_uint4(o[4], o[5], o[6], o[7])};
            const int first = lane >> 2 & 1;   // so that eight lanes meet in no bank
            to[first] = first ? p[1] : p[0];
            to[first ^ 1] = first ? p[0] : p[1];
        }
    };
    // four entries of the k-th use
    auto list = [&](int k, int s, uint32_t& n) {
        const int u = us[k];
        n = sh.head[u][s] & 0xffffu;
        const uint4* l = (const uint4*) (ap + (size_t) u * ROOM4 + 64 * s) + sub;
        return n > 4u * sub ? *l : make_uint4(0, 0, 0, 0);
    };
    const uint32_t row = 16 * sub, unit = 0x01000001u;
    const char* const all = (const char*) &sh;
    auto codes = [&](uint32_t at) { return *(const uint4*) (all + at); };
    auto pair = [&](uint32_t at) { return *(const uint2*) (all + at); };
    ask(0);
    for (int s = 0; s < tiles; ++s) {
        give();
        __syncthreads();
        if (s + 1 < tiles) ask(s + 1);
        uint32_t nn;
        uint4 next = list(0, s, nn);
#pragma unroll
        for (int k = 0; k < UW; ++k) {
            uint4 v = next;
            const uint32_t n = nn;
            if (k + 1 < UW) next = list(k + 1, s, nn);
            if (n == 0u) continue;
            const uint32_t from = (uint32_t) offsetof(Few, x) + hw * (uint32_t) sizeof(sh.x[0]);
            uint32_t part = 0;
            do {
                uint2 x, at;
                uint32_t pairs = (n + 1u) / 2u;
                if (n <= 64u) {
                    if (4u * sub + 1u >= n) v.y = 0u;   // behind the list is anything
                    if (4u * sub + 2u >= n) v.z = 0u;
                    if (4u * sub + 3u >= n) v.w = 0u;
                    x = make_uint2(prmt(v.x, v.y, 0x5410u), prmt(v.z, v.w, 0x5410u)), at = make_uint2(prmt(v.x, v.y, 0x7632u), prmt(v.z, v.w, 0x7632u));
                } else {   // values of columns 64 part + 4 sub ..
                    const uint2 d = ((const uint2*) (ap + (size_t) us[k] * ROOM4 + 64 * s))[16 * part + sub];
                    const uint32_t first = (64u * part + 4u * sub) << 8;
                    x = d, at = make_uint2(first | (first + 256u) << 16, (first + 512u) | (first + 768u) << 16), pairs = 32u;
                }
                *(uint4*) (sh.x[hw] + 2 * sub) = make_uint4(ints(x.x, mul[k]), at.x, ints(x.y, mul[k]), at.y);
                __syncwarp(0xffffu << 16 * (hw & 1));
                // each turn multiplies what the one before has fetched
                uint32_t p = from;
                const uint32_t end = from + 8 * pairs;
                uint2 y = pair(p), z = pair(p + 8);
                uint4 f = codes(dp2lo(y.y, unit, row)), g = codes(dp2hi(y.y, unit, row));
#pragma unroll 1
                do {
                    const uint32_t b[8] = {prmt(f.x, g.x, 0x5140u), prmt(f.x, g.x, 0x7362u), prmt(f.y, g.y, 0x5140u), prmt(f.y, g.y, 0x7362u),
                                           prmt(f.z, g.z, 0x5140u), prmt(f.z, g.z, 0x7362u), prmt(f.w, g.w, 0x5140u), prmt(f.w, g.w, 0x7362u)};
#pragma unroll
                    for (int r = 0; r < 8; ++r) c[k][2 * r] = dp2lo(y.x, b[r], c[k][2 * r]), c[k][2 * r + 1] = dp2hi(y.x, b[r], c[k][2 * r + 1]);
                    y = z, p += 8;
                    f = codes(dp2lo(y.y, unit, row)), g = codes(dp2hi(y.y, unit, row));
                    z = pair(p + 8);
                } while (p < end);
            } while (n > 64u && ++part < 2);
        }
        __syncthreads();
    }
    // lane 2 q + p has rows 32 q + 8 p + 0, 16, 1, 17, .. 7, 23
    const int r0 = 32 * (rows + (sub >> 1)) + 8 * (sub & 1);
    float pr[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) pr[i] = pow2((int) far.top[r0 + (i >> 1) + 16 * (i & 1)] - 137);
#pragma unroll
    for (int k = 0; k < UW; ++k) {
        const int u = us[k];
        if (u >= it.n) continue;
        float* o = out + (size_t) uses[it.first + u] * LAT + r0;
        float v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = (float) c[k][i] * inv[k] * pr[i];
#pragma unroll
        for (int h = 0; h < 2; ++h) *(float4*) (o + 16 * h) = make_float4(v[h], v[2 + h], v[4 + h], v[6 + h]), *(float4*) (o + 16 * h + 4) = make_float4(v[8 + h], v[10 + h], v[12 + h], v[14 + h]);
    }
}
// `far4_k` for lists
__global__ void __launch_bounds__(256) far_few4_k(const uint8_t* __restrict__ pool, const Item* __restrict__ items, const int* __restrict__ uses, int base, const uint32_t* __restrict__ a, float* __restrict__ out, int ff, int* late) {
    const Item it = items[blockIdx.x];
    const int u = threadIdx.x & 31;
    const uint8_t* e = pool + half_bytes(ff) * it.down;
    Steps far(e + (size_t) ff * (LAT / 2), ff);
    far.open(ff, late);
    if (far.n == 0 || u >= it.n) return;
    const int row = uses[it.first + u];
    const uint32_t* const l = a + (size_t) (it.first - base + u) * ROOM4;
    for (uint32_t i = threadIdx.x >> 5; i < far.n; i += 8) {
        const uint32_t r = far.list[4 + i] & 1023u;
        if (r >= LAT || (i > 0 && (far.list[3 + i] & 1023u) == r)) continue;
        float all = 0.f;
        for (uint32_t m = i; m < far.n; ++m) {
            const uint32_t v = far.list[4 + m], g = v >> 10 & 63u, t = g >> 2;
            if ((v & 1023u) != r) break;
            const uint8_t* w = e + (size_t) t * TILE4 * (LAT / 2) + r / 32 * 16 + r % 16;
            const uint32_t n = l[HEAD4 + t] & 0xffffu;
            float sum = 0.f;
            // what is in the block's 32 columns, in their order
            for (uint32_t k = n > 64u ? 16u * (g & 3u) : 0u; k < (n > 64u ? 16u * (g & 3u) + 16u : n); ++k) {
                const uint32_t y = l[64 * t + k];
                if (n > 64u) {
                    const float2 x = floats(y);
                    sum = fmaf(code1<0>((uint32_t) w[(size_t) (2 * k) * (LAT / 2)] >> (r >> 2 & 4u), near127(0)), x.x, sum);
                    sum = fmaf(code1<0>((uint32_t) w[(size_t) (2 * k + 1) * (LAT / 2)] >> (r >> 2 & 4u), near127(0)), x.y, sum);
                } else if (y >> 29 == (g & 3u)) sum = fmaf(code1<0>((uint32_t) w[(size_t) (y >> 24) * (LAT / 2)] >> (r >> 2 & 4u), near127(0)), floats(y).x, sum);
            }
            all = fmaf(sum, below(v >> 16) - .125f, all);
        }
        out[(size_t) row * LAT + r] += all * pow2((int) far.top[r] - 134);
    }
}
